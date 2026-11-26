"""进程内任务存储与业务编排。

服务无状态持久化: 任务保存在内存字典中, 重启即清空 (在 README 中明确说明)。
所有写操作由一把 asyncio 锁串行化; 锚点补录先在草稿上重算,
确认无矛盾后才替换现有解, 矛盾时原结果原样保留。
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from typing import Union

from app.models import Anchor, TaskCreate, utc_now
from app.solver import ContradictionError, Solution, build_solution
from app.trees import (
    TreeFeatureError,
    Node,
    collect_moisture_thresholds,
    evaluate_forest,
    validate_forest,
)


@dataclass
class TaskRecord:
    id: str
    gross_weight: int
    paper_type: str
    moisture_feature: str
    base_features: dict[str, Union[int, float]]
    lo: int
    hi: int
    trees: list[Node]
    anchors: dict[int, Fraction]
    thresholds: set[int]
    solution: Solution
    created_at: datetime
    updated_at: datetime


class TaskStore:
    def __init__(self) -> None:
        self._tasks: dict[str, TaskRecord] = {}
        self._lock = asyncio.Lock()

    @property
    def lock(self) -> asyncio.Lock:
        return self._lock

    def get(self, task_id: str) -> TaskRecord:
        if task_id not in self._tasks:
            raise KeyError(task_id)
        return self._tasks[task_id]

    def all(self) -> dict[str, TaskRecord]:
        return self._tasks

    def _features_for(self, record_spec: TaskCreate, moisture: int) -> dict[str, Union[int, float]]:
        feats: dict[str, Union[int, float]] = dict(record_spec.base_features)
        feats["gross_weight"] = record_spec.gross_weight
        feats[record_spec.moisture_feature] = moisture
        return feats

    def create_task(self, spec: TaskCreate) -> TaskRecord:
        validate_forest(spec.trees)

        thresholds: set[int] = set()
        for tree in spec.trees:
            thresholds |= collect_moisture_thresholds(tree, spec.moisture_feature)

        def f_at(x: int) -> int:
            return evaluate_forest(spec.trees, self._features_for(spec, x))

        # 先试算一个点, 及早暴露树引用了不存在特征的问题
        try:
            f_at(spec.lo)
        except TreeFeatureError:
            raise

        anchor_map = {
            a.moisture: Fraction(str(a.measured_dry_weight)) for a in spec.anchors
        }
        try:
            solution = build_solution(
                spec.lo, spec.hi, f_at, thresholds, anchor_map
            )
        except ContradictionError as exc:
            # 创建即带矛盾锚点: 转成普通值错误, 由路由层映射为 422
            raise ValueError(f"锚点相互矛盾: {exc}") from exc

        now = utc_now()
        record = TaskRecord(
            id=uuid.uuid4().hex,
            gross_weight=spec.gross_weight,
            paper_type=spec.paper_type,
            moisture_feature=spec.moisture_feature,
            base_features=dict(spec.base_features),
            lo=spec.lo,
            hi=spec.hi,
            trees=spec.trees,
            anchors=anchor_map,
            thresholds=thresholds,
            solution=solution,
            created_at=now,
            updated_at=now,
        )
        self._tasks[record.id] = record
        return record

    def add_anchors(
        self, record: TaskRecord, new_anchors: list[Anchor]
    ) -> tuple[TaskRecord, list[Anchor]]:
        """补录锚点。

        返回 (记录, 实际新增的锚点)。重复刻度且数值一致视为幂等无操作;
        重复刻度但数值不一致、或与既有锚点的单调性冲突时抛 ContradictionError,
        调用方保证不修改记录。
        """
        merged = dict(record.anchors)
        added: list[Anchor] = []
        for a in new_anchors:
            if not (record.lo <= a.moisture <= record.hi):
                raise ValueError(
                    f"锚点刻度 {a.moisture} 超出区间 [{record.lo}, {record.hi}]"
                )
            value = Fraction(str(a.measured_dry_weight))
            if a.moisture in merged:
                if merged[a.moisture] != value:
                    raise ContradictionError(
                        f"刻度 {a.moisture} 已有锚点值 {float(merged[a.moisture])}, "
                        f"与新值 {float(value)} 不一致"
                    )
                continue
            merged[a.moisture] = value
            added.append(a)

        if not added:
            return record, []

        def f_at(x: int) -> int:
            feats: dict[str, Union[int, float]] = dict(record.base_features)
            feats["gross_weight"] = record.gross_weight
            feats[record.moisture_feature] = x
            return evaluate_forest(record.trees, feats)

        # 先在草稿上重算; 抛错时 record 完全不动
        new_solution = build_solution(
            record.lo, record.hi, f_at, record.thresholds, merged
        )
        record.anchors = merged
        record.solution = new_solution
        record.updated_at = utc_now()
        return record, added

    def estimate(self, record: TaskRecord, x: int) -> dict[str, object]:
        if not (record.lo <= x <= record.hi):
            raise ValueError(
                f"查询刻度 {x} 超出区间 [{record.lo}, {record.hi}]"
            )
        seg_lo, seg_hi = record.solution.segment_of(x)
        return {
            "task_id": record.id,
            "moisture": x,
            "original_estimate": record.solution.original_estimate(x),
            "corrected_estimate": float(record.solution.corrected_estimate(x)),
            "segment_lo": seg_lo,
            "segment_hi": seg_hi,
        }


store = TaskStore()
