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
from typing import Optional, Union

from app.drift import feasible_offsets, suggest_reading
from app.models import (
    MAX_RECEIPTS_PER_ORDER,
    Anchor,
    DriftOrderCreate,
    ReceiptCreate,
    TaskCreate,
    utc_now,
)
from app.solver import ContradictionError, Solution, build_segments, build_solution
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


# ---------- 含水率探头零点偏移排查单 ----------


class ReceiptLimitError(ValueError):
    """回单数超过每单上限 (24 张), 路由层映射为 409。"""


def task_f_segments(record: TaskRecord) -> list[tuple[int, int, int]]:
    """任务的原估重常数段 [(lo, hi, f)], 覆盖整个任务区间。

    只依赖任务创建后不可变的字段 (区间/树/阈值), 与锚点无关;
    复用求解器的分段逻辑, 不逐点展开。
    """

    def f_at(x: int) -> int:
        feats: dict[str, Union[int, float]] = dict(record.base_features)
        feats["gross_weight"] = record.gross_weight
        feats[record.moisture_feature] = x
        return evaluate_forest(record.trees, feats)

    segments = build_segments(record.lo, record.hi, f_at, record.thresholds, {})
    return [(s.lo, s.hi, s.f) for s in segments]


@dataclass
class ReceiptRecord:
    seq: int
    reading: int              # 入单读数 (迟到回单按旧建议号的原读数)
    measured_dry_weight: int
    suggestion_id: Optional[int]
    created_at: datetime


@dataclass
class SuggestionRecord:
    id: int
    reading: int
    worst_case_remaining: int
    receipt_count_at_issue: int
    created_at: datetime


@dataclass
class DriftOrderRecord:
    id: str
    task_id: str
    task_lo: int
    task_hi: int
    offset_lo: int
    offset_hi: int
    tolerance: int
    candidate_readings: list[int]      # 有序去重后的候选复测读数
    segments: list[tuple[int, int, int]]  # 开单时任务的原估重常数段快照
    receipts: list[ReceiptRecord]
    feasible: list[tuple[int, int]]    # 当前可行偏移区间并 (有序不交)
    suggestions: list[SuggestionRecord]  # 全部历史建议 (含已撤下的)
    current_suggestion_id: Optional[int]
    next_suggestion_id: int
    created_at: datetime
    updated_at: datetime


class DriftOrderStore:
    """排查单存储与业务编排。

    回单只会增加约束, 可行偏移集合随回单调不减地缩小; 每次变更后
    立即重算可行偏移与建议, 因此查询时回单/偏移/建议必然相符。
    """

    def __init__(self) -> None:
        self._orders: dict[str, DriftOrderRecord] = {}
        self._lock = asyncio.Lock()

    @property
    def lock(self) -> asyncio.Lock:
        return self._lock

    def get(self, order_id: str) -> DriftOrderRecord:
        if order_id not in self._orders:
            raise KeyError(order_id)
        return self._orders[order_id]

    def all(self) -> dict[str, DriftOrderRecord]:
        return self._orders

    def suggestion_by_id(
        self, order: DriftOrderRecord, suggestion_id: int
    ) -> Optional[SuggestionRecord]:
        for s in order.suggestions:
            if s.id == suggestion_id:
                return s
        return None

    def current_suggestion(self, order: DriftOrderRecord) -> Optional[SuggestionRecord]:
        if order.current_suggestion_id is None:
            return None
        return self.suggestion_by_id(order, order.current_suggestion_id)

    def _refresh(self, order: DriftOrderRecord) -> None:
        """按当前全部回单重算可行偏移与建议 (回单只增不减, 重算结果即最新状态)。"""
        receipts = [(r.reading, r.measured_dry_weight) for r in order.receipts]
        order.feasible = feasible_offsets(
            order.segments, receipts, order.offset_lo, order.offset_hi, order.tolerance
        )
        result = suggest_reading(
            order.segments,
            order.feasible,
            order.candidate_readings,
            order.task_lo,
            order.task_hi,
            order.tolerance,
        )
        if result is None:
            # 单解/无解/无合规读数/无法保证排除偏移: 撤下当前建议
            order.current_suggestion_id = None
            return
        reading, worst = result
        current = self.current_suggestion(order)
        if current is not None and current.reading == reading:
            current.worst_case_remaining = worst  # 同一读数: 沿用编号, 同步最坏值
            return
        suggestion = SuggestionRecord(
            id=order.next_suggestion_id,
            reading=reading,
            worst_case_remaining=worst,
            receipt_count_at_issue=len(order.receipts),
            created_at=utc_now(),
        )
        order.next_suggestion_id += 1
        order.suggestions.append(suggestion)
        order.current_suggestion_id = suggestion.id

    def create_order(
        self, task: TaskRecord, spec: DriftOrderCreate
    ) -> DriftOrderRecord:
        now = utc_now()
        order = DriftOrderRecord(
            id=uuid.uuid4().hex,
            task_id=task.id,
            task_lo=task.lo,
            task_hi=task.hi,
            offset_lo=spec.offset_lo,
            offset_hi=spec.offset_hi,
            tolerance=spec.tolerance,
            candidate_readings=sorted(set(spec.candidate_readings)),
            segments=task_f_segments(task),
            receipts=[],
            feasible=[],
            suggestions=[],
            current_suggestion_id=None,
            next_suggestion_id=1,
            created_at=now,
            updated_at=now,
        )
        self._refresh(order)
        self._orders[order.id] = order
        return order

    def add_receipt(
        self, order: DriftOrderRecord, payload: ReceiptCreate
    ) -> DriftOrderRecord:
        """补交回单并和现有回单一起重算。

        合法回单 (读数在候选内、或引用了本单已发的建议编号) 一律照收,
        即使它把可行偏移全部排除 —— 此时撤下当前建议即可。
        """
        if payload.suggestion_id is not None:
            suggestion = self.suggestion_by_id(order, payload.suggestion_id)
            if suggestion is None:
                raise ValueError(
                    f"建议编号 {payload.suggestion_id} 在本单不存在"
                )
            reading = suggestion.reading  # 迟到回单: 按旧建议号的原读数入单
        else:
            assert payload.reading is not None  # 模型层保证二选一
            reading = payload.reading
            if reading not in set(order.candidate_readings):
                raise ValueError(
                    f"读数 {reading} 不在本单的候选复测读数中"
                )
        if len(order.receipts) >= MAX_RECEIPTS_PER_ORDER:
            raise ReceiptLimitError(
                f"每单最多 {MAX_RECEIPTS_PER_ORDER} 张回单, 本单已满"
            )
        order.receipts.append(
            ReceiptRecord(
                seq=len(order.receipts) + 1,
                reading=reading,
                measured_dry_weight=payload.measured_dry_weight,
                suggestion_id=payload.suggestion_id,
                created_at=utc_now(),
            )
        )
        self._refresh(order)
        order.updated_at = utc_now()
        return order


drift_store = DriftOrderStore()
