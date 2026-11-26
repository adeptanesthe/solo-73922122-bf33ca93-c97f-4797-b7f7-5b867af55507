"""Pydantic 请求/响应模型。

规则:
- 回归树的阈值 (threshold) 与叶值 (value) 必须是整数;
- 含水率刻度区间 [lo, hi] 为闭区间整数, 长度不超过 10 亿;
- 锚点 = (含水率整数刻度, 实测干重)。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_INTERVAL_TICKS = 1_000_000_000
MAX_TREE_NODES = 10_000
MAX_TREES = 100
MAX_ANCHORS = 100_000


class Node(BaseModel):
    """回归树节点。

    叶节点: {"value": 整数叶值}
    分裂节点: {"feature": 特征名, "threshold": 整数阈值,
              "left": 特征值 <= threshold 时走的子树,
              "right": 特征值 > threshold 时走的子树}
    """

    model_config = ConfigDict(strict=True)

    value: Optional[int] = None
    feature: Optional[str] = None
    threshold: Optional[int] = None
    left: Optional["Node"] = None
    right: Optional["Node"] = None

    @model_validator(mode="after")
    def _check_shape(self) -> "Node":
        is_leaf = self.value is not None
        is_split = all(
            v is not None for v in (self.feature, self.threshold, self.left, self.right)
        )
        if is_leaf == is_split:
            raise ValueError(
                "节点必须是叶节点 {'value': int} 或分裂节点 "
                "{'feature', 'threshold', 'left', 'right'} 之一"
            )
        if is_leaf and (
            self.feature is not None
            or self.threshold is not None
            or self.left is not None
            or self.right is not None
        ):
            raise ValueError("叶节点只能包含 value 字段")
        if is_split and not self.feature:
            raise ValueError("feature 名称不能为空")
        return self


Node.model_rebuild()


class Anchor(BaseModel):
    """含水率刻度上的实测干重锚点。"""

    moisture: int = Field(..., description="含水率整数刻度")
    measured_dry_weight: Union[int, float] = Field(
        ..., description="该刻度下实测的干重, 可为小数"
    )


class TaskCreate(BaseModel):
    """创建估重任务。

    毛重与纸类在一个任务内固定; 树可引用 base_features 中的固定特征、
    自动注入的 gross_weight, 以及 moisture_feature 指定的含水率特征。
    """

    model_config = ConfigDict(strict=True)

    gross_weight: int = Field(..., description="固定毛重 (整数)")
    paper_type: str = Field(..., min_length=1, max_length=64, description="纸类")
    moisture_feature: str = Field(
        default="moisture", min_length=1, description="树中表示含水率的特征名"
    )
    base_features: dict[str, Union[int, float]] = Field(
        default_factory=dict, description="固定特征 (毛重会以 gross_weight 自动注入)"
    )
    lo: int = Field(..., description="含水率整数刻度区间下界 (含)")
    hi: int = Field(..., description="含水率整数刻度区间上界 (含)")
    trees: list[Node] = Field(..., min_length=1, max_length=MAX_TREES)
    anchors: list[Anchor] = Field(default_factory=list, max_length=MAX_ANCHORS)

    @model_validator(mode="after")
    def _check_interval(self) -> "TaskCreate":
        if self.hi < self.lo:
            raise ValueError("hi 不能小于 lo")
        if self.hi - self.lo + 1 > MAX_INTERVAL_TICKS:
            raise ValueError(
                f"区间整数个数不能超过 {MAX_INTERVAL_TICKS} (10 亿), "
                f"当前为 {self.hi - self.lo + 1}"
            )
        if self.moisture_feature in self.base_features:
            raise ValueError(
                f"base_features 不能包含含水率特征 {self.moisture_feature!r}, "
                "该特征由查询刻度驱动"
            )
        if "gross_weight" in self.base_features:
            raise ValueError("base_features 不能使用保留特征名 gross_weight")
        positions = [a.moisture for a in self.anchors]
        if len(set(positions)) != len(positions):
            raise ValueError("锚点含水率刻度重复")
        return self


class AnchorAdd(BaseModel):
    anchors: list[Anchor] = Field(..., min_length=1, max_length=MAX_ANCHORS)


class TaskSummary(BaseModel):
    id: str
    gross_weight: int
    paper_type: str
    moisture_feature: str
    lo: int
    hi: int
    tick_count: int
    tree_count: int
    anchor_count: int
    solution_segment_count: int
    created_at: datetime
    updated_at: datetime


class AnchorInfo(BaseModel):
    moisture: int
    measured_dry_weight: float


class EstimateOut(BaseModel):
    task_id: str
    moisture: int
    original_estimate: int = Field(..., description="原估重: 各树命中叶值之和")
    corrected_estimate: float = Field(..., description="修正值 (单调不增, 锚点处等于实测值)")
    segment_lo: int
    segment_hi: int


class HealthOut(BaseModel):
    status: str
    version: str
    task_count: int
    now: datetime


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
