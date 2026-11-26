"""FastAPI 入口: 任务创建、估重查询、锚点补录。

补录锚点若与既有锚点矛盾 (同刻度不同值, 或破坏单调不增),
返回 409 且保留原估重结果不变。
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request

from app import __version__
from app.models import (
    AnchorAdd,
    AnchorInfo,
    EstimateOut,
    HealthOut,
    TaskCreate,
    TaskSummary,
    utc_now,
)
from app.solver import ContradictionError
from app.storage import TaskRecord, store
from app.trees import TreeFeatureError

app = FastAPI(
    title="废纸磅房估重服务",
    description=(
        "录入整数回归树与毛重/纸类, 在含水率整数刻度区间上求"
        "锚点钉住、随含水率单调不增、与原估重平方偏差和最小的修正值。"
        "区间最多 10 亿个整数, 求解不逐点展开。"
    ),
    version=__version__,
)


def _summary(record: TaskRecord) -> TaskSummary:
    return TaskSummary(
        id=record.id,
        gross_weight=record.gross_weight,
        paper_type=record.paper_type,
        moisture_feature=record.moisture_feature,
        lo=record.lo,
        hi=record.hi,
        tick_count=record.hi - record.lo + 1,
        tree_count=len(record.trees),
        anchor_count=len(record.anchors),
        solution_segment_count=len(record.solution.block_ends),
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


@app.get("/health", response_model=HealthOut, tags=["meta"])
def health() -> HealthOut:
    return HealthOut(
        status="ok",
        version=__version__,
        task_count=len(store.all()),
        now=utc_now(),
    )


@app.post("/tasks", response_model=TaskSummary, status_code=201, tags=["tasks"])
async def create_task(spec: TaskCreate) -> TaskSummary:
    async with store.lock:
        try:
            record = store.create_task(spec)
        except ContradictionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except TreeFeatureError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _summary(record)


@app.get("/tasks", response_model=list[TaskSummary], tags=["tasks"])
def list_tasks() -> list[TaskSummary]:
    return [_summary(r) for r in store.all().values()]


@app.get("/tasks/{task_id}", response_model=TaskSummary, tags=["tasks"])
def get_task(task_id: str) -> TaskSummary:
    try:
        return _summary(store.get(task_id))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")


@app.get(
    "/tasks/{task_id}/anchors",
    response_model=list[AnchorInfo],
    tags=["anchors"],
)
def list_anchors(task_id: str) -> list[AnchorInfo]:
    try:
        record = store.get(task_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
    return [
        AnchorInfo(moisture=m, measured_dry_weight=float(v))
        for m, v in sorted(record.anchors.items())
    ]


@app.post(
    "/tasks/{task_id}/anchors",
    response_model=TaskSummary,
    tags=["anchors"],
)
async def add_anchors(task_id: str, payload: AnchorAdd) -> TaskSummary:
    try:
        record = store.get(task_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
    async with store.lock:
        try:
            record, added = store.add_anchors(record, payload.anchors)
        except ContradictionError as exc:
            # 关键语义: 拒绝补录, 原估重结果原样保留
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "anchor_contradiction",
                    "message": str(exc),
                    "rejected": [
                        {"moisture": a.moisture, "measured_dry_weight": a.measured_dry_weight}
                        for a in payload.anchors
                    ],
                    "anchor_count_kept": len(record.anchors),
                },
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _summary(record)


@app.get(
    "/tasks/{task_id}/estimate",
    response_model=EstimateOut,
    tags=["estimate"],
)
def estimate(task_id: str, moisture: int) -> EstimateOut:
    try:
        record = store.get(task_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
    try:
        return EstimateOut(**store.estimate(record, moisture))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"service": "waste-paper-estimator", "docs": "/docs"}
