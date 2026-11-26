"""FastAPI 入口: 任务创建、估重查询、锚点补录、探头零点偏移排查。

补录锚点若与既有锚点矛盾 (同刻度不同值, 或破坏单调不增),
返回 409 且保留原估重结果不变。

零点偏移排查: 在已有估重任务上开单, 用回单 (读数 + 实测干重) 把
候选偏移区间逐步筛小; 多解时按“最坏情况剩余偏移最少”给出带编号的
复测读数建议; 迟到回单可引用旧建议号, 按其原读数入单重算。
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request

from app import __version__
from app.drift import interval_count
from app.models import (
    AnchorAdd,
    AnchorInfo,
    DriftOrderCreate,
    DriftOrderDetail,
    DriftOrderSummary,
    EstimateOut,
    HealthOut,
    OffsetIntervalOut,
    ReceiptCreate,
    ReceiptOut,
    SuggestionOut,
    TaskCreate,
    TaskSummary,
    utc_now,
)
from app.solver import ContradictionError
from app.storage import (
    DriftOrderRecord,
    ReceiptLimitError,
    ReceiptRecord,
    SuggestionRecord,
    TaskRecord,
    drift_store,
    store,
)
from app.trees import TreeFeatureError

app = FastAPI(
    title="废纸磅房估重服务",
    description=(
        "录入整数回归树与毛重/纸类, 在含水率整数刻度区间上求"
        "锚点钉住、随含水率单调不增、与原估重平方偏差和最小的修正值。"
        "区间最多 10 亿个整数, 求解不逐点展开。"
        "另提供含水率探头零点偏移排查: 开单后提交回单 (读数+实测干重), "
        "服务以区间形式返回全部可行偏移, 并在多解时建议下一次复测读数。"
    ),
    version=__version__,
    openapi_tags=[
        {"name": "tasks", "description": "估重任务的创建与查询"},
        {"name": "anchors", "description": "实测干重锚点补录 (矛盾拒绝并保留原结果)"},
        {"name": "estimate", "description": "按含水率刻度查询原估重与修正值"},
        {
            "name": "drift",
            "description": (
                "含水率探头零点偏移排查: 开单 -> 按建议复测 -> 补交回单 -> "
                "可行偏移区间逐步缩小。迟到回单填旧建议号, 按该建议的原读数入单重算。"
            ),
        },
        {"name": "meta", "description": "健康检查"},
    ],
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


# ---------- 含水率探头零点偏移排查单 ----------


def _suggestion_out(order: DriftOrderRecord, s: SuggestionRecord) -> SuggestionOut:
    return SuggestionOut(
        id=s.id,
        reading=s.reading,
        worst_case_remaining=s.worst_case_remaining,
        active=(s.id == order.current_suggestion_id),
        created_at=s.created_at,
    )


def _receipt_out(r: ReceiptRecord) -> ReceiptOut:
    return ReceiptOut(
        seq=r.seq,
        reading=r.reading,
        measured_dry_weight=r.measured_dry_weight,
        suggestion_id=r.suggestion_id,
        created_at=r.created_at,
    )


def _drift_summary(order: DriftOrderRecord) -> DriftOrderSummary:
    return DriftOrderSummary(
        id=order.id,
        task_id=order.task_id,
        task_lo=order.task_lo,
        task_hi=order.task_hi,
        offset_lo=order.offset_lo,
        offset_hi=order.offset_hi,
        tolerance=order.tolerance,
        candidate_count=len(order.candidate_readings),
        receipt_count=len(order.receipts),
        feasible_count=interval_count(order.feasible),
        feasible_interval_count=len(order.feasible),
        current_suggestion_id=order.current_suggestion_id,
        created_at=order.created_at,
        updated_at=order.updated_at,
    )


def _drift_detail(order: DriftOrderRecord) -> DriftOrderDetail:
    current = drift_store.current_suggestion(order)
    return DriftOrderDetail(
        **_drift_summary(order).model_dump(),
        candidate_readings=list(order.candidate_readings),
        feasible_intervals=[
            OffsetIntervalOut(lo=lo, hi=hi, count=hi - lo + 1)
            for lo, hi in order.feasible
        ],
        receipts=[_receipt_out(r) for r in order.receipts],
        current_suggestion=(
            _suggestion_out(order, current) if current is not None else None
        ),
        suggestions=[_suggestion_out(order, s) for s in order.suggestions],
    )


@app.post(
    "/tasks/{task_id}/drift-orders",
    response_model=DriftOrderDetail,
    status_code=201,
    tags=["drift"],
    summary="在已有估重任务上开零点偏移排查单",
    description=(
        "填整数偏移闭区间 (至多 10 亿个整数)、整数干重误差上限和最多 20 个"
        "候选复测读数。读数 r 加偏移 δ 得真实刻度 x = r + δ; 偏移 δ 可行, "
        "当且仅当每张回单换算后都落在任务区间内, 且各树命中叶值之和与实测"
        "干重相差不超过误差上限。开单即返回全部可行偏移 (区间形式) 与首个建议。"
    ),
)
async def create_drift_order(task_id: str, spec: DriftOrderCreate) -> DriftOrderDetail:
    try:
        task = store.get(task_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
    async with drift_store.lock:
        order = drift_store.create_order(task, spec)
    return _drift_detail(order)


@app.get(
    "/drift-orders",
    response_model=list[DriftOrderSummary],
    tags=["drift"],
    summary="列出全部排查单",
)
def list_drift_orders() -> list[DriftOrderSummary]:
    return [_drift_summary(o) for o in drift_store.all().values()]


@app.get(
    "/drift-orders/{order_id}",
    response_model=DriftOrderDetail,
    tags=["drift"],
    summary="排查单详情 (回单、可行偏移区间与建议同源重算, 必然相符)",
)
def get_drift_order(order_id: str) -> DriftOrderDetail:
    try:
        order = drift_store.get(order_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"排查单 {order_id} 不存在")
    return _drift_detail(order)


@app.post(
    "/drift-orders/{order_id}/receipts",
    response_model=DriftOrderDetail,
    status_code=201,
    tags=["drift"],
    summary="补交回单 (填读数或建议编号), 与现有回单一起重算",
    description=(
        "回单记整数读数与整数实测干重, 每单最多 24 张。读数可直接填 `reading`"
        " (须为开单时的候选复测读数), 或填 `suggestion_id` 按该建议的原读数入单 —— "
        "**迟到回单**填旧建议号, 仍按旧建议的原读数入单, 并与现有回单一起重算。"
        "合法回单一律照收: 即使把可行偏移全部排除, 也照收并撤下当前建议。"
    ),
)
async def add_receipt(order_id: str, payload: ReceiptCreate) -> DriftOrderDetail:
    try:
        order = drift_store.get(order_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"排查单 {order_id} 不存在")
    async with drift_store.lock:
        try:
            order = drift_store.add_receipt(order, payload)
        except ReceiptLimitError as exc:
            raise HTTPException(
                status_code=409,
                detail={"error": "receipt_limit_exceeded", "message": str(exc)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _drift_detail(order)


@app.get(
    "/drift-orders/{order_id}/receipts",
    response_model=list[ReceiptOut],
    tags=["drift"],
    summary="查看本单全部回单",
)
def list_receipts(order_id: str) -> list[ReceiptOut]:
    try:
        order = drift_store.get(order_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"排查单 {order_id} 不存在")
    return [_receipt_out(r) for r in order.receipts]


@app.get(
    "/drift-orders/{order_id}/suggestions",
    response_model=list[SuggestionOut],
    tags=["drift"],
    summary="查看建议历史 (含已撤下的, 供迟到回单引用)",
)
def list_suggestions(order_id: str) -> list[SuggestionOut]:
    try:
        order = drift_store.get(order_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"排查单 {order_id} 不存在")
    return [_suggestion_out(order, s) for s in order.suggestions]
