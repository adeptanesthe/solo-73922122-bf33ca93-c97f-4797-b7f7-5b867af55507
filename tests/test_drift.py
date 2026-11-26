"""零点偏移排查: 单元测试 (对照逐偏移暴力枚举) + HTTP 全链路测试。"""

from __future__ import annotations

import random

import pytest
from fastapi.testclient import TestClient

from app.drift import (
    feasible_offsets,
    intersect_intervals,
    interval_count,
    suggest_reading,
    worst_case_remaining,
)
from app.main import app

client = TestClient(app)


# ---------- 暴力对照实现 (逐偏移/逐化验结果枚举, 仅小规模) ----------


def _f_at(segments: list[tuple[int, int, int]], x: int) -> int | None:
    for lo, hi, v in segments:
        if lo <= x <= hi:
            return v
    return None


def brute_feasible(
    segments, receipts, offset_lo, offset_hi, tolerance, task_lo, task_hi
) -> list[int]:
    """逐偏移枚举可行集 (对照用)。"""
    out = []
    for d in range(offset_lo, offset_hi + 1):
        ok = True
        for r, m in receipts:
            x = r + d
            v = _f_at(segments, x) if task_lo <= x <= task_hi else None
            if v is None or abs(v - m) > tolerance:
                ok = False
                break
        if ok:
            out.append(d)
    return out


def brute_worst(pieces: list[tuple[int, int]], tolerance: int) -> int:
    """逐化验结果枚举最坏剩余 (对照用)。"""
    values = [v for v, _ in pieces]
    worst = 0
    for m in range(min(values) - tolerance, max(values) + tolerance + 1):
        remaining = sum(c for v, c in pieces if abs(v - m) <= tolerance)
        worst = max(worst, remaining)
    return worst


def brute_suggest(
    segments, feasible_set, candidates, task_lo, task_hi, tolerance
) -> tuple[int, int] | None:
    """逐读数逐偏移枚举的建议 (对照用)。"""
    total = len(feasible_set)
    if total <= 1:
        return None
    s_min, s_max = min(feasible_set), max(feasible_set)
    best = None
    for r in sorted(set(candidates)):
        if r + s_min < task_lo or r + s_max > task_hi:
            continue
        counts: dict[int, int] = {}
        for d in feasible_set:
            v = _f_at(segments, r + d)
            assert v is not None  # 合规读数下所有可行偏移都在区间内
            counts[v] = counts.get(v, 0) + 1
        worst = brute_worst(list(counts.items()), tolerance)
        if best is None or worst < best[0]:
            best = (worst, r)
    if best is None or best[0] >= total:
        return None
    return best[1], best[0]


def random_segments(rng: random.Random, task_hi: int):
    """随机切分 [0, task_hi] 为常数段。"""
    cuts = sorted(rng.sample(range(1, task_hi + 1), rng.randint(0, min(6, task_hi))))
    bounds = [0] + cuts + [task_hi + 1]
    return [
        (bounds[i], bounds[i + 1] - 1, rng.randint(0, 30))
        for i in range(len(bounds) - 1)
    ]


# ---------- 纯函数单元测试 ----------


def test_intersect_intervals_basic() -> None:
    assert intersect_intervals([(0, 10)], [(3, 5)]) == [(3, 5)]
    assert intersect_intervals([(0, 2), (5, 8)], [(1, 6)]) == [(1, 2), (5, 6)]
    assert intersect_intervals([(0, 1)], [(2, 3)]) == []
    assert intersect_intervals([], [(0, 1)]) == []
    assert interval_count([(0, 2), (5, 5)]) == 4


def test_worst_case_matches_brute() -> None:
    rng = random.Random(20261126)
    for _ in range(500):
        pieces = [
            (rng.randint(0, 20), rng.randint(1, 5))
            for _ in range(rng.randint(1, 6))
        ]
        tol = rng.randint(0, 10)
        assert worst_case_remaining(pieces, tol) == brute_worst(pieces, tol)


def test_feasible_matches_brute_random() -> None:
    """区间化可行偏移与逐偏移枚举一致 (含区间外剔除)。"""
    rng = random.Random(20261126)
    for _ in range(400):
        task_hi = rng.randint(0, 12)
        segments = random_segments(rng, task_hi)
        offset_lo = rng.randint(-8, 0)
        offset_hi = rng.randint(offset_lo, offset_lo + 10)
        tol = rng.randint(0, 8)
        receipts = [
            (rng.randint(-3, task_hi + 3), rng.randint(0, 30))
            for _ in range(rng.randint(0, 4))
        ]
        got = feasible_offsets(segments, receipts, offset_lo, offset_hi, tol)
        want = brute_feasible(
            segments, receipts, offset_lo, offset_hi, tol, 0, task_hi
        )
        assert [d for lo, hi in got for d in range(lo, hi + 1)] == want


def test_suggest_matches_brute_random() -> None:
    """建议读数与暴力枚举一致: 合规性、最坏情况、同分取小、无保证不建议。"""
    rng = random.Random(20261126)
    for _ in range(400):
        task_hi = rng.randint(1, 12)
        segments = random_segments(rng, task_hi)
        offset_lo = rng.randint(-6, 0)
        offset_hi = rng.randint(offset_lo, offset_lo + 8)
        tol = rng.randint(0, 6)
        receipts = [
            (rng.randint(-2, task_hi + 2), rng.randint(0, 30))
            for _ in range(rng.randint(0, 3))
        ]
        feasible = feasible_offsets(segments, receipts, offset_lo, offset_hi, tol)
        feasible_set = [d for lo, hi in feasible for d in range(lo, hi + 1)]
        candidates = rng.sample(
            range(-3, task_hi + 4), rng.randint(0, min(5, task_hi + 7))
        )
        got = suggest_reading(segments, feasible, candidates, 0, task_hi, tol)
        want = brute_suggest(
            segments, feasible_set, candidates, 0, task_hi, tol
        )
        assert got == want, (
            segments, receipts, (offset_lo, offset_hi), tol, candidates, got, want,
        )


def test_interval_constraint_filters_offsets() -> None:
    """回单换算后必须落在任务区间: 只由区间约束筛掉偏移。"""
    segments = [(0, 10, 50)]
    # 读数 8: x=8+δ ∈ [0,10] => δ ∈ [-8,2]; 与 [-5,5] 交得 [-5,2]
    got = feasible_offsets(segments, [(8, 50)], -5, 5, tolerance=0)
    assert got == [(-5, 2)]


def test_suggest_skips_reading_that_leaves_task_interval() -> None:
    """建议的读数须在每个可行偏移下都换算进任务区间, 否则不得入选。"""
    segments = [(0, 5, 100), (6, 10, 50)]
    feasible = [(0, 4)]  # r 合规范围: [0-0, 10-4] = [0,6]
    # 读数 9 在 δ>=2 时换算到区间外, 不得建议; 只能选 3
    got = suggest_reading(segments, feasible, [9, 3], 0, 10, tolerance=5)
    assert got == (3, 3)


def test_no_suggestion_when_cannot_eliminate() -> None:
    """最优读数也无法保证排除任何偏移时不给建议。"""
    segments = [(0, 99, 60)]  # 单段: 任何读数都换算到同一个值
    feasible = [(0, 9)]
    assert suggest_reading(segments, feasible, [15, 20], 0, 99, tolerance=5) is None
    # 单解/无解也不给建议
    assert suggest_reading(segments, [(3, 3)], [15], 0, 99, 5) is None
    assert suggest_reading(segments, [], [15], 0, 99, 5) is None


def test_billion_offsets_not_expanded() -> None:
    """10 亿个候选偏移: 区间化计算毫秒级返回, 不逐个展开。"""
    import time

    segments = [(0, 10, 100), (11, 20, 80), (21, 999_999_999, 60)]
    start = time.perf_counter()
    feasible = feasible_offsets(
        segments, [(15, 78), (16, 61)], -500_000_000, 499_999_999, tolerance=5
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0
    # (15,78): f=80 -> x∈[11,20] -> δ∈[-4,5]; (16,61): f=60 -> x∈[21,hi] -> δ∈[5,hi-16]
    assert feasible == [(5, 5)]
    assert interval_count(feasible) == 1


# ---------- HTTP 全链路测试 ----------


def _task_payload() -> dict:
    return {
        "gross_weight": 1000,
        "paper_type": "OCC",
        "lo": 0,
        "hi": 99,
        "trees": [
            {
                "feature": "moisture",
                "threshold": 10,
                "left": {"value": 100},
                "right": {
                    "feature": "moisture",
                    "threshold": 20,
                    "left": {"value": 80},
                    "right": {"value": 60},
                },
            }
        ],
        "anchors": [],
    }


def _order_payload(**overrides) -> dict:
    payload = {
        "offset_lo": 0,
        "offset_hi": 9,
        "tolerance": 5,
        "candidate_readings": [15, 16, 17],
    }
    payload.update(overrides)
    return payload


@pytest.fixture()
def task_id() -> str:
    resp = client.post("/tasks", json=_task_payload())
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


@pytest.fixture()
def order(task_id: str) -> dict:
    resp = client.post(f"/tasks/{task_id}/drift-orders", json=_order_payload())
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_create_order_validation(task_id: str) -> None:
    bad_payloads = [
        _order_payload(offset_lo=5, offset_hi=4),            # 上界小于下界
        _order_payload(offset_lo=0, offset_hi=1_000_000_000),  # 超过 10 亿个整数
        _order_payload(tolerance=-1),                        # 误差上限为负
        _order_payload(tolerance=1.5),                       # 误差上限非整数
        _order_payload(candidate_readings=list(range(21))),  # 超过 20 个候选
        _order_payload(candidate_readings=[15, 15]),         # 候选重复
        _order_payload(candidate_readings=[15.5]),           # 候选非整数
    ]
    for payload in bad_payloads:
        resp = client.post(f"/tasks/{task_id}/drift-orders", json=payload)
        assert resp.status_code == 422, (payload, resp.text)


def test_create_order_task_not_found() -> None:
    resp = client.post("/tasks/nope/drift-orders", json=_order_payload())
    assert resp.status_code == 404


def test_create_order_initial_state(order: dict) -> None:
    assert order["receipt_count"] == 0
    assert order["feasible_count"] == 10
    assert order["feasible_intervals"] == [{"lo": 0, "hi": 9, "count": 10}]
    # 首个建议: 读数 16, 最坏情况剩余 5
    sugg = order["current_suggestion"]
    assert sugg["id"] == 1 and sugg["reading"] == 16
    assert sugg["worst_case_remaining"] == 5 and sugg["active"] is True
    assert order["current_suggestion_id"] == 1


def test_full_lifecycle_with_late_receipt(task_id: str, order: dict) -> None:
    """开单 -> 按建议复测 -> 迟到回单 -> 定解 -> 排除全部偏移仍照收。"""
    oid = order["id"]

    # 1. 按建议 1 复测: 读数 16, 实测 78
    r = client.post(
        f"/drift-orders/{oid}/receipts",
        json={"suggestion_id": 1, "measured_dry_weight": 78},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["receipts"][-1]["reading"] == 16
    assert body["receipts"][-1]["suggestion_id"] == 1
    assert body["feasible_intervals"] == [{"lo": 0, "hi": 4, "count": 5}]
    # 新建议: 读数 17, 编号 2
    assert body["current_suggestion"]["id"] == 2
    assert body["current_suggestion"]["reading"] == 17
    assert body["current_suggestion"]["worst_case_remaining"] == 4

    # 2. 迟到回单: 引用旧建议号 1, 须按其原读数 16 入单 (而非当前建议的 17)
    r = client.post(
        f"/drift-orders/{oid}/receipts",
        json={"suggestion_id": 1, "measured_dry_weight": 79},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["receipts"][-1]["reading"] == 16
    assert body["receipts"][-1]["suggestion_id"] == 1
    assert body["receipt_count"] == 2
    # 与现有回单一起重算: 可行集不变, 建议仍保持编号 2
    assert body["feasible_intervals"] == [{"lo": 0, "hi": 4, "count": 5}]
    assert body["current_suggestion"]["id"] == 2
    assert body["current_suggestion"]["reading"] == 17

    # 3. 按建议 2 复测: 读数 17, 实测 63 -> 唯一解 δ=4, 建议撤下
    r = client.post(
        f"/drift-orders/{oid}/receipts",
        json={"suggestion_id": 2, "measured_dry_weight": 63},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["receipts"][-1]["reading"] == 17
    assert body["feasible_intervals"] == [{"lo": 4, "hi": 4, "count": 1}]
    assert body["feasible_count"] == 1
    assert body["current_suggestion"] is None
    assert body["current_suggestion_id"] is None

    # 4. 合法回单排除所有偏移: 照收, 建议保持撤下
    r = client.post(
        f"/drift-orders/{oid}/receipts",
        json={"reading": 15, "measured_dry_weight": 100},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["receipt_count"] == 4
    assert body["feasible_count"] == 0
    assert body["feasible_intervals"] == []
    assert body["current_suggestion"] is None

    # 5. 查询一致性: 回单/偏移/建议同源
    detail = client.get(f"/drift-orders/{oid}").json()
    assert [rc["reading"] for rc in detail["receipts"]] == [16, 16, 17, 15]
    assert [rc["measured_dry_weight"] for rc in detail["receipts"]] == [78, 79, 63, 100]
    assert detail["feasible_count"] == 0
    assert detail["current_suggestion"] is None
    # 建议历史保留 (含已撤下的), 供迟到回单引用
    history = detail["suggestions"]
    assert [(s["id"], s["reading"], s["active"]) for s in history] == [
        (1, 16, False),
        (2, 17, False),
    ]
    # 汇总列表与详情一致
    summaries = client.get("/drift-orders").json()
    mine = [s for s in summaries if s["id"] == oid]
    assert len(mine) == 1 and mine[0]["feasible_count"] == 0
    assert mine[0]["receipt_count"] == 4


def test_receipt_validation_errors(task_id: str, order: dict) -> None:
    oid = order["id"]
    url = f"/drift-orders/{oid}/receipts"
    # reading 与 suggestion_id 同时填 / 都不填
    assert client.post(url, json={"reading": 15, "suggestion_id": 1,
                                  "measured_dry_weight": 1}).status_code == 422
    assert client.post(url, json={"measured_dry_weight": 1}).status_code == 422
    # 读数不在候选内
    assert client.post(url, json={"reading": 99,
                                  "measured_dry_weight": 1}).status_code == 422
    # 建议号不存在
    assert client.post(url, json={"suggestion_id": 99,
                                  "measured_dry_weight": 1}).status_code == 422
    # 非整数实测/读数
    assert client.post(url, json={"reading": 15,
                                  "measured_dry_weight": 1.5}).status_code == 422
    assert client.post(url, json={"reading": 15.5,
                                  "measured_dry_weight": 1}).status_code == 422
    # 全部失败后状态不变
    detail = client.get(f"/drift-orders/{oid}").json()
    assert detail["receipt_count"] == 0
    assert detail["feasible_count"] == 10


def test_receipt_limit_24(task_id: str) -> None:
    resp = client.post(
        f"/tasks/{task_id}/drift-orders",
        json=_order_payload(candidate_readings=[15]),
    )
    assert resp.status_code == 201
    oid = resp.json()["id"]
    url = f"/drift-orders/{oid}/receipts"
    for i in range(24):  # 同一读数可重复回单 (复测多次), 24 张内都合法
        r = client.post(url, json={"reading": 15, "measured_dry_weight": 78})
        assert r.status_code == 201, (i, r.text)
    r = client.post(url, json={"reading": 15, "measured_dry_weight": 78})
    assert r.status_code == 409
    assert r.json()["detail"]["error"] == "receipt_limit_exceeded"
    assert client.get(f"/drift-orders/{oid}").json()["receipt_count"] == 24


def test_suggestion_ids_are_per_order(task_id: str) -> None:
    """建议编号单内递增; 跨单引用建议号视为不存在。"""
    ids = []
    for _ in range(2):
        resp = client.post(f"/tasks/{task_id}/drift-orders", json=_order_payload())
        assert resp.status_code == 201
        ids.append(resp.json()["id"])
    a, b = ids
    # 两单各自从 1 开始编号
    assert client.get(f"/drift-orders/{a}").json()["current_suggestion"]["id"] == 1
    assert client.get(f"/drift-orders/{b}").json()["current_suggestion"]["id"] == 1
    # 在单 a 消耗建议 1 后, 单 b 的建议 1 不受影响
    client.post(f"/drift-orders/{a}/receipts",
                json={"suggestion_id": 1, "measured_dry_weight": 78})
    r = client.post(f"/drift-orders/{b}/receipts",
                    json={"suggestion_id": 2, "measured_dry_weight": 78})
    assert r.status_code == 422  # 单 b 从未发过建议 2


def test_order_not_found() -> None:
    assert client.get("/drift-orders/nope").status_code == 404
    assert client.get("/drift-orders/nope/receipts").status_code == 404
    assert client.get("/drift-orders/nope/suggestions").status_code == 404
    r = client.post("/drift-orders/nope/receipts",
                    json={"reading": 1, "measured_dry_weight": 1})
    assert r.status_code == 404


def test_huge_offset_interval_over_http(task_id: str) -> None:
    """10 亿个候选偏移开单: 不逐个展开, 立即返回。"""
    resp = client.post(
        f"/tasks/{task_id}/drift-orders",
        json=_order_payload(offset_lo=-500_000_000, offset_hi=499_999_999,
                            candidate_readings=[]),
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["feasible_count"] == 1_000_000_000
    assert body["feasible_intervals"] == [
        {"lo": -500_000_000, "hi": 499_999_999, "count": 1_000_000_000}
    ]
    assert body["current_suggestion"] is None  # 无候选读数 -> 无建议


def test_query_consistency_after_each_receipt(task_id: str, order: dict) -> None:
    """每补一张回单, 详情中的偏移区间都与独立重算结果一致。"""
    from app.drift import feasible_offsets as recompute

    oid = order["id"]
    segments = [(0, 10, 100), (11, 20, 80), (21, 99, 60)]
    receipts: list[tuple[int, int]] = []
    for reading, measured in [(16, 78), (16, 79), (17, 63), (15, 100)]:
        r = client.post(
            f"/drift-orders/{oid}/receipts",
            json={"reading": reading, "measured_dry_weight": measured},
        )
        assert r.status_code == 201, r.text
        receipts.append((reading, measured))
        detail = client.get(f"/drift-orders/{oid}").json()
        want = recompute(segments, receipts, 0, 9, 5)
        got = [(iv["lo"], iv["hi"]) for iv in detail["feasible_intervals"]]
        assert got == want
        assert detail["feasible_count"] == sum(hi - lo + 1 for lo, hi in want)
        # 建议 (若有) 的读数一定来自候选且当前有效
        if detail["current_suggestion"] is not None:
            assert detail["current_suggestion"]["reading"] in [15, 16, 17]
            assert detail["current_suggestion"]["active"] is True
