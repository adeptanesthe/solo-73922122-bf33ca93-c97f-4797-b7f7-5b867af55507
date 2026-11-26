"""求解器单元测试 + 与暴力最优解的交叉验证。"""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from app.models import Anchor, Node
from app.solver import (
    ContradictionError,
    build_segments,
    build_solution,
    solve_isotonic,
)
from app.storage import TaskStore
from app.trees import collect_moisture_thresholds, evaluate_forest, validate_forest


# ---------- 暴力最优解: 动态规划, 仅用于小规模 n 的对照 ----------


def brute_force_best(f: list[int], pins: dict[int, Fraction]) -> float:
    """精确暴力最优解 (小 n 对照用)。

    带不增约束的等权 L2 投影, 最优解为分段常数; 自由段的值等于段内 f 的均值,
    钉住段的值等于锚点实测值。候选块值集合 = 所有连续段均值 U 所有锚点值,
    枚举最后一块的 (起点, 候选值) 做划分 DP。
    """
    n = len(f)
    prefix = [0]
    for v in f:
        prefix.append(prefix[-1] + v)

    candidates: set[Fraction] = set(pins.values())
    for l in range(n):
        for r in range(l, n):
            candidates.add(Fraction(prefix[r + 1] - prefix[l], r - l + 1))
    cand = sorted(candidates, reverse=True)  # 降序: 下标越大值越小
    index = {v: j for j, v in enumerate(cand)}

    inf = float("inf")
    # dp[i][j]: 覆盖前 i 个点 (0..i-1), 最右块值 = cand[j] 时的最小 SSE
    dp = [[inf] * len(cand) for _ in range(n + 1)]
    for r in range(1, n + 1):
        for l in range(r):
            block_pins = {x: pins[x] for x in range(l, r) if x in pins}
            for j, value in enumerate(cand):
                if block_pins:
                    # 块内含锚点: 整块必须取唯一的锚点值
                    if len(set(block_pins.values())) != 1:
                        continue
                    if next(iter(block_pins.values())) != value:
                        continue
                block_sse = float(
                    sum((value - f[x]) ** 2 for x in range(l, r))
                )
                if l == 0:
                    dp[r][j] = min(dp[r][j], block_sse)
                else:
                    best_prev = min(dp[l][: j + 1])  # 前一块值 >= 当前块值
                    if best_prev < inf:
                        dp[r][j] = min(dp[r][j], best_prev + block_sse)
    return min(dp[n])


def pava_sse(f: list[int], pins: dict[int, Fraction]) -> tuple[float, list[Fraction]]:
    # 测试对照需要逐点精度: 把所有内部阶跃 (0..n-2) 都作为阈值传入,
    # 使 build_segments 切出 n 个单刻度段
    thresholds = set(range(len(f) - 1))
    segments = build_segments(0, len(f) - 1, lambda x: f[x], thresholds, pins)
    assert [s.lo for s in segments] == list(range(len(f)))
    blocks = solve_isotonic(segments)
    g: list[Fraction] = []
    sse = Fraction(0)
    for b in blocks:
        for x in range(b.lo, b.hi + 1):
            g.append(b.value)
            sse += (b.value - f[x]) ** 2
    return float(sse), g


def check_pinned_and_monotone(
    g: list[Fraction], pins: dict[int, Fraction]
) -> None:
    for i, v in enumerate(g):
        if i:
            assert g[i - 1] >= v, "修正值必须单调不增"
        if i in pins:
            assert v == pins[i], "锚点处必须沿用实测值"


# ---------- 随机交叉验证 ----------


def test_random_against_bruteforce() -> None:
    rng = random.Random(20261126)
    for trial in range(300):
        n = rng.randint(1, 10)
        f = [rng.randint(0, 20) for _ in range(n)]
        pins: dict[int, Fraction] = {}
        if rng.random() < 0.8:
            for _ in range(rng.randint(1, 3)):
                pos = rng.randrange(n)
                pins[pos] = Fraction(rng.randint(0, 20), rng.choice([1, 1, 2, 4]))
        # 可行性判据以精确暴力解为准: 暴力 inf => 锚点矛盾, PAVA 必须拒绝
        sse_brute = brute_force_best(f, pins)
        if sse_brute == float("inf"):
            with pytest.raises(ContradictionError):
                pava_sse(f, pins)
            continue
        sse_pava, g = pava_sse(f, pins)
        check_pinned_and_monotone(g, pins)
        # 两者都是同一凸问题的最优值, 必须一致 (浮点容差)
        assert abs(sse_pava - sse_brute) <= 1e-8, (
            trial, f, pins, sse_pava, sse_brute
        )


def test_known_piecewise_case() -> None:
    # f: 10,10,4,4,4,12,12; 强制不增时上升被 PAVA 逐级吸收
    f = [10, 10, 4, 4, 4, 12, 12]
    sse, g = pava_sse(f, {})
    # 手算: 4,4,4 与 12,12 合并为均值 36/5=7.2 (块 [2..6]);
    # 块 [0..1]=10 >= 7.2 不违规, 保持两块, 不继续合并
    assert g[:2] == [Fraction(10), Fraction(10)]
    assert g[2:] == [Fraction(36, 5)] * 5
    expected_sse = float(sum((Fraction(36, 5) - v) ** 2 for v in f[2:]))
    assert abs(sse - expected_sse) < 1e-12
    # 与精确暴力最优解一致
    assert abs(sse - brute_force_best(f, {})) < 1e-9


def test_pinned_anchor_is_exact_and_holds_neighbors() -> None:
    f = [5, 5, 5, 5]
    pins = {1: Fraction(8), 3: Fraction(2)}  # 8 >= ... >= 2
    sse, g = pava_sse(f, pins)
    assert g[1] == 8 and g[3] == 2
    check_pinned_and_monotone(g, pins)
    # x=0 受锚点 8 牵引且需 >= 8: 最优就是 8
    assert g[0] == 8
    # x=2 在 8 与 2 之间, 取 f=5 (落在 [2,8] 区间内)
    assert g[2] == 5


def test_contradicting_anchors_rejected() -> None:
    f = [3, 3, 3]
    # 位置 0 钉 4, 位置 2 钉 5: 4 < 5 违反不增
    with pytest.raises(ContradictionError):
        pava_sse(f, {0: Fraction(4), 2: Fraction(5)})
    # 同位置冲突由存储层负责, 求解器层面重复键不可能出现


def test_single_point_interval() -> None:
    sse, g = pava_sse([7], {0: Fraction(3)})
    assert g == [Fraction(3)] and sse == 16.0
    sse2, g2 = pava_sse([7], {})
    assert g2 == [Fraction(7)] and sse2 == 0.0


# ---------- 整树 + 大区间: 验证不逐点展开 ----------


def _sample_tree() -> Node:
    # moisture <= 5 -> 100, <= 9 -> 80, else 60
    return Node(
        feature="moisture",
        threshold=5,
        left=Node(value=100),
        right=Node(
            feature="moisture",
            threshold=9,
            left=Node(value=80),
            right=Node(value=60),
        ),
    )


def test_forest_original_estimate_integer() -> None:
    tree = _sample_tree()
    validate_forest([tree])
    feats = {"gross_weight": 1000}
    assert evaluate_forest([tree], {**feats, "moisture": 3}) == 100
    assert evaluate_forest([tree], {**feats, "moisture": 5}) == 100
    assert evaluate_forest([tree], {**feats, "moisture": 7}) == 80
    assert evaluate_forest([tree], {**feats, "moisture": 9}) == 80
    assert evaluate_forest([tree], {**feats, "moisture": 10}) == 60
    assert collect_moisture_thresholds(tree, "moisture") == {5, 9}


def test_huge_interval_does_not_expand() -> None:
    lo, hi = 0, 999_999_999  # 10 亿个整数
    tree = _sample_tree()

    def f_at(x: int) -> int:
        return evaluate_forest([tree], {"moisture": x, "gross_weight": 1})

    sol = build_solution(lo, hi, f_at, {5, 9}, {})
    # 阶跃在 t+1: [0..5]=100, [6..9]=80, [10..hi]=60, 只有 3 个常数段
    assert sol.block_ends == [5, 9, hi]
    assert sol.corrected_estimate(0) == 100
    assert sol.corrected_estimate(7) == 80
    assert sol.corrected_estimate(500_000_000) == 60
    assert sol.corrected_estimate(hi) == 60
    # 查询落在正确段
    assert sol.segment_of(5) == (0, 5)
    assert sol.segment_of(6) == (6, 9)
    assert sol.segment_of(hi) == (10, hi)


def test_huge_interval_with_anchor() -> None:
    lo, hi = 0, 999_999_999
    tree = _sample_tree()

    def f_at(x: int) -> int:
        return evaluate_forest([tree], {"moisture": x})

    sol = build_solution(
        lo, hi, f_at, {5, 9}, {8: Fraction(90)}
    )
    # 锚点处严格等于实测值
    assert sol.corrected_estimate(8) == 90
    # 全程不增抽查
    vals = [sol.corrected_estimate(x) for x in (0, 5, 6, 7, 8, 9, 10, hi)]
    assert all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))


# ---------- 存储层: 补录矛盾时保留原结果 ----------


def _make_spec(anchors: list[Anchor] | None = None):
    from app.models import TaskCreate

    return TaskCreate(
        gross_weight=1000,
        paper_type="OCC",
        lo=0,
        hi=20,
        trees=[_sample_tree()],
        anchors=anchors or [],
    )


def test_store_add_anchor_and_contradiction_keeps_old() -> None:
    store = TaskStore()
    rec = store.create_task(_make_spec())
    before_anchor_add = list(rec.solution.block_values)
    rec, added = store.add_anchors(rec, [Anchor(moisture=8, measured_dry_weight=90)])
    assert len(added) == 1 and rec.anchors[8] == 90
    assert rec.solution.corrected_estimate(8) == 90
    solution_with_anchor = list(rec.solution.block_values)
    assert solution_with_anchor != before_anchor_add

    # 同刻度不同值 -> 拒绝, 旧解不变
    with pytest.raises(ContradictionError):
        store.add_anchors(rec, [Anchor(moisture=8, measured_dry_weight=91)])
    assert rec.anchors[8] == 90
    assert rec.solution.corrected_estimate(8) == 90
    assert list(rec.solution.block_values) == solution_with_anchor

    # 破坏单调性的远端锚点 (位置 10 要求 95 > 锚点 90) -> 拒绝, 旧解不变
    with pytest.raises(ContradictionError):
        store.add_anchors(rec, [Anchor(moisture=10, measured_dry_weight=95)])
    assert set(rec.anchors) == {8}
    assert list(rec.solution.block_values) == solution_with_anchor

    # 幂等重放同值锚点: 无新增、无报错
    rec2, added2 = store.add_anchors(
        rec, [Anchor(moisture=8, measured_dry_weight=90)]
    )
    assert added2 == [] and len(rec2.anchors) == 1


def test_idempotent_and_out_of_range_anchor() -> None:
    store = TaskStore()
    rec = store.create_task(_make_spec())
    with pytest.raises(ValueError):
        store.add_anchors(rec, [Anchor(moisture=21, measured_dry_weight=1)])


def test_anchor_exactness_and_monotonicity_on_full_scan() -> None:
    """全刻度扫描 (小区间): 锚点值精确、全程不增、SSE 与暴力解一致。"""
    lo, hi = 0, 12
    tree = _sample_tree()

    def f_at(x: int) -> int:
        return evaluate_forest([tree], {"moisture": x})

    pins = {2: Fraction(95), 8: Fraction(77, 2), 11: Fraction(30)}
    sol = build_solution(lo, hi, f_at, {5, 9}, pins)
    f_points = [f_at(x) for x in range(lo, hi + 1)]
    g_points = [sol.corrected_estimate(x) for x in range(lo, hi + 1)]
    # 单调不增
    assert all(g_points[i] >= g_points[i + 1] for i in range(len(g_points) - 1))
    # 锚点精确
    for pos, val in pins.items():
        assert sol.corrected_estimate(pos) == val
    # SSE 与暴力最优解一致
    sse = float(sum((g - fv) ** 2 for g, fv in zip(g_points, f_points)))
    assert abs(sse - brute_force_best(f_points, pins)) < 1e-9


def test_decimal_anchor_supported() -> None:
    tree = _sample_tree()

    def f_at(x: int) -> int:
        return evaluate_forest([tree], {"moisture": x})

    sol = build_solution(0, 20, f_at, {5, 9}, {3: Fraction("12.75")})
    assert sol.corrected_estimate(3) == Fraction("12.75")


def test_billion_tick_performance_and_no_point_expansion() -> None:
    """10 亿刻度: 求解只产生常数个块, 毫秒级完成, 内存不随刻度数增长。"""
    import time

    lo, hi = 0, 999_999_999
    tree = _sample_tree()

    def f_at(x: int) -> int:
        return evaluate_forest([tree], {"moisture": x})

    start = time.perf_counter()
    sol = build_solution(
        lo, hi, f_at, {5, 9}, {500_000_000: Fraction(70)}
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0
    # 树 3 个常数段 + 1 个锚点切分, 块数仍是个位数
    assert len(sol.block_ends) <= 8
    assert sol.corrected_estimate(500_000_000) == 70
    # 锚点两侧仍不增
    assert sol.corrected_estimate(499_999_999) >= sol.corrected_estimate(
        500_000_000
    )
    assert sol.corrected_estimate(500_000_000) >= sol.corrected_estimate(
        500_000_001
    )


def test_multi_tree_sum_is_integer_original_estimate() -> None:
    t1 = _sample_tree()
    t2 = Node(
        feature="gross_weight",
        threshold=500,
        left=Node(value=5),
        right=Node(value=9),
    )
    feats = {"gross_weight": 1000}
    vals = [
        evaluate_forest([t1, t2], {**feats, "moisture": x})
        for x in (1, 6, 10)
    ]
    assert vals == [109, 89, 69]  # 两树叶值之和, 仍为整数
