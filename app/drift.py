"""含水率探头零点偏移排查: 可行偏移的区间化计算与复测读数建议。

模型
----
读数 r 加偏移 δ 得真实刻度: x = r + δ。偏移 δ 可行, 当且仅当对每张回单
(reading=r, measured=m):

1. x = r + δ 落在任务含水率区间 [task_lo, task_hi] 内;
2. 原估重 f(x) (各树命中叶值之和) 与实测干重 m 满足 |f(x) − m| ≤ E
   (E = 开单时的整数干重误差上限)。

原估重 f 关于含水率是分段常数 (O(T) 段, T = 全部树的含水率阈值去重数),
因此一张回单对应的可行偏移集合是 O(T) 个整数闭区间的并; 多张回单取交,
仍是区间并。全部计算只在区间/段上进行, 从不逐个展开偏移
(候选偏移区间最多 10 亿个整数)。

建议 (多解时)
-------------
在开单声明的候选复测读数中, 只考虑“在每个可行偏移下都能换算进任务区间”
的读数 r (即 r + s_min ≥ task_lo 且 r + s_max ≤ task_hi, s_min/s_max 为当前
可行偏移的最小/最大值)。对每个这样的 r, 按同一误差限 E 考虑化验可能报出
的实测干重 m, 计算最坏情况下剩余的可行偏移数 (对 m 取最大); 取该值最小的
读数, 同分取较小读数。若最优读数的最坏剩余仍等于当前可行偏移总数
(无法保证排除任何偏移), 或没有合规读数, 不给建议。
"""

from __future__ import annotations

from typing import Optional

Interval = tuple[int, int]  # 整数闭区间 [lo, hi]
Segment = tuple[int, int, int]  # (lo, hi, f 值), 任务区间上的常数段, 有序且无缝拼接


def interval_count(intervals: list[Interval]) -> int:
    """区间并包含的整数个数。"""
    return sum(hi - lo + 1 for lo, hi in intervals)


def intersect_intervals(a: list[Interval], b: list[Interval]) -> list[Interval]:
    """两个有序不交区间列表的交集, 结果仍有序不交 (双指针, O(len(a)+len(b)))。"""
    out: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def receipt_intervals(
    segments: list[Segment], reading: int, measured: int, tolerance: int
) -> list[Interval]:
    """单张回单允许的偏移区间并 (尚未与候选偏移区间求交)。

    x = reading + δ 必须落在某个满足 |f − measured| ≤ E 的常数段上;
    段本身都在任务区间内, 因此“换算后落在任务区间”的约束自动满足。
    段有序不交, 平移后仍有序不交。
    """
    return [
        (seg_lo - reading, seg_hi - reading)
        for seg_lo, seg_hi, value in segments
        if abs(value - measured) <= tolerance
    ]


def feasible_offsets(
    segments: list[Segment],
    receipts: list[tuple[int, int]],
    offset_lo: int,
    offset_hi: int,
    tolerance: int,
) -> list[Interval]:
    """全部回单约束取交后的可行偏移区间并 (有序不交, 可能为空)。"""
    feasible: list[Interval] = [(offset_lo, offset_hi)]
    for reading, measured in receipts:
        feasible = intersect_intervals(
            feasible, receipt_intervals(segments, reading, measured, tolerance)
        )
        if not feasible:
            break
    return feasible


def _value_counts(
    segments: list[Segment], feasible: list[Interval], reading: int
) -> list[tuple[int, int]]:
    """对给定读数, 统计 {f(reading+δ) : δ ∈ 可行集} 的 (值, 个数) 列表。

    段与可行区间都有序, 双指针合并, O(段数 + 区间数)。
    """
    out: list[tuple[int, int]] = []
    j = 0
    n = len(feasible)
    for seg_lo, seg_hi, value in segments:
        a, b = seg_lo - reading, seg_hi - reading
        while j < n and feasible[j][1] < a:
            j += 1
        k = j
        while k < n and feasible[k][0] <= b:
            lo = max(a, feasible[k][0])
            hi = min(b, feasible[k][1])
            if lo <= hi:
                out.append((value, hi - lo + 1))
            k += 1
    return out


def worst_case_remaining(pieces: list[tuple[int, int]], tolerance: int) -> int:
    """最坏情况下剩余的可行偏移数。

    化验报出实测 m 时, 偏移 δ 存活当且仅当 |f(r+δ) − m| ≤ E。每个
    (值 v, 个数 c) 段在 m ∈ [v−E, v+E] 时贡献 c 个存活偏移; 用扫描线求
    任意整数 m 下的最大同时存活数, 即最坏情况剩余。扫描线只经过
    O(段数) 个事件点, 不逐个展开偏移。
    """
    events: list[tuple[int, int]] = []
    for value, count in pieces:
        events.append((value - tolerance, count))
        events.append((value + tolerance + 1, -count))
    events.sort()
    best = cur = 0
    i = 0
    while i < len(events):
        pos = events[i][0]
        delta = 0
        while i < len(events) and events[i][0] == pos:
            delta += events[i][1]
            i += 1
        cur += delta
        if cur > best:
            best = cur
    return best


def suggest_reading(
    segments: list[Segment],
    feasible: list[Interval],
    candidate_readings: list[int],
    task_lo: int,
    task_hi: int,
    tolerance: int,
) -> Optional[tuple[int, int]]:
    """选复测读数, 返回 (读数, 最坏情况剩余偏移数); 无法给出有效建议时返回 None。

    规则 (见模块 docstring): 单解/无解不建议; 读数须在每个可行偏移下都能
    换算进任务区间; 最坏情况剩余最少, 同分取较小读数; 最优读数也无法保证
    排除任何偏移时不建议。
    """
    total = interval_count(feasible)
    if total <= 1:
        return None
    s_min = feasible[0][0]
    s_max = feasible[-1][1]
    r_min = task_lo - s_min  # r + s_min >= task_lo
    r_max = task_hi - s_max  # r + s_max <= task_hi
    best_reading: Optional[int] = None
    best_worst: Optional[int] = None
    for r in sorted(set(candidate_readings)):  # 升序: 同分时先到的较小读数胜出
        if r < r_min or r > r_max:
            continue  # 该读数在某些可行偏移下会换算到任务区间外, 不合规
        worst = worst_case_remaining(
            _value_counts(segments, feasible, r), tolerance
        )
        if best_worst is None or worst < best_worst:
            best_worst = worst
            best_reading = r
    if best_reading is None or best_worst is None or best_worst >= total:
        return None  # 没有合规读数, 或最优读数也无法保证排除任何偏移
    return best_reading, best_worst
