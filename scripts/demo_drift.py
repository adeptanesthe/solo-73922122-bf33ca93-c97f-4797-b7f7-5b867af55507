#!/usr/bin/env python3
"""零点偏移排查端到端演示: 重点演示“迟到回单”。

场景 (树: 含水率 <=10 -> 100, <=20 -> 80, 否则 60; 任务区间 [0,99]):
  1. 开单: 候选偏移 [0,9], 误差上限 5, 候选读数 [15,16,17]
     -> 可行 10 个, 建议 #1 = 读数 16 (最坏情况剩余 5)
  2. 按建议 #1 复测, 回单 (读数 16, 实测 78)
     -> 可行缩到 [0,4], 新建议 #2 = 读数 17
  3. **迟到回单**: 化验室才报回建议 #1 的另一份结果 (实测 79),
     填旧建议号 1 -> 按建议 #1 的原读数 16 入单 (而不是当前建议的 17),
     与现有回单一起重算
  4. 按建议 #2 复测, 回单 (读数 17, 实测 63) -> 唯一解 δ=4, 建议撤下
  5. 合法回单 (读数 15, 实测 100) 排除全部偏移 -> 照收, 建议保持撤下

仅使用标准库, 容器内/外均可运行:
    python scripts/demo_drift.py                 # 默认 http://127.0.0.1:8000
    BASE_URL=http://host:8000 python scripts/demo_drift.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def call(method: str, path: str, payload: dict | None = None) -> tuple[int, object]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        BASE_URL + path, data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def show(title: str, status: int, body: object) -> None:
    print(f"\n=== {title} -> HTTP {status} ===")
    print(json.dumps(body, ensure_ascii=False, indent=2))


def brief(order: dict) -> str:
    sugg = order["current_suggestion"]
    sugg_txt = (
        f"建议 #{sugg['id']} 读数 {sugg['reading']} "
        f"(最坏剩余 {sugg['worst_case_remaining']})" if sugg else "无建议"
    )
    receipts = ", ".join(
        f"#{r['seq']}(读数{r['reading']}, 实测{r['measured_dry_weight']}"
        + (f", 建议号{r['suggestion_id']}" if r["suggestion_id"] is not None else "")
        + ")"
        for r in order["receipts"]
    ) or "无"
    return (
        f"可行偏移={order['feasible_intervals']} 共 {order['feasible_count']} 个 | "
        f"{sugg_txt} | 回单: {receipts}"
    )


def main() -> int:
    # 0. 准备估重任务 (排查单挂在已有任务上)
    task_payload = {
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
    status, body = call("POST", "/tasks", task_payload)
    if status != 201:
        show("创建任务失败", status, body)
        return 1
    task_id = body["id"]
    print(f"任务已创建: {task_id} (区间 [0,99], 叶值 100/80/60)")

    # 1. 开排查单
    status, order = call(
        "POST",
        f"/tasks/{task_id}/drift-orders",
        {
            "offset_lo": 0,
            "offset_hi": 9,
            "tolerance": 5,
            "candidate_readings": [15, 16, 17],
        },
    )
    show("1. 开单: 偏移 [0,9], 误差上限 5, 候选读数 [15,16,17]", status, order)
    if status != 201:
        return 1
    oid = order["id"]
    print("->", brief(order))

    # 2. 按建议 #1 复测并回单
    status, order = call(
        "POST",
        f"/drift-orders/{oid}/receipts",
        {"suggestion_id": 1, "measured_dry_weight": 78},
    )
    show("2. 按建议 #1 复测: 回单 {suggestion_id: 1, 实测 78}", status, order)
    print("->", brief(order))

    # 3. 迟到回单: 引用旧建议号 1, 按其原读数 16 入单
    status, order = call(
        "POST",
        f"/drift-orders/{oid}/receipts",
        {"suggestion_id": 1, "measured_dry_weight": 79},
    )
    show("3. 迟到回单: 仍填旧建议号 1 (当前建议已是 #2 读数 17)", status, order)
    print("->", brief(order))
    last = order["receipts"][-1]
    assert last["reading"] == 16 and last["suggestion_id"] == 1, last
    print("   入单读数 = 16 (建议 #1 的原读数), 不是当前建议 #2 的 17 ✓")

    # 4. 按建议 #2 复测, 定解
    status, order = call(
        "POST",
        f"/drift-orders/{oid}/receipts",
        {"suggestion_id": 2, "measured_dry_weight": 63},
    )
    show("4. 按建议 #2 复测: 回单 {suggestion_id: 2, 实测 63}", status, order)
    print("->", brief(order))

    # 5. 合法回单排除全部偏移: 照收
    status, order = call(
        "POST",
        f"/drift-orders/{oid}/receipts",
        {"reading": 15, "measured_dry_weight": 100},
    )
    show("5. 直接填读数的回单 {reading: 15, 实测 100} (排除全部偏移)", status, order)
    print("->", brief(order))

    # 6. 终态查询: 回单/偏移/建议相符
    status, detail = call("GET", f"/drift-orders/{oid}")
    show("6. 终态查询 GET /drift-orders/{id}", status, detail)
    assert detail["feasible_count"] == 0
    assert detail["current_suggestion"] is None
    assert [s["active"] for s in detail["suggestions"]] == [False, False]
    print("\n演示完成: 迟到回单按旧建议号原读数入单, 回单/偏移/建议三者相符。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
