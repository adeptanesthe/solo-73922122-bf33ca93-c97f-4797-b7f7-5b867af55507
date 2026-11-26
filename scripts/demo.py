#!/usr/bin/env python3
"""端到端演示: 补测锚点前后的估重查询, 以及矛盾锚点被拒绝。

仅使用标准库, 容器内/外均可运行:
    python scripts/demo.py                 # 默认 http://127.0.0.1:8000
    BASE_URL=http://host:8000 python scripts/demo.py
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


def main() -> int:
    # 两棵树: 主树按含水率分三档 (整数叶值), 辅树按固定毛重给常数偏移
    payload = {
        "gross_weight": 1000,
        "paper_type": "OCC",
        "moisture_feature": "moisture",
        "lo": 0,
        "hi": 999_999_999,  # 10 亿个整数刻度, 求解不逐点展开
        "base_features": {},
        "trees": [
            {
                "feature": "moisture",
                "threshold": 5,
                "left": {"value": 100},
                "right": {
                    "feature": "moisture",
                    "threshold": 9,
                    "left": {"value": 80},
                    "right": {"value": 60},
                },
            },
            {
                "feature": "gross_weight",
                "threshold": 500,
                "left": {"value": 5},
                "right": {"value": 9},
            },
        ],
        "anchors": [],
    }

    status, body = call("POST", "/tasks", payload)
    show("创建任务 (10 亿刻度区间)", status, body)
    if status != 201:
        return 1
    task_id = body["id"]

    print("\n--- 补测前: 抽查若干含水率刻度 ---")
    for x in (0, 5, 6, 9, 10, 123456789):
        st, b = call("GET", f"/tasks/{task_id}/estimate?moisture={x}")
        print(
            f"moisture={x:>9}  原估重={b['original_estimate']:>4}  "
            f"修正值={b['corrected_estimate']:>6}  段=[{b['segment_lo']},{b['segment_hi']}]"
        )

    # 补录两个不增的实测干重锚点
    anchors = [
        {"moisture": 8, "measured_dry_weight": 92.5},
        {"moisture": 12, "measured_dry_weight": 70},
    ]
    status, body = call("POST", f"/tasks/{task_id}/anchors", {"anchors": anchors})
    show("补录锚点 (8 -> 92.5, 12 -> 70)", status, body)

    print("\n--- 补测后: 同样刻度再查 ---")
    for x in (0, 5, 6, 8, 9, 10, 12, 13, 123456789):
        st, b = call("GET", f"/tasks/{task_id}/estimate?moisture={x}")
        print(
            f"moisture={x:>9}  原估重={b['original_estimate']:>4}  "
            f"修正值={b['corrected_estimate']:>6}  段=[{b['segment_lo']},{b['segment_hi']}]"
        )

    # 矛盾补录 1: 同刻度换值
    status, body = call(
        "POST",
        f"/tasks/{task_id}/anchors",
        {"anchors": [{"moisture": 8, "measured_dry_weight": 10}]},
    )
    show("矛盾补录 A: 同刻度 8 换成 10 (应 409 拒绝)", status, body)

    # 矛盾补录 2: 远端高值破坏不增 (锚点 12=70, 新锚点 15=80 > 70)
    status, body = call(
        "POST",
        f"/tasks/{task_id}/anchors",
        {"anchors": [{"moisture": 15, "measured_dry_weight": 80}]},
    )
    show("矛盾补录 B: 刻度 15 给 80 破坏不增 (应 409 拒绝)", status, body)

    # 证明原结果保留
    st, b = call("GET", f"/tasks/{task_id}/estimate?moisture=8")
    print("\n拒绝后再次查询刻度 8 (修正值应仍为 92.5):")
    print(json.dumps(b, ensure_ascii=False, indent=2))

    st, b = call("GET", f"/tasks/{task_id}/anchors")
    show("当前锚点集合 (应仍是 8 与 12 两个)", st, b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
