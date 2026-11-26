"""HTTP API 全链路测试 (FastAPI TestClient, 不依赖真实端口)。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def sample_payload(**overrides) -> dict:
    tree = {
        "feature": "moisture",
        "threshold": 5,
        "left": {"value": 100},
        "right": {
            "feature": "moisture",
            "threshold": 9,
            "left": {"value": 80},
            "right": {"value": 60},
        },
    }
    payload = {
        "gross_weight": 1000,
        "paper_type": "OCC",
        "lo": 0,
        "hi": 20,
        "trees": [tree],
        "anchors": [],
    }
    payload.update(overrides)
    return payload


@pytest.fixture(scope="module", autouse=True)
def task_id() -> str:
    resp = client.post("/tasks", json=sample_payload())
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def test_health() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_create_validation_integer_only() -> None:
    bad = sample_payload(trees=[{"value": 1.5}])  # 叶值必须整数
    r = client.post("/tasks", json=bad)
    assert r.status_code == 422

    bad2 = sample_payload(lo=0, hi=1_000_000_000)  # 10 亿零 1 个点
    r2 = client.post("/tasks", json=bad2)
    assert r2.status_code == 422

    ok = client.post("/tasks", json=sample_payload(lo=0, hi=999_999_999))
    assert ok.status_code == 201


def test_estimate_before_anchors(task_id: str) -> None:
    for x, expected in [(3, 100), (5, 100), (7, 80), (9, 80), (20, 60)]:
        r = client.get(f"/tasks/{task_id}/estimate", params={"moisture": x})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["original_estimate"] == expected
        # 无锚点且 f 本身不增 => 修正值 == 原估重
        assert body["corrected_estimate"] == float(expected)


def test_estimate_out_of_range(task_id: str) -> None:
    r = client.get(f"/tasks/{task_id}/estimate", params={"moisture": 21})
    assert r.status_code == 422


def test_anchor_lifecycle(task_id: str) -> None:
    # 补录锚点: x=8 实测 90 (高于原 80), 会把邻近段向上拉
    r = client.post(
        f"/tasks/{task_id}/anchors", json={"anchors": [{"moisture": 8, "measured_dry_weight": 90}]}
    )
    assert r.status_code == 200, r.text
    assert r.json()["anchor_count"] == 1

    r8 = client.get(f"/tasks/{task_id}/estimate", params={"moisture": 8})
    assert r8.json()["corrected_estimate"] == 90.0
    assert r8.json()["original_estimate"] == 80  # 原估重不变

    # 单调不增抽查
    vals = [
        client.get(f"/tasks/{task_id}/estimate", params={"moisture": x}).json()[
            "corrected_estimate"
        ]
        for x in range(0, 21)
    ]
    assert all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))

    # 矛盾补录 1: 同刻度换值 -> 409, 原结果保留
    conflict = client.post(
        f"/tasks/{task_id}/anchors",
        json={"anchors": [{"moisture": 8, "measured_dry_weight": 12.5}]},
    )
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["error"] == "anchor_contradiction"
    assert (
        client.get(f"/tasks/{task_id}/estimate", params={"moisture": 8}).json()[
            "corrected_estimate"
        ]
        == 90.0
    )

    # 矛盾补录 2: 远端更高值破坏不增 -> 409, 锚点集合不变
    conflict2 = client.post(
        f"/tasks/{task_id}/anchors",
        json={"anchors": [{"moisture": 10, "measured_dry_weight": 95}]},
    )
    assert conflict2.status_code == 409
    anchors = client.get(f"/tasks/{task_id}/anchors").json()
    assert anchors == [{"moisture": 8, "measured_dry_weight": 90.0}]

    # 幂等重放
    again = client.post(
        f"/tasks/{task_id}/anchors",
        json={"anchors": [{"moisture": 8, "measured_dry_weight": 90}]},
    )
    assert again.status_code == 200
    assert again.json()["anchor_count"] == 1


def test_contradicting_anchors_at_create_rejected() -> None:
    payload = sample_payload(
        anchors=[
            {"moisture": 2, "measured_dry_weight": 50},
            {"moisture": 3, "measured_dry_weight": 60},  # 50 < 60 违反不增
        ]
    )
    r = client.post("/tasks", json=payload)
    assert r.status_code == 422


def test_missing_feature_rejected() -> None:
    payload = sample_payload(
        trees=[{"feature": "temperature", "threshold": 5, "left": {"value": 1}, "right": {"value": 2}}]
    )
    r = client.post("/tasks", json=payload)
    assert r.status_code == 422


def test_task_not_found() -> None:
    assert client.get("/tasks/nope/estimate", params={"moisture": 1}).status_code == 404
    assert client.post("/tasks/nope/anchors", json={"anchors": []}).status_code in (404, 422)
