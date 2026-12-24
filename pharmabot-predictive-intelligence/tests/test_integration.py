"""End to end against a running stack: `make up`, then `make test-integration`."""

import os
import sys
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from load_test import sign_in

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def api():
    with httpx.Client(
        base_url=os.environ.get("PHARMABOT_URL", "http://localhost:8080"), timeout=20
    ) as client:
        yield client


def wait_for(check, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        if value := check():
            return value
        time.sleep(1)
    pytest.fail(f"nothing after {seconds} s")


def test_every_component_gets_a_prediction(api):
    def complete():
        robots = api.get("/api/fleet").json()["robots"]
        return len(robots) == 8 and all(len(r["components"]) == 8 for r in robots) and robots

    robots = wait_for(complete)
    for c in (c for r in robots for c in r["components"].values()):
        assert 0 <= c["rul_low_h"] <= c["rul_h"] <= c["rul_high_h"] <= 720
        assert 0 <= c["risk"] <= 1


def test_live_stream_delivers_updates(api):
    with api.stream("GET", "/api/stream") as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        frames = 0
        for line in r.iter_lines():
            frames += line.startswith("data: ")
            if frames == 2:
                return


def test_replacement_travels_to_the_robot_and_back(api):
    headers = sign_in(api)
    robot = "PB-05"
    sent = api.post(
        f"/api/robots/{robot}/commands",
        headers=headers,
        json={"type": "replace", "component": "fan"},
    )
    assert sent.status_code == 202
    wait_for(
        lambda: any(
            e["robot_id"] == robot and e["component"] == "fan" and e["kind"] == "replaced"
            for e in api.get("/api/events").json()
        ),
        20,
    )

    def renewed():
        r = next(r for r in api.get("/api/fleet").json()["robots"] if r["id"] == robot)
        return r["in_service"] and r["components"]["fan"]["age_h"] < 100

    wait_for(renewed, 40)


def test_work_order_closes_only_when_the_robot_reports_the_new_part(api):
    headers = sign_in(api)
    api.put("/api/spare-parts/lidar", headers=headers, json={"stock": 2}).raise_for_status()
    body = {"robot_id": "PB-06", "component": "lidar"}
    order = api.post("/api/work-orders", headers=headers, json=body)
    assert order.status_code == 201
    assert api.post("/api/work-orders", headers=headers, json=body).status_code == 409
    path = f"/api/work-orders/{order.json()['id']}"
    assert api.post(f"{path}/start").status_code == 401
    assert api.post(f"{path}/start", headers=headers).status_code == 200

    def closed():
        row = next(o for o in api.get("/api/work-orders").json() if o["id"] == order.json()["id"])
        return row["status"] == "done" and row

    assert wait_for(closed, 30)["outcome"] == "in time"
    stock = {p["component"]: p["stock"] for p in api.get("/api/spare-parts").json()}
    assert stock["lidar"] == 1
    log = api.get("/api/audit", headers=headers).json()
    assert any(a["action"] == "start work order" and a["target"] == "PB-06" for a in log)


def test_only_judged_models_go_into_production(api):
    """Models that are shipped for comparison never passed the acceptance checks."""
    models = api.get("/api/models").json()
    unjudged = next(m for m in models if m["stage"] == "archived" and not m["promoted_at"])
    path = f"/api/models/{unjudged['id']}/promote"
    assert api.post(path, headers=sign_in(api)).status_code == 409
    champions = {m["id"] for m in models if m["stage"] == "champion"}
    after = api.get("/api/models").json()
    assert {m["id"] for m in after if m["stage"] == "champion"} == champions


def test_planning_history_and_quality_answer(api):
    plan = api.get("/api/maintenance/plan?technicians=2").json()
    assert all(v["shift"] is None or 0 <= v["shift"] < plan["shifts"] for v in plan["visits"])
    t = api.get("/api/robots/PB-01/timeline?minutes=10").json()
    assert t["moments"] and t["moments"][-1]["components"]
    quality = api.get("/api/quality?minutes=5").json()
    assert len(quality) == 8
    assert all(0 <= q["missing_share"] < 0.5 for q in quality)
    assert api.get("/api/evaluation").status_code == 200


def test_telemetry_and_csv_agree(api):
    j = api.get("/api/robots/PB-01/telemetry?minutes=2").json()
    text = api.get("/api/robots/PB-01/telemetry?minutes=2&format=csv").text
    assert len(j["time"]) > 30
    assert len(text.splitlines()) >= len(j["time"])


def test_bad_input_is_refused(api):
    assert api.get("/api/robots/PB-01'--/telemetry").status_code == 422
    assert api.get("/api/robots/PB-01/predictions/wing").status_code == 422
    assert api.get("/api/robots/PB-01/telemetry?minutes=99999").status_code == 422
    assert api.get("/").headers["x-frame-options"] == "DENY"
