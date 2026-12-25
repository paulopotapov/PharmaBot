import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pharmabot_adapters.contract import Event
from pharmabot_api import main, security
from pharmabot_api.ingest import Row, parse
from pharmabot_api.levels import wear_level
from pharmabot_api.migrate import seed_models
from pharmabot_api.settings import settings
from pharmabot_sim.physics import FleetConfig, FleetSimulator
from pharmabot_sim.publisher import telemetry_message
from pharmabot_sim.spec import CHANNEL_KEYS

WHOLE = FleetConfig(sensor_fault_rate_per_h=0, missing_rate=0, gap_rate_per_h=0)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings(), "operator_password", "correct horse")
    monkeypatch.setattr(settings(), "session_secret", "test-secret")
    monkeypatch.setattr(main.S, "beat", SimpleNamespace(processed=0), raising=False)
    security._attempts.clear()
    return TestClient(main.app)


def message(**changes) -> bytes:
    m = telemetry_message("PB-01", 0, FleetSimulator(1, 0, WHOLE).step(), datetime.now(UTC))
    return json.dumps(m | changes).encode()


TOPIC = "pharmabot/v1/PB-01/telemetry"


def channels(item: Row) -> dict:
    return dict(zip(CHANNEL_KEYS, item.row()[6:], strict=True))


def test_valid_telemetry_is_accepted():
    item = parse(TOPIC, message())
    assert isinstance(item, Row)
    assert None not in channels(item).values()


@pytest.mark.parametrize("bad", ["NaN", "null", '"hot"', "1e99", "true"])
def test_one_broken_reading_does_not_cost_the_others(bad):
    raw = message().replace(b'"payload_kg": ', f'"payload_kg": {bad}, "x": '.encode())
    stored = channels(parse(TOPIC, raw))
    assert stored.pop("payload_kg") is None
    assert None not in stored.values()


def test_impossible_readings_are_stored_as_missing_and_named():
    m = json.loads(message())
    m["channels"]["battery_temp_c"] = 5000
    item = parse(TOPIC, json.dumps(m).encode())
    assert item.row()[5] == ["battery_temp_c"]
    assert channels(item)["battery_temp_c"] is None


@pytest.mark.parametrize(
    ("topic", "payload"),
    [
        (TOPIC, b"not json"),
        (TOPIC, b"[]"),
        (TOPIC, message(robot="PB-02")),  # pretends to be another robot
        (TOPIC, message(channels={"unknown": 1.0})),
        (TOPIC, message(age_h={"fan": 1.0})),  # the other parts are missing
        (TOPIC, message(v=1)),
        (TOPIC, message(ts=(datetime.now(UTC) + timedelta(hours=1)).isoformat())),
        (TOPIC, message(robot="x'; DROP TABLE robots; --")),
        (TOPIC, message(hour=-1)),
        (TOPIC, message(pad="x" * 9000)),
        ("pharmabot/v1/PB-01/other", message()),
    ],
)
def test_malformed_messages_are_dropped(topic, payload):
    assert parse(topic, payload) is None


def test_events_only_name_known_components():
    base = {"robot": "PB-01", "ts": datetime.now(UTC).isoformat(), "kind": "failed", "age_h": 5}
    topic = "pharmabot/v1/PB-01/event"
    assert isinstance(parse(topic, json.dumps(base | {"component": "fan"}).encode()), Event)
    assert parse(topic, json.dumps(base | {"component": "wing"}).encode()) is None


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/robots/PB-01/commands", {"type": "replace", "component": "fan"}),
        ("/api/alerts/1/ack", {}),
        ("/api/models/1/promote", {}),
        ("/api/training", {"model": "lstm"}),
        ("/api/load-test", {}),
        ("/api/models/prognosis/rollback", {}),
        ("/api/work-orders", {"robot_id": "PB-01", "component": "fan"}),
        ("/api/work-orders/1/start", {}),
    ],
)
def test_every_action_needs_a_session(client, path, body):
    assert client.post(path, json=body).status_code == 401
    forged = {"Authorization": "Bearer operator.9999999999.forged"}
    assert client.post(path, json=body, headers=forged).status_code == 401


def test_login_and_token_lifetime(client, monkeypatch):
    token = client.post("/api/session", json={"password": "correct horse"}).json()["token"]
    assert security.verify(token)
    assert not security.verify(token[:-2] + "xx")
    role, expiry, signature = token.split(".")
    assert not security.verify(f"{role}.{int(expiry) + 99999}.{signature}")
    monkeypatch.setattr(security.time, "time", lambda: int(expiry) + 1)
    assert not security.verify(token)


def test_password_guessing_is_slowed_down(client):
    codes = [client.post("/api/session", json={"password": "guess"}).status_code for _ in range(7)]
    assert codes == [401] * 5 + [429] * 2


def test_no_password_means_no_operator(client, monkeypatch):
    monkeypatch.setattr(settings(), "operator_password", "")
    assert client.post("/api/session", json={"password": ""}).status_code == 503


def test_alert_levels():
    assert wear_level(700, 0.01) is None
    assert wear_level(300, 0.01) == "warning"
    assert wear_level(700, 0.2) == "warning"
    assert wear_level(100, 0.8) == "critical"


def test_reading_the_audit_log_needs_a_session(client):
    assert client.get("/api/audit").status_code == 401
    assert client.put("/api/spare-parts/fan", json={"stock": 3}).status_code == 401


def test_guessing_clients_are_forgotten(client, monkeypatch):
    monkeypatch.setattr(security, "MAX_CLIENTS", 3)
    for k in range(5):
        security._attempts[f"old-{k}"].append(-1000.0)
    client.post("/api/session", json={"password": "guess"})
    assert len(security._attempts) == 1


class ModelTable:
    """Stands in for a database that already holds some models."""

    def __init__(self, rows=()):
        self.rows, self.added = list(rows), {}

    def execute(self, sql, values=()):
        if sql.startswith("INSERT"):
            _, name, stage, *_, serving = values
            self.added[name] = (stage, serving)
        return SimpleNamespace(fetchall=lambda: self.rows)


def test_a_new_release_never_replaces_the_serving_model(root, registry):
    folder = root / "machine-learning/artifacts"
    empty = ModelTable()
    seed_models(empty, folder)
    assert empty.added == {m["name"]: (m["stage"], m["stage"] == "champion") for m in registry}

    newest = next(m for m in registry if m["task"] == "prognosis" and m["stage"] == "champion")
    others = [(m["name"], m["task"], "archived", True) for m in registry if m is not newest]
    trained_here = (newest["name"], "prognosis", "champion", False)
    running = ModelTable([*others, trained_here])
    seed_models(running, folder)
    assert running.added == {newest["name"]: ("candidate", False)}

    again = ModelTable([*others, trained_here, (newest["name"], "prognosis", "candidate", True)])
    seed_models(again, folder)
    assert not again.added


def test_api_description_is_what_the_code_offers(root):
    """`make docs` writes it."""
    assert json.loads((root / "docs/openapi.json").read_text()) == main.app.openapi()
