import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pharmabot_api import main, security
from pharmabot_api.ingest import Event, Telemetry, parse
from pharmabot_api.levels import wear_level
from pharmabot_api.settings import settings
from pharmabot_mlops.gate import passes
from pharmabot_sim.physics import FleetSimulator
from pharmabot_sim.publisher import telemetry_message


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings(), "operator_password", "correct horse")
    monkeypatch.setattr(settings(), "session_secret", "test-secret")
    monkeypatch.setattr(main.S, "beat", SimpleNamespace(processed=0), raising=False)
    security._attempts.clear()
    return TestClient(main.app)


def message(**changes) -> bytes:
    m = telemetry_message("PB-01", 0, FleetSimulator(1).step(), datetime.now(UTC))
    return json.dumps(m | changes).encode()


TOPIC = "pharmabot/v1/PB-01/telemetry"


def test_valid_telemetry_is_accepted():
    item = parse(TOPIC, message())
    assert isinstance(item, Telemetry)
    assert len(item.row()) == 24


@pytest.mark.parametrize(
    ("topic", "payload"),
    [
        (TOPIC, b"not json"),
        (TOPIC, b"[]"),
        (TOPIC, message(robot="PB-02")),  # pretends to be another robot
        (TOPIC, message(channels={"payload_kg": 1.0})),  # incomplete
        (TOPIC, message(robot="x'; DROP TABLE robots; --")),
        (TOPIC, message(hour=-1)),
        (TOPIC, message().replace(b'"payload_kg": ', b'"payload_kg": NaN, "x": ')),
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


def test_gate_blocks_worse_models():
    champion = {"mae_last30d_h": 70, "risk_pr_auc": 0.94}
    assert passes("prognosis", {"mae_last30d_h": 70.5, "risk_pr_auc": 0.94}, champion)[0]
    assert not passes("prognosis", {"mae_last30d_h": 80, "risk_pr_auc": 0.95}, champion)[0]
    assert not passes("prognosis", {"mae_last30d_h": 60, "risk_pr_auc": 0.80}, champion)[0]
    assert passes("prognosis", champion, None)[0]
