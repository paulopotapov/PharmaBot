"""Adapters must produce exactly what the platform accepts, and must never command a robot."""

import json
import re
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as Obj

import pytest
from pharmabot_adapters import mapping, ros2, vda5050
from pharmabot_adapters.base import HourlyAggregator, PartLog, payload, topic
from pharmabot_adapters.contract import schemas
from pharmabot_api.ingest import parse
from pharmabot_sim.spec import CHANNEL_KEYS

START = datetime.now(UTC) - timedelta(hours=2)


@pytest.fixture
def out(tmp_path):
    aggregator = HourlyAggregator("PB-21", PartLog.open(tmp_path / "parts.json"))
    aggregator.flush(START)
    return aggregator


def finish(out) -> dict:
    """One hour later: through JSON and the platform's own validation."""
    message = out.flush(START + timedelta(hours=1))
    item = parse(topic("PB-21"), payload(message).encode())
    assert item is not None
    return {k: v for k, v in item.channels.items() if v is not None}


def vda_state(version: str, seconds: int, **changes) -> dict:
    battery = {"batteryHealth": 91, "charging": False, "batteryVoltage": 25.1}
    power = (
        {"batteryState": battery | {"batteryCharge": 64.0}}
        if version.startswith("2")
        else {"powerSupply": battery | {"stateOfCharge": 64.0, "batteryCurrent": -6.5}}
    )
    return {
        "timestamp": (START + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z"),
        "version": version,
        "driving": True,
        "operatingMode": "AUTOMATIC",
        "velocity": {"vx": 0.8, "vy": 0.0, "omega": 0.1},
        "loads": [{"weight": 9.0}, {"weight": 3.0}],
        "errors": [],
        **power,
        **changes,
    }


@pytest.mark.parametrize("version", ["2.1.0", "3.0.0"])
def test_vda5050_state_becomes_telemetry(out, version):
    t = vda5050.Translator(out)
    error = [{"errorType": "motorTimeout", "errorLevel": "WARNING"}]
    for s in range(0, 100, 10):
        t.state(vda_state(version, s, errors=error if 30 <= s < 60 else []))
    got = finish(out)
    assert got["battery_soc"] == 64
    assert got["battery_soh_pct"] == 91
    assert got["payload_kg"] == 12
    assert got["speed_mps"] == pytest.approx(0.8)
    assert got["distance_km"] == pytest.approx(0.8 * 90 / 1000, abs=1e-3)
    assert got["ctrl_faults_ph"] == 1, "one error that lasts is one fault"
    assert ("battery_current_a" in got) == (version == "3.0.0")
    assert "motor_left_vib_mms" not in got


def test_ros2_messages_become_telemetry(out):
    nan = float("nan")
    t = ros2.Translator(out)
    t.battery(Obj(percentage=0.5, current=-4.0, temperature=nan, capacity=18.0, design_capacity=20))
    t.battery(
        Obj(percentage=0.5, current=-6.0, temperature=31.0, capacity=nan, design_capacity=nan)
    )
    for k in range(11):
        twist = Obj(twist=Obj(linear=Obj(x=1.0, y=0.0)))
        t.odometry(Obj(twist=twist, header=Obj(stamp=Obj(sec=100 + k, nanosec=0))))
    t.temperature("motor_left_temp_c", Obj(temperature=41.5))
    got = finish(out)
    assert got["battery_soc"] == 50
    assert got["battery_soh_pct"] == 90
    assert got["battery_current_a"] == 5
    assert got["battery_temp_c"] == 31
    assert got["distance_km"] == pytest.approx(0.01)
    assert got["motor_left_temp_c"] == 41.5


def test_mapping_file_translates_vendor_fields(out, tmp_path, root):
    file = tmp_path / "map.json"
    file.write_text(json.dumps({"battery_soc": {"field": "power.level", "scale": 100}}))
    m = mapping.load(file)
    mapping.translate({"power": {"level": 0.42}}, m, out)
    mapping.translate({"power": {}}, m, out)
    assert finish(out) == {"battery_soc": 42.0}
    example = json.loads((root / "robot-adapters/contract/mapping.example.json").read_text())
    assert tuple(example) == CHANNEL_KEYS
    file.write_text(json.dumps({"warp": {"field": "x"}}))
    with pytest.raises(ValueError, match="warp"):
        mapping.load(file)


def test_part_ages_survive_a_restart(out, tmp_path):
    out.reading("battery_soc", 50)
    finish(out)
    out.parts.hour = 300
    assert out.parts.replaced("fan") == 300
    again = PartLog.open(tmp_path / "parts.json")
    assert (again.hour, again.installed["fan"], again.installed["battery"]) == (300, 300, 0)


def test_schema_files_match_the_code(root):
    for name, schema in schemas().items():
        file = root / f"robot-adapters/contract/{name}.schema.json"
        assert json.loads(file.read_text()) == schema


def test_adapters_cannot_command_a_robot(root):
    for file in (root / "robot-adapters/pharmabot_adapters").glob("*.py"):
        code = file.read_text()
        assert not re.search(r"create_publisher|cmd_vel|instantActions|create_client", code), file
        assert "source.publish" not in code
