import numpy as np
import pytest
from pharmabot_sim import state
from pharmabot_sim.physics import FleetConfig, FleetSimulator, arrhenius
from pharmabot_sim.publisher import telemetry_message
from pharmabot_sim.spec import CHANNEL_KEYS, CHANNELS, COMPONENTS, FAULT_KEYS, FAULTS

QUIET = FleetConfig(fault_rate_per_h=0, sensor_fault_rate_per_h=0, missing_rate=0, gap_rate_per_h=0)


def test_same_seed_same_fleet():
    a, b = FleetSimulator(3, seed=5), FleetSimulator(3, seed=5)
    for _ in range(50):
        np.testing.assert_array_equal(a.step().channels, b.step().channels)


def test_component_life_matches_the_spec():
    """First life of every part, so that long lives are not cut off by the end of the run."""
    sim = FleetSimulator(300, seed=2)
    life = np.full((300, len(COMPONENTS)), np.nan)
    for _ in range(11_000):
        s = sim.step()
        first = s.failed & np.isnan(life)
        life[first] = s.age_h[first]
    for spec, seen in zip(COMPONENTS, life.T, strict=True):
        assert np.nanmean(seen) == pytest.approx(spec.mean_life_h, rel=0.12), spec.key


def test_damage_only_drops_when_a_part_is_replaced():
    sim, before = FleetSimulator(20, seed=3), np.zeros((20, len(COMPONENTS)))
    for _ in range(3000):
        s = sim.step()
        dropped = s.damage < before - 1e-12
        assert not (dropped & (s.age_h > 1)).any()
        before = np.where(s.failed, 0, s.damage)


@pytest.mark.parametrize(
    ("fault", "channel"),
    [
        ("motor_overload", "motor_left_current_a"),
        ("motor_misaligned", "motor_right_vib_mms"),
        ("wheel_impact", "caster_impact_g"),
        ("battery_cell", "battery_res_mohm"),
        ("lidar_heating", "lidar_temp_c"),
        ("fan_obstruction", "fan_duty_pct"),
        ("bus_errors", "ctrl_comm_err_pct"),
        ("runaway_process", "mem_used_pct"),
        ("brake_drag", "motor_right_current_a"),
    ],
)
def test_fault_shows_up_in_its_own_channel(fault, channel):
    clean, broken = FleetSimulator(1, 4, QUIET), FleetSimulator(1, 4, QUIET)
    broken.inject_fault(0, fault, hours=12)
    k = CHANNEL_KEYS.index(channel)
    a = np.mean([clean.step().channels[0, k] for _ in range(12)])
    b = np.mean([broken.step().channels[0, k] for _ in range(12)])
    assert b > a * 1.1
    assert broken.fault[0] == -1, "the fault ends by itself"
    assert set(FAULTS) == set(FAULT_KEYS)


def test_held_out_faults_only_appear_on_request():
    def seen(config):
        sim = FleetSimulator(100, 1, config)
        return {FAULT_KEYS[f] for _ in range(1500) for f in np.unique(sim.step().fault) if f >= 0}

    hidden = {k for k, f in FAULTS.items() if f.held_out}
    assert hidden
    assert not seen(FleetConfig()) & hidden
    assert seen(FleetConfig(held_out_faults=True)) >= hidden


@pytest.mark.parametrize("kind", ["stuck", "drift", "dropout", "spikes"])
def test_a_broken_sensor_lies_about_one_channel_only(kind):
    honest, lying = FleetSimulator(1, 6, QUIET), FleetSimulator(1, 6, QUIET)
    lying.break_sensor(0, "motor_left_temp_c", kind, hours=30)
    a = np.array([honest.step().channels[0] for _ in range(30)])
    b = np.array([lying.step().channels[0] for _ in range(30)])
    k = CHANNEL_KEYS.index("motor_left_temp_c")
    if kind == "dropout":
        assert np.isnan(b[:, k]).all()
    elif kind == "stuck":
        assert len(np.unique(b[:, k])) == 1
    else:
        assert np.abs(a[:, k] - b[:, k]).max() > 5
    others = np.arange(len(CHANNEL_KEYS)) != k
    np.testing.assert_allclose(b[0, others], a[0, others])


def test_readings_stay_within_their_physical_range():
    sim = FleetSimulator(100, 8, FleetConfig(sensor_fault_rate_per_h=0, held_out_faults=True))
    x = np.array([sim.step().channels for _ in range(2000)])
    for k, c in enumerate(CHANNELS):
        assert np.nanmin(x[..., k]) >= c.low, c.key
        assert np.nanmax(x[..., k]) <= c.high, c.key


def test_preventive_maintenance_replaces_parts_before_they_fail():
    plain, cared = FleetSimulator(60, 3), FleetSimulator(60, 3, FleetConfig(preventive_share=1))
    a = b = replaced = 0
    for _ in range(5000):
        a += plain.step().failed.sum()
        s = cared.step()
        b += s.failed.sum()
        replaced += s.replaced.sum()
    assert replaced > 100
    assert b < 0.6 * a


def test_a_saved_fleet_continues_identically(tmp_path):
    sim = FleetSimulator(3, 5, FleetConfig(random_start=True))
    for _ in range(40):
        sim.step()
    file = tmp_path / "fleet.npz"
    state.save(sim, file)
    again = state.load(file)
    for _ in range(60):
        np.testing.assert_array_equal(sim.step().channels, again.step().channels)
    file.write_bytes(b"not a fleet")
    assert state.load(file) is None
    assert state.load(tmp_path / "missing.npz") is None


def test_replacing_a_part_resets_it_and_stops_the_robot():
    sim = FleetSimulator(2, 1, FleetConfig(random_start=True))
    sim.replace(0, "battery")
    s = sim.step()
    assert s.age_h[0, 0] == 1
    assert not s.in_service[0]
    assert s.in_service[1]


def test_arrhenius_doubles_roughly_every_14_degrees():
    assert arrhenius(30, 30) == 1
    assert 1.8 < arrhenius(44, 30) < 2.1


def test_message_leaves_out_missing_readings():
    from datetime import UTC, datetime

    s = FleetSimulator(1, 0, QUIET).step()
    assert tuple(telemetry_message("PB-01", 0, s, datetime.now(UTC))["channels"]) == CHANNEL_KEYS
    s.channels[0, 3] = np.nan
    message = telemetry_message("PB-01", 0, s, datetime.now(UTC))
    assert set(CHANNEL_KEYS) - set(message["channels"]) == {CHANNEL_KEYS[3]}
