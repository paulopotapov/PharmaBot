import numpy as np
import pytest
from pharmabot_sim.physics import FleetSimulator, arrhenius
from pharmabot_sim.publisher import telemetry_message
from pharmabot_sim.spec import CHANNEL_KEYS, COMPONENTS, FAULT_KEYS


def test_same_seed_same_fleet():
    a, b = FleetSimulator(3, seed=5), FleetSimulator(3, seed=5)
    for _ in range(50):
        np.testing.assert_array_equal(a.step().channels, b.step().channels)


def test_component_life_matches_the_spec():
    sim, lives = FleetSimulator(150, seed=2), [[] for _ in COMPONENTS]
    for _ in range(9000):
        s = sim.step()
        for robot, c in np.argwhere(s.failed):
            lives[c].append(s.age_h[robot, c])
    for spec, seen in zip(COMPONENTS, lives, strict=True):
        assert np.mean(seen) == pytest.approx(spec.mean_life_h, rel=0.12), spec.key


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
        ("wheel_impact", "caster_vib_mms"),
        ("battery_cell", "battery_sag_v"),
        ("lidar_heating", "lidar_temp_c"),
        ("fan_obstruction", "cpu_temp_c"),
    ],
)
def test_fault_shows_up_in_its_own_channel(fault, channel):
    clean = FleetSimulator(1, seed=4, fault_rate_per_h=0)
    broken = FleetSimulator(1, seed=4, fault_rate_per_h=0)
    broken.inject_fault(0, fault, hours=12)
    k = CHANNEL_KEYS.index(channel)
    a = np.mean([clean.step().channels[0, k] for _ in range(12)])
    b = np.mean([broken.step().channels[0, k] for _ in range(12)])
    assert b > a * 1.1
    assert broken.fault[0] == -1, "the fault ends by itself"
    assert fault in FAULT_KEYS


def test_replacing_a_part_resets_it_and_stops_the_robot():
    sim = FleetSimulator(2, seed=1, random_start=True)
    sim.replace(0, "battery")
    s = sim.step()
    assert s.age_h[0, 0] == 1
    assert not s.in_service[0]
    assert s.in_service[1]


def test_arrhenius_doubles_roughly_every_14_degrees():
    assert arrhenius(30, 30) == 1
    assert 1.8 < arrhenius(44, 30) < 2.1


def test_message_has_every_channel():
    from datetime import UTC, datetime

    s = FleetSimulator(1).step()
    message = telemetry_message("PB-01", 0, s, datetime.now(UTC))
    assert tuple(message["channels"]) == CHANNEL_KEYS
