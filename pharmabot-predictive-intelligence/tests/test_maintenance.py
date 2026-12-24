import numpy as np
from pharmabot_api.explain import players, shapley
from pharmabot_api.maintenance import Candidate, Rules, failure_chance, plan
from pharmabot_features.pipeline import N_FEATURES
from pharmabot_sim.spec import COMPONENT_KEYS, N_COMPONENTS, RUL_CAP_H, WINDOW

STOCK = dict.fromkeys(COMPONENT_KEYS, 5)


def test_parts_go_before_they_fail_and_one_technician_does_one_part():
    parts = [
        Candidate(f"PB-{i:02d}", "fan", 60 + 10 * i, 30 + 10 * i, 90 + 10 * i) for i in range(5)
    ]
    visits = plan(parts, Rules(stock=STOCK))
    shifts = [v.shift for v in visits]
    assert None not in shifts
    assert len(set(shifts)) == 5
    assert all(v.failure_chance < 0.2 for v in visits)


def test_parts_of_one_robot_share_the_stop():
    parts = [Candidate("PB-01", c, 100, 60, 140) for c in ("fan", "casters")]
    visits = plan(parts, Rules(technicians=2, stock=STOCK))
    assert visits[0].shift == visits[1].shift


def test_enough_robots_stay_on_duty():
    parts = [Candidate(f"PB-{i:02d}", "fan", 30, 10, 50) for i in range(6)]
    visits = plan(parts, Rules(technicians=6, robots=8, min_on_duty=6, stock=STOCK))
    used = [v.shift for v in visits if v.shift is not None]
    assert max(used.count(t) for t in used) <= 2


def test_without_spares_the_visit_waits_for_the_delivery():
    parts = [Candidate("PB-01", "fan", 200, 150, 250)]
    assert plan(parts, Rules(stock={"fan": 0}, lead_time_h=80))[0].shift >= 10


def test_nothing_at_risk_means_no_plan():
    assert plan([], Rules()) == []


def test_failure_chance_is_half_at_the_predicted_life():
    c = Candidate("PB-01", "fan", 100, 60, 140)
    np.testing.assert_allclose(
        failure_chance(c, np.array([60, 100, 140])), [0.1, 0.5, 0.9], atol=0.01
    )


def test_players_cover_every_input_once():
    for c in COMPONENT_KEYS:
        columns = [i for cols in players(c).values() for i in cols]
        assert sorted(columns) == list(range(N_FEATURES))


def test_contributions_add_up_and_find_the_cause():
    column = players("fan")["fan_rpm"][0]
    age = players("fan")["age"][0]

    def model(x):
        share = 0.9 - 0.3 * x[:, -1, column] - 0.1 * x[:, -1, column] * x[:, -1, age]
        return np.repeat(share[:, None], N_COMPONENTS, 1) * RUL_CAP_H  # hours, as shown

    e = shapley(model, np.ones((WINDOW, N_FEATURES)), np.zeros(N_FEATURES), "fan")
    assert np.isclose(e.rul_h, 0.5 * RUL_CAP_H) and np.isclose(e.healthy_h, 0.9 * RUL_CAP_H)
    assert np.isclose(sum(e.hours.values()), e.rul_h - e.healthy_h)
    assert np.isclose(e.hours["fan_rpm"], -0.35 * RUL_CAP_H)  # its own part plus half the shared
    assert np.isclose(e.hours["age"], -0.05 * RUL_CAP_H)
    assert e.hours["other"] == 0
