"""The pipeline must give serving exactly the features that training saw."""

import numpy as np
import pytest
from pharmabot_api.inference import history_windows
from pharmabot_features.drift import psi
from pharmabot_features.pipeline import (
    FILL_LIMIT,
    N_FEATURES,
    STUCK_AFTER,
    WARMUP,
    Normaliser,
    clean,
    fill_forward,
    fill_window,
    to_grid,
)
from pharmabot_ml import dataset as ds
from pharmabot_sim.physics import FleetConfig
from pharmabot_sim.spec import CHANNEL_KEYS, N_CHANNELS, WINDOW

MESSY = FleetConfig(sensor_fault_rate_per_h=1 / 200, missing_rate=0.03, gap_rate_per_h=1 / 100)


@pytest.fixture(scope="module")
def messy():
    return ds.simulate(ds.DatasetSpec("messy", 6, 1200, 31, config=MESSY))


def test_filling_stops_at_its_limit():
    x = np.full((30, 1), np.nan)
    x[2] = 7.0
    filled = fill_forward(x, 0)
    assert np.isnan(filled[:2]).all()
    assert (filled[2 : 3 + FILL_LIMIT] == 7).all()
    assert np.isnan(filled[3 + FILL_LIMIT :]).all()


def test_impossible_and_stuck_readings_count_as_missing():
    rng = np.random.default_rng(0)
    x = rng.uniform(20, 30, (40, N_CHANNELS))
    temp = CHANNEL_KEYS.index("motor_left_temp_c")
    x[10, temp] = 900
    x[20:30, temp] = 25.0
    c = clean(x, axis=0)
    expected = np.zeros(40)
    expected[10] = 1
    expected[20 + STUCK_AFTER - 1 : 30] = 1
    # other channels may leave their own range, so only compare the two situations
    assert (c.missing[expected == 1] >= 1 / N_CHANNELS).all()
    assert c.channels[10, temp] == x[9, temp]
    assert (x[10, temp], len(np.unique(x[20:30, temp]))) == (900, 1), "the input is not changed"


def test_a_robot_at_rest_is_not_a_stuck_sensor():
    x = np.zeros((20, N_CHANNELS))
    x[:, CHANNEL_KEYS.index("battery_soc")] = 100
    x[:, CHANNEL_KEYS.index("battery_soh_pct")] = 100
    x[:, CHANNEL_KEYS.index("battery_res_mohm")] = np.arange(20) + 50
    assert (clean(x, axis=0).missing == 0).all()


def test_missing_hours_become_empty_rows():
    hours = np.array([5, 6, 6, 9])
    ch = np.arange(4)[:, None] * np.ones((1, N_CHANNELS))
    age = np.array([[1.0], [2.0], [2.0], [5.0]])
    grid, x, a, _ = to_grid(hours, ch, age, np.ones(4, bool))
    assert grid.tolist() == [5, 6, 7, 8, 9]
    assert np.isnan(x[2:4]).all() and not np.isnan(x[[0, 1, 4]]).any()
    assert a[:, 0].tolist() == [1, 2, 3, 4, 5]


def test_serving_and_training_build_identical_features(messy):
    cleaned = ds.cleaned(messy)
    norm = Normaliser.fit(cleaned.channels)
    features = norm.features(cleaned, messy.age_h)
    signals = norm.signals(cleaned)
    assert features.shape[-1] == N_FEATURES
    checked = 0
    for robot in range(6):
        for end in range(150, 1200, 7):
            if not messy.online[robot, end]:
                continue
            # what the database returns: only received rows, as many as serving asks for
            got = np.nonzero(messy.online[robot, : end + 1])[0][-(WINDOW + WARMUP) :]
            w, used = history_windows(
                got,
                messy.channels[robot, got],
                messy.age_h[robot, got],
                messy.in_service[robot, got],
                np.array([len(got) - 1]),
                norm,
                norm,
            )
            assert len(used) == 1
            at = slice(end - WINDOW + 1, end + 1)
            np.testing.assert_array_equal(w.signals[0], signals[robot, at])
            if not messy.replaced_near(robot, at):
                np.testing.assert_allclose(w.prognosis[0], features[robot, at], atol=1e-6)
                checked += 1
    assert checked > 300


def test_a_restarted_counter_starts_a_new_history(messy):
    norm = Normaliser(np.zeros(N_CHANNELS), np.ones(N_CHANNELS))
    hours = np.concatenate([np.arange(500, 560), np.arange(0, 50)])
    n = len(hours)
    w, used = history_windows(
        hours,
        messy.channels[0, :n],
        messy.age_h[0, :n],
        np.ones(n, bool),
        np.array([59, 60, 90, n - 3, n - 1]),
        norm,
        norm,
    )
    assert used.tolist() == [3, 4], "only ends with 48 hours of the new history behind them"
    assert len(w.prognosis) == 2


def test_an_unknown_reading_never_raises_an_alarm():
    x = np.zeros((1, WINDOW, N_CHANNELS))
    x[0, 5, 2] = np.nan
    filled, complete = fill_window(x)
    assert not np.isnan(filled).any()
    assert complete[0].sum() == N_CHANNELS - 1 and not complete[0, 2]


def test_drift_index_sees_a_shift():
    rng = np.random.default_rng(0)
    edges = np.quantile(rng.normal(size=10_000), np.linspace(0.1, 0.9, 9))
    ref = {"edges": [edges] * N_CHANNELS, "share": [[0.1] * 10] * N_CHANNELS}
    same = rng.normal(size=(5000, N_CHANNELS))
    assert psi(same, ref).max() < 0.02
    assert psi(same + 1, ref).min() > 0.5
