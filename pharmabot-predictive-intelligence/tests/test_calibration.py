"""What people see of a forecast: the careful life, its range, and how both are judged."""

import numpy as np
import pytest
from pharmabot_features.outputs import Prognosis, apply_intervals, interpret
from pharmabot_ml import assessment as A
from pharmabot_ml.calibration import fit_life_table
from pharmabot_ml.dataset import Labels
from pharmabot_sim.spec import COMPONENT_KEYS, N_COMPONENTS, RUL_CAP_H
from sklearn.metrics import average_precision_score


def fleet(windows: int, seed: int) -> tuple[np.ndarray, Labels]:
    """Lives and the forecasts of a model that is right on average. A third of the parts is
    healthy, and errors grow with the life, as they do in the simulator."""
    rng = np.random.default_rng(seed)
    clue = rng.uniform(0, 1080, (windows, N_COMPONENTS))
    life = np.clip(clue + rng.normal(0, 30 + 0.12 * clue), 0, RUL_CAP_H).astype(np.float32)
    grid = np.linspace(0, 1080, 200)
    draws = grid[:, None] + (30 + 0.12 * grid)[:, None] * rng.standard_normal((200, 4000))
    forecast = np.interp(clue, grid, np.clip(draws, 0, RUL_CAP_H).mean(1))
    known = np.ones(life.shape, bool)
    return forecast, Labels(life, (life <= 168).astype(np.float32), known, known)


def shown(raw: np.ndarray, table: dict) -> Prognosis:
    return interpret(raw / RUL_CAP_H, np.full(raw.shape, 0.5), {"life_table": table})


@pytest.fixture(scope="module")
def table():
    return fit_life_table(*fleet(20_000, 0))


def test_the_forecast_is_no_longer_optimistic_shortly_before_a_failure(table):
    raw, y = fleet(20_000, 1)
    final = y.rul_h < 72
    before = (raw - y.rul_h)[final].mean()
    after = (shown(raw, table).rul - y.rul_h)[final].mean()
    assert before > 10
    assert abs(after) < 2
    # the price elsewhere is small
    near = y.rul_h < RUL_CAP_H
    assert np.abs(shown(raw, table).rul - y.rul_h)[near].mean() < (
        1.05 * np.abs(raw - y.rul_h)[near].mean()
    )


def test_the_correction_is_not_a_constant(table):
    """Release 2.0.0 promised 21 h too much on average. Taking 21 h off everything is no fix."""
    raw = np.repeat(np.linspace(20, 700, 50)[:, None], N_COMPONENTS, 1)
    taken = raw - shown(raw, table).rul
    assert np.ptp(taken) > 20


def test_ranges_hold_their_share_for_every_component(table):
    raw, y = fleet(20_000, 2)
    p, near = shown(raw, table), y.rul_h < RUL_CAP_H
    inside = (y.rul_h >= p.low) & (y.rul_h <= p.high)
    for c in range(N_COMPONENTS):
        assert inside[near[:, c], c].mean() == pytest.approx(0.8, abs=0.03)


def test_life_table_never_goes_backwards(table):
    for column in ("life_h", "low_h", "high_h"):
        rows = np.array(table[column])
        assert rows.shape == (N_COMPONENTS, len(table["raw_h"]))
        assert (np.diff(rows, axis=1) >= 0).all()
        assert (rows >= 0).all() and (rows <= RUL_CAP_H).all()
    assert (np.array(table["low_h"]) <= np.array(table["life_h"])).all()
    assert (np.array(table["life_h"]) <= np.array(table["high_h"])).all()


def test_models_without_a_table_answer_as_in_version_2():
    """Models of version 2.0.0 stay deployable, so a rollback changes nothing."""
    edges = [0, 100, RUL_CAP_H]
    iv = {"edges": edges, "low": [[-10, -50]] * N_COMPONENTS, "high": [[20, 60]] * N_COMPONENTS}
    share = np.repeat(np.array([[50], [400], [800]]) / RUL_CAP_H, N_COMPONENTS, 1)
    p = interpret(share, np.full(share.shape, 0.3), {"intervals": iv})
    np.testing.assert_allclose(p.rul[:, 0], [50, 400, RUL_CAP_H])
    np.testing.assert_allclose(p.low[:, 0], [40, 350, RUL_CAP_H - 50])
    np.testing.assert_allclose(p.high[:, 0], [70, 460, RUL_CAP_H])
    np.testing.assert_allclose(p.low, apply_intervals(p.rul, iv)[0])


# --- judging a model ------------------------------------------------------------------------
def scored(robots: int = 40, seed: int = 3, habit: float = 40) -> A.Scored:
    """Every robot has its own habit, so windows of one robot err in the same direction."""
    rng = np.random.default_rng(seed)
    hours = np.arange(0, 2400, 24)
    robot, hour = np.repeat(np.arange(robots), len(hours)), np.tile(hours, robots)
    life = np.empty((len(robot), N_COMPONENTS), np.float32)
    for r in range(robots):
        end = rng.uniform(300, 2400, N_COMPONENTS)
        left = end - hours[:, None]
        life[robot == r] = np.clip(np.where(left < 0, left + 2400, left), 0, RUL_CAP_H)
    known = np.ones(life.shape, bool)
    off = rng.normal(0, habit, (robots, N_COMPONENTS))[robot] + rng.normal(0, 20, life.shape)
    rul = np.clip(life + off, 0, RUL_CAP_H)
    risk = 1 / (1 + np.exp((rul - 168) / 30))
    p = Prognosis(rul, np.maximum(rul - 50, 0), np.minimum(rul + 50, RUL_CAP_H), risk)
    y = Labels(life, (life <= 168).astype(np.float32), known, known)
    return A.Scored(p, y, robot, hour)


@pytest.fixture(scope="module")
def example():
    return scored()


def test_summary_is_the_plain_mean_over_windows(example):
    s, report = example, A.summary(example)
    error, near, final = s.p.rul - s.y.rul_h, s.y.rul_h < RUL_CAP_H, s.y.rul_h < 72
    assert report["mae_last30d_h"] == pytest.approx(np.abs(error[near]).mean())
    assert report["bias_final72h_h"] == pytest.approx(error[final].mean())
    assert report["overestimate_rate"] == pytest.approx((error[final] > 48).mean())
    inside = (s.y.rul_h >= s.p.low) & (s.y.rul_h <= s.p.high)
    for c, name in enumerate(COMPONENT_KEYS):
        assert report["per_component"]["coverage_last30d"][name] == pytest.approx(
            inside[near[:, c], c].mean()
        )
    assert report["error_percentiles_final72h"]["all"]["p50"] == pytest.approx(
        np.median(error[final])
    )


def test_interval_score_punishes_misses_and_width():
    ends = np.array([[100.0], [100.0], [0.0]]), np.array([[200.0], [200.0], [720.0]])
    life = np.array([[150.0], [250.0], [150.0]])
    s = A.Scored.__new__(A.Scored)
    s.p = Prognosis(life, *ends, life)
    s.y = Labels(life, life, life > 0, life > 0)
    # inside: only the width counts; 50 h above the range costs 2 / 0.2 times 50 h more
    np.testing.assert_allclose(s.interval_score()[:, 0], [100, 600, 720])


def test_uncertainty_comes_from_robots_and_not_from_windows(example):
    """100 windows of one robot are not 100 independent robots."""
    s = example
    draws = A.resamples(len(s.names), 2000, 0)
    got = A.distributions(s, draws, pr_auc=False)["bias_final72h_h"].std()
    final = s.final72h
    naive = (s.p.rul - s.y.rul_h)[final].std() / np.sqrt(final.sum())
    assert got > 1.3 * naive
    # against fleets that are really simulated again
    again = [A.summary(scored(seed=100 + i))["bias_final72h_h"] for i in range(60)]
    assert got == pytest.approx(np.std(again), rel=0.35)


def test_resampled_average_precision_agrees_with_scikit_learn(example):
    s = example
    draws = A.resamples(len(s.names), 3, 1)
    fast = A.bootstrap_pr_auc(s, np.vstack([np.ones(len(s.names)), draws]))
    fails, risk = s.y.fails.ravel(), s.p.risk.ravel()
    exact = [average_precision_score(fails, risk)]
    for row in draws:
        weight = np.repeat(row[s.index][:, None], N_COMPONENTS, 1).ravel()
        exact.append(average_precision_score(fails, risk, sample_weight=weight))
    np.testing.assert_allclose(fast, exact, atol=2e-3)


def test_a_model_does_not_differ_from_itself(example):
    d = A.distributions(example, A.resamples(len(example.names), 200, 0))
    for gap in A.paired(d, d).values():
        assert gap["difference"] == 0 and not gap["meaningful"]


def test_pairing_finds_a_small_difference_that_single_intervals_hide(example):
    better = Prognosis(example.p.rul, example.p.low, example.p.high, example.p.risk)
    better.rul = example.y.rul_h + 0.9 * (example.p.rul - example.y.rul_h)
    other = A.Scored(better, example.y, example.robot, example.hour)
    draws = A.resamples(len(example.names), 400, 0)
    a, b = (A.distributions(s, draws, pr_auc=False) for s in (other, example))
    alone = A.confidence(a)["mae_last30d_h"], A.confidence(b)["mae_last30d_h"]
    assert alone[0][1] > alone[1][0]  # the two intervals overlap
    gap = A.paired(a, b)["mae_last30d_h"]
    assert gap["meaningful"] and gap["difference"] < 0
