from dataclasses import replace

import numpy as np
import pytest
import torch
from pharmabot_api.inference import Model, anomaly_scores, history_windows
from pharmabot_features.outputs import calibrate, interpret
from pharmabot_features.pipeline import WARMUP
from pharmabot_ml import dataset as ds
from pharmabot_ml.combine import average, component_weights, run, tree_inputs, trees_to_onnx
from pharmabot_ml.evaluate import alarm_metrics, fit_calibration
from pharmabot_ml.export import to_onnx
from pharmabot_ml.models import PROGNOSIS_MODELS, Autoencoder
from pharmabot_ml.train import Fleet, fit_weibull, physics_loss, summaries
from pharmabot_sim.physics import FleetConfig, FleetSimulator
from pharmabot_sim.spec import FAULTS, N_CHANNELS, N_COMPONENTS, RUL_CAP_H, WINDOW
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


@pytest.fixture(scope="module")
def fleet():
    """Robots from a seed that no training run uses."""
    return ds.simulate(replace(ds.BASE, name="tests", robots=24, hours=3000, seed=20_26))


@pytest.fixture(scope="module")
def champions(root, registry):
    return {
        m["task"]: Model.load(
            0, (root / "machine-learning/artifacts" / m["file"]).read_bytes(), m["meta"]
        )
        for m in registry
        if m["stage"] == "champion"
    }


def served(champions, h, robot, ends):
    """Windows built the way the inference service builds them."""
    return history_windows(
        np.arange(h.channels.shape[1]),
        h.channels[robot],
        h.age_h[robot],
        h.in_service[robot],
        ends,
        champions["prognosis"].normaliser,
        champions["anomaly"].normaliser,
    )


def test_robots_are_never_shared_between_splits():
    a, b, c = ds.split_robots(100)
    assert len(a) + len(b) + len(c) == 100
    assert not set(a) & set(b) and not set(a) & set(c) and not set(b) & set(c)


def test_the_same_seed_gives_the_same_dataset():
    small = replace(ds.BASE, robots=4, hours=200)
    assert ds.fingerprint(ds.simulate(small)) == ds.fingerprint(ds.simulate(small))
    other = ds.simulate(replace(small, seed=small.seed + 1))
    assert ds.fingerprint(other) != ds.fingerprint(ds.simulate(small))


def test_varied_robots_include_old_parts():
    """A fleet that begins with new parts shows no part older than its recording."""
    specs = ds.varied(20, 100)
    assert sum(s.robots for s in specs) == 20
    assert all(s.hours - s.skip_hours == 100 for s in specs)
    older = [s for s in specs if s.skip_hours]
    assert len(older) == len(specs) / 2
    h = ds.simulate(older[0])
    assert h.channels.shape[1] == 100
    assert h.age_h.max() > 1500


def test_remaining_life_counts_down_to_the_failure(fleet):
    failures = np.argwhere(fleet.rul_h == 0)
    assert len(failures) > 20
    for robot, hour, c in failures[:20]:
        if hour >= 5:
            before = fleet.rul_h[robot, hour - 5 : hour + 1, c]
            np.testing.assert_array_equal(before, [5, 4, 3, 2, 1, 0])


def test_parts_replaced_early_never_teach_a_failure_date():
    planned = FleetConfig(preventive_share=1.0)
    h = ds.simulate(replace(ds.BASE, robots=12, hours=1500, seed=5, config=planned))
    assert h.censored.any()
    y = ds.labels(h, ds.windows(h, np.arange(12), 10))
    cens = ~y.known
    assert cens.any()
    assert (y.fails[cens] == 0).all()
    # whether such a part would have failed this week is unknown unless it survived the week
    assert not y.known_risk[cens & (y.rul_h <= 168)].any()


def test_serving_builds_the_same_windows_as_training(fleet, champions):
    """Same history in, same numbers out: the training pipeline and the live service."""
    features = champions["prognosis"].normaliser.features(ds.cleaned(fleet), fleet.age_h)
    ends = np.array([WINDOW + WARMUP + 40, 700, 1500])
    w, used = served(champions, fleet, 3, ends)
    np.testing.assert_array_equal(used, [0, 1, 2])
    split = ds.Split(np.full(3, 3), ends)
    np.testing.assert_allclose(w.prognosis, ds.gather(features, split), atol=1e-5)


def test_features_do_not_depend_on_how_many_robots_are_read_at_once(fleet):
    norm = ds.Normaliser.fit(ds.cleaned(fleet).channels)
    whole = norm.features(ds.cleaned(fleet), fleet.age_h)
    assert np.array_equal(ds.features(fleet, norm, robots=3), whole)


def test_champion_beats_a_fixed_schedule_on_new_robots(fleet, champions):
    m = champions["prognosis"]
    split = ds.windows(fleet, np.arange(24), 30)
    y = ds.labels(fleet, split)
    x = m.normaliser.features(ds.cleaned(fleet), fleet.age_h)
    p = interpret(*m.predict(ds.gather(x, split)), m.meta)
    near = y.known & (y.rul_h < RUL_CAP_H)
    error = np.abs(p.rul - y.rul_h)[near].mean()
    best_constant = np.abs(y.rul_h[near] - np.median(y.rul_h[near])).mean()
    assert error < 95
    assert error < 0.6 * best_constant
    assert 0.7 < ((y.rul_h >= p.low) & (y.rul_h <= p.high))[near].mean() < 0.92
    assert p.risk[y.known_risk & (y.fails == 1)].mean() > 0.6
    assert p.risk[y.known_risk & (y.fails == 0)].mean() < 0.05


def test_strong_faults_raise_the_anomaly_score(champions):
    known = [k for k, f in FAULTS.items() if not f.held_out]
    sim = FleetSimulator(len(known), 11, FleetConfig(fault_rate_per_h=0, sensor_fault_rate_per_h=0))
    history = [sim.step().channels for _ in range(110)]
    norm = champions["anomaly"].normaliser

    def score():
        from pharmabot_features.pipeline import clean

        signals = norm.signals(clean(np.stack(history, 1), axis=1))[:, -WINDOW:]
        return anomaly_scores(champions["anomaly"], signals)[0]

    before = score()
    for i, f in enumerate(known):
        sim.inject_fault(i, f, hours=24)
    history += [sim.step().channels for _ in range(16)]
    assert (before < 1).mean() >= 0.8
    # single robots can miss a fault, so this asks for most of them
    assert (score() > 1).mean() >= 0.8


def test_physics_loss_is_zero_only_for_a_consistent_countdown():
    gap = ds.PAIR_GAP / RUL_CAP_H
    now, earlier = torch.tensor([[0.4]]), torch.tensor([[0.4 + gap]])
    assert physics_loss(now, earlier, now, earlier).item() == pytest.approx(0, abs=1e-9)
    assert physics_loss(earlier, now, now, earlier).item() > 0
    # after a replacement the prediction may jump up freely
    assert physics_loss(torch.tensor([[1.0]]), now, torch.tensor([[1.0]]), now).item() == 0


def exact(rul, fails=None):
    yes = np.ones(rul.shape, bool)
    return ds.Labels(rul, (rul <= 168).astype(np.float32) if fails is None else fails, yes, yes)


def test_calibration_corrects_an_overconfident_risk():
    rng = np.random.default_rng(1)
    honest = rng.uniform(0.02, 0.98, (40_000, 8))
    fails = (rng.uniform(size=honest.shape) < honest).astype(np.float32)
    odds = np.log(honest / (1 - honest))
    overconfident = 1 / (1 + np.exp(-2.5 * odds))
    fixed = calibrate(overconfident, fit_calibration(overconfident, exact(honest, fails)))
    assert np.abs(fixed - honest).mean() < 0.02 < np.abs(overconfident - honest).mean()


def test_weibull_fit_recovers_a_known_life():
    life = 1000 * np.random.default_rng(2).weibull(3, 4000)
    seen = np.minimum(life, 1100)  # some parts were still working when the study ended
    shape, scale = sorted(fit_weibull(seen, life <= 1100))
    assert shape == pytest.approx(3, rel=0.08)
    assert scale == pytest.approx(1000, rel=0.03)


def test_alarms_count_failures_and_false_alarms():
    """One part fails with ample warning, one alarm is false."""
    hour = np.arange(0, 1000, 10)
    risk, rul = np.zeros((100, 8)), np.full((100, 8), RUL_CAP_H, np.float32)
    rul[:, 0] = np.clip(990 - hour, 0, RUL_CAP_H)
    risk[hour >= 890, 0] = 0.9
    risk[(hour >= 100) & (hour < 150), 1] = 0.9
    a = alarm_metrics(risk, exact(rul), np.zeros(100, int), hour)
    assert a["failures"] == 1
    assert a["warned_a_day_ahead"] == 1
    assert a["false_alarms_per_robot_month"] > 0


@pytest.mark.parametrize("name", [*PROGNOSIS_MODELS, "autoencoder"])
def test_export_accepts_any_batch_size(name):
    import onnxruntime as ort

    model = Autoencoder() if name == "autoencoder" else PROGNOSIS_MODELS[name]()
    session = ort.InferenceSession(to_onnx(model.eval()))
    features = N_CHANNELS if name == "autoencoder" else ds.N_FEATURES
    for n in (1, 7):
        x = np.zeros((n, WINDOW, features), np.float32)
        assert session.run(None, {"window": x})[0].shape[0] == n


def test_exported_boosting_answers_like_scikit_learn(fleet, champions):
    """In version 2 about 1% of the windows took another branch in ONNX, because counters give the
    same statistics again and again and both libraries round their last digits differently."""
    robots = Fleet(fleet, champions["prognosis"].normaliser)
    s = ds.windows(fleet, np.arange(len(fleet.channels)), 12)
    x, y = tree_inputs(summaries(robots, s)), ds.labels(fleet, s)
    few = {"max_iter": 40, "random_state": 0}
    lives = [HistGradientBoostingRegressor(**few).fit(x, y.rul_h[:, c]) for c in range(2)]
    risks = [HistGradientBoostingClassifier(**few).fit(x, y.fails[:, c]) for c in range(2)]
    each = N_COMPONENTS // 2
    windows = ds.gather(robots.x, s)
    rul, risk = run(trees_to_onnx(lives * each, risks * each, windows[:200]), windows)
    for c in range(2):
        gap = np.abs(rul[:, c] * RUL_CAP_H - np.clip(lives[c].predict(x), 0, RUL_CAP_H))
        assert (gap > 0.01).mean() < 0.001 and gap.mean() < 0.005
        assert np.abs(risk[:, c] - risks[c].predict_proba(x)[:, 1]).mean() < 1e-4


def test_a_mixture_counts_each_model_differently_for_each_component(fleet, champions):
    """The merged file must answer exactly like its members, weighted by hand."""
    torch.manual_seed(0)
    blobs = [to_onnx(PROGNOSIS_MODELS[name]()) for name in ("gru", "lstm")]
    x = ds.gather(Fleet(fleet, champions["prognosis"].normaliser).x, ds.windows(fleet, [0], 100))
    weights = np.random.default_rng(0).dirichlet([1, 1], N_COMPONENTS).T
    each = [run(blob, x) for blob in blobs]
    for got, parts in zip(run(average(blobs, weights), x), zip(*each, strict=True), strict=True):
        assert np.allclose(got, sum(w * p.clip(0, 1) for w, p in zip(weights, parts, strict=True)))


def test_mixture_weights_recover_how_the_lives_were_mixed():
    rng = np.random.default_rng(0)
    forecasts = rng.uniform(0, 600, (500, N_COMPONENTS, 2))
    truth = rng.dirichlet([1, 1], N_COMPONENTS)
    life = np.einsum("wcm,cm->wc", forecasts, truth)
    assert np.allclose(component_weights(forecasts, exact(life)), truth.T)
