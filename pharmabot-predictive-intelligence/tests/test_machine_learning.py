import numpy as np
import pytest
import torch
from pharmabot_api.inference import Model, anomaly_scores, make_windows, prognose
from pharmabot_ml import dataset as ds
from pharmabot_ml.evaluate import apply_intervals, fit_intervals
from pharmabot_ml.export import to_onnx
from pharmabot_ml.models import Autoencoder, LSTMPrognosis
from pharmabot_ml.train import physics_loss
from pharmabot_sim.spec import N_CHANNELS, RUL_CAP_H, WINDOW


@pytest.fixture(scope="module")
def fleet():
    """Robots from a seed that no training run uses."""
    return ds.simulate(24, 3000, seed=20_26)


@pytest.fixture(scope="module")
def champions(root, registry):
    out = {}
    for m in registry:
        if m["stage"] == "champion":
            blob = (root / "machine-learning/artifacts" / m["file"]).read_bytes()
            out[m["task"]] = Model.load(0, blob, m["meta"])
    return out


def test_robots_are_never_shared_between_splits():
    a, b, c = ds.split_robots(100)
    assert len(a) + len(b) + len(c) == 100
    assert not set(a) & set(b) and not set(a) & set(c) and not set(b) & set(c)


def test_remaining_life_counts_down_to_the_failure(fleet):
    rul, damage = fleet.rul_h, fleet.damage
    failures = np.argwhere(rul == 0)
    assert len(failures) > 20
    np.testing.assert_allclose(damage[rul == 0], 1)
    for robot, hour, c in failures[:20]:
        if hour >= 5:
            np.testing.assert_array_equal(rul[robot, hour - 5 : hour + 1, c], [5, 4, 3, 2, 1, 0])


def test_windows_end_at_the_predicted_hour(fleet):
    features = np.concatenate([fleet.channels, fleet.age_h], -1)
    split = ds.Split(np.array([3]), np.array([500]))
    window = ds.gather(features, split)[0]
    np.testing.assert_array_equal(window, features[3, 500 - WINDOW + 1 : 501])


def test_serving_builds_the_same_windows_as_training(fleet):
    features = fleet.channels[0, :200]
    split = ds.Split(np.zeros(1, int), np.array([120]))
    np.testing.assert_array_equal(
        make_windows(features)[120 - WINDOW + 1], ds.gather(fleet.channels, split)[0]
    )


def test_champion_beats_a_fixed_schedule_on_new_robots(fleet, champions):
    split = ds.windows(fleet, np.arange(24), 30)
    rul, fails = ds.labels(fleet, split)
    p = prognose(
        champions["prognosis"], ds.gather(fleet.channels, split), ds.gather(fleet.age_h, split)
    )
    near = rul < RUL_CAP_H
    error = np.abs(p.rul - rul)[near].mean()
    best_constant = np.abs(rul[near] - np.median(rul[near])).mean()
    assert error < 95
    assert error < 0.6 * best_constant
    assert 0.7 < ((rul >= p.low) & (rul <= p.high)).mean() < 0.95
    assert p.risk[fails == 1].mean() > 0.6
    assert p.risk[fails == 0].mean() < 0.05


def test_strong_faults_raise_the_anomaly_score(champions):
    from pharmabot_sim.physics import FleetSimulator
    from pharmabot_sim.spec import FAULT_KEYS

    sim = FleetSimulator(len(FAULT_KEYS), seed=11, fault_rate_per_h=0)
    history = [sim.step().channels for _ in range(100)]
    before, _ = anomaly_scores(champions["anomaly"], np.stack(history[-WINDOW:], 1))
    for i, f in enumerate(FAULT_KEYS):
        sim.inject_fault(i, f, hours=20)
    history += [sim.step().channels for _ in range(12)]
    after, _ = anomaly_scores(champions["anomaly"], np.stack(history[-WINDOW:], 1))
    assert (before < 1).all()
    assert (after > 1).all()


def test_physics_loss_is_zero_only_for_a_consistent_countdown():
    gap = ds.PAIR_GAP / RUL_CAP_H
    now, earlier = torch.tensor([[0.4]]), torch.tensor([[0.4 + gap]])
    assert physics_loss(now, earlier, now, earlier).item() == pytest.approx(0, abs=1e-9)
    assert physics_loss(earlier, now, now, earlier).item() > 0
    # after a replacement the prediction may jump up freely
    assert physics_loss(torch.tensor([[1.0]]), now, torch.tensor([[1.0]]), now).item() == 0


def test_intervals_reach_their_coverage():
    rng = np.random.default_rng(0)
    true = rng.uniform(0, 700, (20_000, 1))
    pred = np.clip(true + rng.normal(0, 60, true.shape), 0, 720)
    low, high = apply_intervals(pred, fit_intervals(pred[:10_000], true[:10_000]))
    inside = (true >= low) & (true <= high)
    assert inside[10_000:].mean() == pytest.approx(0.8, abs=0.03)


@pytest.mark.parametrize("model", [LSTMPrognosis(), Autoencoder()])
def test_export_accepts_any_batch_size(model):
    import onnxruntime as ort

    session = ort.InferenceSession(to_onnx(model))
    features = N_CHANNELS if isinstance(model, Autoencoder) else ds.N_FEATURES
    for n in (1, 7):
        x = np.zeros((n, WINDOW, features), np.float32)
        assert session.run(None, {"window": x})[0].shape[0] == n
