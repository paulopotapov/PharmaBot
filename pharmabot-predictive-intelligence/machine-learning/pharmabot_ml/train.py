"""Training entry points, used by the CLI (`python -m pharmabot_ml.cli`) and the trainer service."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from pharmabot_features.outputs import Prognosis, interpret, relative_residual
from pharmabot_features.pipeline import fill_window
from pharmabot_sim.spec import COMPONENTS, FAULT_KEYS, N_COMPONENTS, RUL_CAP_H, WINDOW
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from torch import nn

from . import dataset as ds
from .calibration import fit_life_table
from .combine import component_weights, run, tree_inputs, trees_to_onnx
from .evaluate import (
    alarm_metrics,
    anomaly_metrics,
    fit_calibration,
    prognosis_metrics,
    reliability,
)
from .models import PROGNOSIS_MODELS, Autoencoder, SurvivalPrognosis, survival_loss

Progress = Callable[[dict], None]
Raw = tuple[np.ndarray, np.ndarray]  # remaining life as a share of the cap, uncalibrated risk


@dataclass
class TrainConfig:
    model: str = "lstm"
    robots: int = 480
    hours: int = 6000
    stride: int = 8
    epochs: int = 20
    batch_size: int = 512
    learning_rate: float = 2e-3
    physics_weight: float = 0.3
    # windows close to a failure are rare and matter most
    near_failure_weight: float = 1.5
    seed: int = 0


class Fleet:
    """The history of some robots and what the models read of it."""

    def __init__(self, h: ds.History, norm: ds.Normaliser):
        self.h, self.x = h, ds.features(h, norm)


Predictor = Callable[[Fleet, ds.Split], Raw]


class Data(Fleet):
    """Everything derived from the training robots. The same config gives the same split.

    With `varied`, half of the robots work under other conditions or have older parts. They only
    train: normalisation, the picture of a normal robot and the test robots come from the usual
    half, which for 480 robots is exactly the fleet of version 2.
    """

    def __init__(self, robots: int, hours: int, stride: int, varied: bool = True):
        usual = robots - robots // 2 if varied else robots
        self.specs = [replace(ds.TRAINING, robots=usual, hours=hours)]
        self.specs += ds.varied(robots - usual, hours)
        self.h = ds.together([ds.simulate(s) for s in self.specs])
        self.train_r, self.val_r, self.test_r = ds.split_robots(usual)
        cleaned = ds.cleaned(self.h)
        self.norm = ds.Normaliser.fit(cleaned.channels[self.train_r])
        self.x = ds.features(self.h, self.norm)
        self.signals = self.norm.signals(cleaned)
        self.dataset = ds.describe(self.specs, self.h)
        self.reference = self._reference(cleaned.channels)
        others = np.arange(usual, robots)
        judge = others % 8 == 0  # these decide with the usual ones when a training stops
        self.train = ds.windows(self.h, np.concatenate([self.train_r, others[~judge]]), stride)
        self.val = ds.windows(self.h, np.concatenate([self.val_r, others[judge]]), stride)
        self.test = ds.windows(self.h, self.test_r, stride)

    def _reference(self, channels: np.ndarray) -> dict:
        """What "normal" looks like: drift is measured against the histogram, explanations
        against the average robot with nearly new parts."""
        train = channels[self.train_r]
        flat = train[self.h.in_service[self.train_r]]
        edges = np.nanquantile(flat, np.linspace(0.1, 0.9, 9), axis=0)
        bins = [np.digitize(c[~np.isnan(c)], e) for c, e in zip(flat.T, edges.T, strict=True)]
        share = [np.bincount(b, minlength=10) / len(b) for b in bins]
        fresh = (self.h.damage[self.train_r] < 0.25).all(-1) & self.h.in_service[self.train_r]
        healthy = self.x[self.train_r][fresh].mean(0)
        return {
            "edges": edges.T.round(4).tolist(),
            "share": np.round(share, 4).tolist(),
            "healthy": healthy.round(4).tolist(),
        }


def predict(model: nn.Module, x: np.ndarray, split: ds.Split) -> Raw:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(split.hour), 4096):
            part = ds.Split(split.robot[i : i + 4096], split.hour[i : i + 4096])
            rul, logit = model(torch.from_numpy(ds.gather(x, part)))
            out.append((rul.numpy(), torch.sigmoid(logit).numpy()))
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def jitter(data: Data, stride: int, rng: np.random.Generator) -> ds.Split:
    """Shift every training window by less than one stride, so each epoch sees new windows."""
    s = data.train
    moved = np.minimum(s.hour + rng.integers(0, stride, len(s.hour)), data.h.rul_h.shape[1] - 1)
    ok = data.h.in_service[s.robot, moved] & data.h.online[s.robot, moved]
    return ds.Split(s.robot, np.where(ok, moved, s.hour))


def physics_loss(
    rul: torch.Tensor, earlier: torch.Tensor, y: torch.Tensor, y_earlier: torch.Tensor
) -> torch.Tensor:
    """Wear is irreversible: without a replacement, remaining life can only go down, and once
    below the cap it goes down by exactly the hours that passed."""
    gap = ds.PAIR_GAP / RUL_CAP_H
    same_part = y <= y_earlier  # a replacement in between makes the label jump up
    counting = same_part & (y_earlier < 1)
    drop = earlier - rul
    monotonic = (torch.relu(-drop) * same_part).pow(2)
    consistent = ((drop - gap) * counting).pow(2)
    return (monotonic + consistent).mean()


def train_prognosis(cfg: TrainConfig, data: Data, progress: Progress = lambda _: None) -> dict:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = PROGNOSIS_MODELS[cfg.model]()
    val = ds.labels(data.h, data.val)
    opt = torch.optim.AdamW(model.parameters(), cfg.learning_rate, weight_decay=1e-3)
    steps = cfg.epochs * -(-len(data.train.hour) // cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.learning_rate, total_steps=steps)
    huber = nn.SmoothL1Loss(beta=0.1, reduction="none")
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def loss_of(xb: torch.Tensor, s: ds.Split) -> torch.Tensor:
        lab = ds.labels(data.h, s)
        y = torch.from_numpy(lab.rul_h / RUL_CAP_H)
        known, known_risk = torch.from_numpy(lab.known), torch.from_numpy(lab.known_risk)
        if isinstance(model, SurvivalPrognosis):
            failed = (known & (y < 1)).float()
            return survival_loss(*model.parameters_of(xb), y, failed).mean()
        rul, logit = model(xb)
        weight = 1 + cfg.near_failure_weight * torch.exp(-y * RUL_CAP_H / 120)
        # a part replaced early lived at least y: only a shorter estimate is an error
        target = torch.where(known, y, torch.maximum(y, rul.detach()))
        risk = bce(logit, torch.from_numpy(lab.fails)) * known_risk
        loss = (weight * huber(rul, target)).mean() + 0.2 * risk.mean()
        if cfg.model == "lstm_physics":
            before, _ = model(torch.from_numpy(ds.gather(data.x, s, ds.PAIR_GAP)))
            y_before = torch.from_numpy(data.h.rul_h[s.robot, s.hour - ds.PAIR_GAP] / RUL_CAP_H)
            loss = loss + cfg.physics_weight * physics_loss(rul, before, y, y_before)
        return loss

    curve, best, best_state, t0 = [], np.inf, None, time.time()
    for epoch in range(cfg.epochs):
        model.train()
        train = jitter(data, cfg.stride, rng)
        total, order = 0.0, rng.permutation(len(train.hour))
        for i in range(0, len(order), cfg.batch_size):
            idx = np.sort(order[i : i + cfg.batch_size])
            s = ds.Split(train.robot[idx], train.hour[idx])
            loss = loss_of(torch.from_numpy(ds.gather(data.x, s)), s)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        rul = np.clip(predict(model, data.x, data.val)[0] * RUL_CAP_H, 0, RUL_CAP_H)
        err, near = np.abs(rul - val.rul_h), val.known & (val.rul_h < RUL_CAP_H)
        point = {
            "epoch": epoch + 1,
            "train_loss": total / len(order),
            "val_mae_h": float(err[val.known].mean()),
            "val_mae_last30d_h": float(err[near].mean()),
        }
        curve.append(point)
        progress(point)
        if point["val_mae_last30d_h"] < best:
            best = point["val_mae_last30d_h"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return {
        "model": model,
        "config": asdict(cfg),
        "curve": curve,
        **assess(lambda fleet, s: predict(model, fleet.x, s), data),
        "train_seconds": time.time() - t0,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def calibration_answers(
    predictor: Predictor, norm: ds.Normaliser
) -> tuple[np.ndarray, np.ndarray, ds.Labels]:
    """Raw answers for robots that have trained no network and stopped no training, so the errors
    on them are honest."""
    parts = []
    for spec in ds.CALIBRATION:
        fleet = Fleet(ds.simulate(spec), norm)
        s = ds.windows(fleet.h, np.arange(spec.robots), ds.CALIBRATION_STRIDE)
        parts.append((*predictor(fleet, s), ds.labels(fleet.h, s)))
    share, risk = (np.concatenate([p[i] for p in parts]) for i in (0, 1))
    return share, risk, ds.join([p[2] for p in parts])


def calibrate(predictor: Predictor, norm: ds.Normaliser) -> dict:
    """Fits what turns raw answers into lives, ranges and risks."""
    share, risk, y = calibration_answers(predictor, norm)
    return {
        "life_table": fit_life_table(np.clip(share, 0, 1) * RUL_CAP_H, y),
        "calibration": fit_calibration(risk, y),
    }


def assess(predictor: Predictor, data: Data) -> dict:
    """Calibrates on the calibration fleet, then reports validation and test robots."""
    outputs = calibrate(predictor, data.norm)
    val, test = ds.labels(data.h, data.val), ds.labels(data.h, data.test)
    v, t = (interpret(*predictor(data, s), outputs) for s in (data.val, data.test))
    report = prognosis_metrics(t, test)
    near = np.argwhere(test.known & (test.rul_h < RUL_CAP_H))
    pick = np.random.default_rng(0).permutation(near)[:400]
    report["scatter"] = [
        [round(float(test.rul_h[i, c])), round(float(t.rul[i, c])), int(c)] for i, c in pick
    ]
    report["reliability"] = reliability(t.risk[test.known_risk], test.fails[test.known_risk])
    report["alarms"] = alarm_metrics(t.risk, test, data.test.robot, data.test.hour)
    return {**outputs, "val": prognosis_metrics(v, val), "test": report}


def run_windows(blob: bytes, fleet: Fleet, s: ds.Split) -> Raw:
    """An ONNX file on the windows of a fleet."""
    parts = [run(blob, ds.gather(fleet.x, b)) for b in batches(s)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def fit_weights(blobs: list[bytes], norm: ds.Normaliser) -> np.ndarray:
    """What each of these models counts for each component in a mixture, (model, component)."""

    def side_by_side(fleet: Fleet, s: ds.Split) -> Raw:
        each = [run_windows(blob, fleet, s) for blob in blobs]
        return np.stack([e[0] for e in each], -1), np.stack([e[1] for e in each], -1)

    share, _, y = calibration_answers(side_by_side, norm)
    return component_weights(np.clip(share, 0, 1) * RUL_CAP_H, y)


def score_graph(blob: bytes, data: Data) -> dict:
    """Metrics of a finished ONNX graph, computed exactly as it will be served."""
    return assess(lambda fleet, s: run_windows(blob, fleet, s), data)


def score_history(blob: bytes, meta: dict, h: ds.History, stride: int = 24) -> dict:
    """A served model on another fleet, for robustness checks."""
    fleet = Fleet(h, ds.Normaliser.from_json(meta["normaliser"]))
    s = ds.windows(h, np.arange(len(fleet.x)), stride)
    p: Prognosis = interpret(*run_windows(blob, fleet, s), meta)
    y = ds.labels(h, s)
    return prognosis_metrics(p, y) | {"alarms": alarm_metrics(p.risk, y, s.robot, s.hour)}


# --- classical models -------------------------------------------------------------------------
def batches(s: ds.Split, size: int = 8192) -> Iterator[ds.Split]:
    """A few windows at a time, to save memory."""
    for i in range(0, len(s.hour), size):
        yield ds.Split(s.robot[i : i + size], s.hour[i : i + size])


def summaries(fleet: Fleet, split: ds.Split) -> np.ndarray:
    return np.concatenate([ds.summary(ds.gather(fleet.x, b)) for b in batches(split)])


def _score_from(rul: np.ndarray) -> Raw:
    """Models without a risk output are ranked by remaining life; calibration does the rest."""
    share = np.clip(rul / RUL_CAP_H, 0, 1)
    return share, np.clip(1 - share, 1e-4, 1 - 1e-4)


def baseline_age(data: Data) -> dict:
    """Scheduled maintenance: expected remaining life given only the component's age."""
    y = ds.labels(data.h, data.train)
    width = 100
    age = data.h.age_h[data.train.robot, data.train.hour] // width
    table = np.empty((N_COMPONENTS, 400))
    for c in range(N_COMPONENTS):
        k = y.known[:, c]
        bins = np.arange(int(age[k, c].max()) + 1)
        mean = [y.rul_h[k, c][np.abs(age[k, c] - b) <= 1] for b in bins]
        seen = np.array([m.mean() if len(m) else np.nan for m in mean])
        last = np.maximum.accumulate(np.where(np.isnan(seen), 0, bins))
        table[c] = seen[last][np.minimum(np.arange(400), len(bins) - 1)]

    def one(fleet: Fleet, s: ds.Split) -> Raw:
        b = np.minimum(fleet.h.age_h[s.robot, s.hour] // width, 399).astype(int)
        return _score_from(table[np.arange(N_COMPONENTS), b])

    return assess(one, data)


def fit_weibull(age: np.ndarray, failed: np.ndarray) -> tuple[float, float]:
    """Maximum likelihood shape and scale from complete and right-censored lives."""

    def nll(q: np.ndarray) -> float:
        k, lam = np.exp(q)
        z = (age / lam) ** k
        return float((z - failed * (np.log(k / lam) + (k - 1) * np.log(age / lam))).sum())

    start = [np.log(2.0), np.log(age.sum() / max(failed.sum(), 1))]
    k, lam = np.exp(minimize(nll, start, method="Nelder-Mead").x)
    return float(k), float(lam)


def component_lives(h: ds.History, robots: np.ndarray, c: int) -> tuple[np.ndarray, np.ndarray]:
    """Every life seen in the histories: its length and whether it ended in a failure."""
    age, failed = h.age_h[robots, :, c], h.rul_h[robots, :, c] == 0
    ends = np.concatenate([age[:, 1:] < age[:, :-1], np.ones((len(age), 1), bool)], 1)
    return np.maximum(age[ends], 1), failed[ends]


def baseline_weibull(data: Data) -> dict:
    """Reliability engineering without sensors: a lifetime distribution per component."""
    fits = [fit_weibull(*component_lives(data.h, data.train_r, c)) for c in range(N_COMPONENTS)]
    k, lam = np.array(fits).T

    def one(fleet: Fleet, s: ds.Split) -> Raw:
        # median remaining life of a part that has already reached this age
        age = fleet.h.age_h[s.robot, s.hour]
        base = (age / lam) ** k
        rul = lam * (base + np.log(2)) ** (1 / k) - age
        soon = ((age + 168) / lam) ** k
        return np.clip(rul / RUL_CAP_H, 0, 1), 1 - np.exp(base - soon)

    params = {
        c.key: {"shape": round(a, 3), "scale_h": round(b)}
        for c, (a, b) in zip(COMPONENTS, fits, strict=True)
    }
    return assess(one, data) | {"params": params}


def baseline_ridge(data: Data) -> dict:
    x, y = summaries(data, data.train), ds.labels(data.h, data.train)
    fits = [
        Ridge(1.0).fit(x[y.known[:, c]], y.rul_h[y.known[:, c], c]) for c in range(N_COMPONENTS)
    ]

    def one(fleet: Fleet, s: ds.Split) -> Raw:
        z = summaries(fleet, s)
        return _score_from(np.column_stack([m.predict(z) for m in fits]))

    return assess(one, data)


def baseline_forest(data: Data) -> dict:
    """Random forest. Accurate enough to compare with, too large to deploy."""
    x, y = summaries(data, data.train)[::3], ds.labels(data.h, data.train)
    fits = []
    for c in range(N_COMPONENTS):
        k = y.known[::3, c]
        m = RandomForestRegressor(60, min_samples_leaf=8, max_features=0.33, random_state=0)
        fits.append(m.fit(x[k], y.rul_h[::3, c][k]))

    def one(fleet: Fleet, s: ds.Split) -> Raw:
        z = summaries(fleet, s)
        return _score_from(np.column_stack([m.predict(z) for m in fits]))

    return assess(one, data)


def train_gbm(data: Data) -> dict:
    """Gradient boosting on window statistics, exported so that it can be deployed too."""
    t0 = time.time()
    x, y = tree_inputs(summaries(data, data.train)), ds.labels(data.h, data.train)
    weight = 1 + 1.5 * np.exp(-y.rul_h / 120)
    kw = {"max_iter": 200, "learning_rate": 0.08, "random_state": 0}
    reg, clf = [], []
    for c in range(N_COMPONENTS):
        k, r = y.known[:, c], y.known_risk[:, c]
        reg.append(HistGradientBoostingRegressor(**kw).fit(x[k], y.rul_h[k, c], weight[k, c]))
        clf.append(HistGradientBoostingClassifier(**kw).fit(x[r], y.fails[r, c]))
    few = ds.Split(data.val.robot[::40], data.val.hour[::40])
    blob = trees_to_onnx(reg, clf, ds.gather(data.x, few))
    return {"onnx": blob, **score_graph(blob, data), "train_seconds": time.time() - t0}


BASELINES = {
    "age": baseline_age,
    "weibull": baseline_weibull,
    "ridge": baseline_ridge,
    "random_forest": baseline_forest,
}


# --- anomaly detection ------------------------------------------------------------------------
FALSE_ALARM_TARGET = 0.005


@dataclass
class AnomalySet:
    x: np.ndarray  # (window, WINDOW, channel), gaps filled
    complete: np.ndarray  # (window, channel)
    fault: np.ndarray  # fault index or -1
    broken: np.ndarray  # a sensor was misbehaving


def anomaly_windows(
    signals: np.ndarray, h: ds.History, robots: np.ndarray, stride: int
) -> AnomalySet:
    """Windows touching a repair or only the edge of a fault are left out."""
    r, t = np.meshgrid(robots, np.arange(WINDOW, signals.shape[1], stride), indexing="ij")
    r, t = r.ravel(), t.ravel()
    at = t[:, None] + np.arange(-WINDOW + 1, 1)
    fault = h.fault[r[:, None], at] >= 0
    recent = fault[:, -Autoencoder.HOURS :]
    keep = h.in_service[r[:, None], at].all(1) & h.online[r, t]
    keep &= recent.all(1) | ~fault.any(1)
    r, t, at = r[keep], t[keep], at[keep]
    x, complete = fill_window(signals[r[:, None], at])
    broken = (h.sensor_fault[r[:, None], at] >= 0).any(1)
    return AnomalySet(x, complete, h.fault[r, t], broken)


def recent_change(x: np.ndarray) -> np.ndarray:
    """What the autoencoder rebuilds, for the baselines: last hours minus own baseline."""
    n = Autoencoder.HOURS
    return x[:, -n:] - x[:, :-n].mean(1, keepdims=True)


def train_anomaly(
    data: Data, epochs: int = 25, progress: Progress = lambda _: None, seed: int = 0
) -> dict:
    torch.manual_seed(seed)
    t0 = time.time()
    train = anomaly_windows(data.signals, data.h, data.train_r, 7)
    val = anomaly_windows(data.signals, data.h, data.val_r, 5)
    test = anomaly_windows(data.signals, data.h, data.test_r, 5)
    # learns normal behaviour only, at every wear level
    x = train.x[(train.fault < 0) & ~train.broken]
    normal = (val.fault < 0) & ~val.broken
    xv, cv = val.x[normal], val.complete[normal]
    model = Autoencoder()
    opt = torch.optim.AdamW(model.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tx, curve = torch.from_numpy(x), []
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(tx)).split(256):
            loss = model(tx[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        with torch.no_grad():
            v = model(torch.from_numpy(xv)).mean().item()
        curve.append({"epoch": epoch + 1, "train_loss": total / len(tx), "val_loss": v})
        progress(curve[-1])

    def residual(a: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(a)).numpy()

    def pca_residual(a: np.ndarray) -> np.ndarray:
        change = recent_change(a)
        flat = change.reshape(len(a), -1)
        rebuilt = pca.inverse_transform(pca.transform(flat))
        return ((rebuilt - flat) ** 2).reshape(change.shape).mean(1)

    def forest_features(a: np.ndarray) -> np.ndarray:
        change = recent_change(a)
        return np.concatenate([change.mean(1), np.abs(change).max(1)], 1)

    pca = PCA(16, random_state=0).fit(recent_change(x).reshape(len(x), -1))
    forest = IsolationForest(n_estimators=200, max_samples=2048, random_state=0).fit(
        forest_features(x)
    )
    methods = {
        "autoencoder": residual,
        "pca": pca_residual,
        "zscore": lambda a: recent_change(a).mean(1) ** 2,
        # one score for the whole robot, so it cannot name the channel
        "isolation_forest": lambda a: -forest.score_samples(forest_features(a))[:, None],
    }
    usable = ~test.broken
    is_fault = test.fault >= 0
    report = {}
    for name, fn in methods.items():
        rv = fn(xv)
        scale = np.quantile(rv, 0.99, 0) + 1e-9
        seen = [cv, test.complete] if rv.shape[1] > 1 else [1, 1]
        threshold = float(np.quantile((rv / scale * seen[0]).max(1), 1 - FALSE_ALARM_TARGET))
        score = (fn(test.x) / scale * seen[1]).max(1)
        report[name] = anomaly_metrics(score[usable], is_fault[usable], threshold)
        report[name]["recall_by_fault"] = {
            # a small fleet may not contain every fault
            k: float((score[test.fault == i] > threshold).mean())
            if (test.fault == i).any()
            else None
            for i, k in enumerate(FAULT_KEYS)
        }
        report[name]["alarms_on_broken_sensors"] = float(
            (score[test.broken & ~is_fault] > threshold).mean()
        )
        if name == "autoencoder":
            keep = {"channel_scale": scale.tolist(), "threshold": threshold}
    return {
        "model": model,
        "curve": curve,
        "report": report,
        **keep,
        "test_windows": int(usable.sum()),
        "test_fault_windows": int((is_fault & usable).sum()),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": time.time() - t0,
    }


def score_anomaly_history(blob: bytes, meta: dict, h: ds.History, stride: int = 5) -> dict:
    """The served anomaly model on another fleet, including fault types it was never tuned on."""
    import onnxruntime as ort

    signals = ds.Normaliser.from_json(meta["normaliser"]).signals(ds.cleaned(h))
    w = anomaly_windows(signals, h, np.arange(len(signals)), stride)
    session = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    (residual,) = session.run(None, {"window": w.x})
    score = relative_residual(residual, w.complete, meta).max(1)
    ok = ~w.broken
    out = anomaly_metrics(score[ok], w.fault[ok] >= 0, 1.0)
    out["recall_by_fault"] = {
        k: float((score[w.fault == i] > 1).mean()) if (w.fault == i).any() else None
        for i, k in enumerate(FAULT_KEYS)
    }
    return out
