"""Training entry points, used by the CLI (`python -m pharmabot_ml.cli`) and the trainer service."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import torch
from pharmabot_sim.spec import FAULT_KEYS, N_CHANNELS, N_COMPONENTS, RUL_CAP_H, WINDOW
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn

from . import dataset as ds
from .combine import run, trees_to_onnx
from .evaluate import anomaly_metrics, apply_intervals, fit_intervals, prognosis_metrics
from .models import PROGNOSIS_MODELS, Autoencoder

Progress = Callable[[dict], None]


@dataclass
class TrainConfig:
    model: str = "lstm"
    robots: int = 240
    hours: int = 6000
    stride: int = 8
    epochs: int = 20
    batch_size: int = 512
    learning_rate: float = 2e-3
    physics_weight: float = 0.3
    seed: int = 0


class Data:
    """Everything derived from one simulated fleet. The same config gives the same split."""

    def __init__(self, robots: int, hours: int, stride: int):
        self.h = ds.simulate(robots, hours, seed=1234)
        self.train_r, self.val_r, self.test_r = ds.split_robots(robots)
        self.norm = ds.Normaliser.fit(self.h, self.train_r)
        self.x = self.norm.features(self.h.channels, self.h.age_h)
        self.train = ds.windows(self.h, self.train_r, stride)
        self.val = ds.windows(self.h, self.val_r, stride)
        self.test = ds.windows(self.h, self.test_r, stride)


def predict(model: nn.Module, data: Data, split: ds.Split) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    x = torch.from_numpy(ds.gather(data.x, split))
    with torch.no_grad():
        parts = [model(b) for b in x.split(4096)]
    rul = torch.cat([p[0] for p in parts]).numpy() * RUL_CAP_H
    risk = torch.sigmoid(torch.cat([p[1] for p in parts])).numpy()
    return np.clip(rul, 0, RUL_CAP_H), risk


def jitter(data: Data, stride: int, rng: np.random.Generator) -> ds.Split:
    """Shift every training window by less than one stride, so each epoch sees new windows."""
    s = data.train
    moved = np.minimum(s.hour + rng.integers(0, stride, len(s.hour)), data.h.rul_h.shape[1] - 1)
    ok = data.h.in_service[s.robot, moved]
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
    use_physics = cfg.model == "lstm_physics"
    val_rul, val_fails = ds.labels(data.h, data.val)
    opt = torch.optim.AdamW(model.parameters(), cfg.learning_rate, weight_decay=1e-3)
    steps = cfg.epochs * -(-len(data.train.hour) // cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.learning_rate, total_steps=steps)
    huber, bce = nn.SmoothL1Loss(beta=0.1), nn.BCEWithLogitsLoss()
    curve, best, best_state, t0 = [], np.inf, None, time.time()
    for epoch in range(cfg.epochs):
        model.train()
        train = jitter(data, cfg.stride, rng)
        rul, fails = ds.labels(data.h, train)
        y, r = torch.from_numpy(rul / RUL_CAP_H), torch.from_numpy(fails)
        total, order = 0.0, rng.permutation(len(y))
        for i in range(0, len(order), cfg.batch_size):
            idx = np.sort(order[i : i + cfg.batch_size])
            s = ds.Split(train.robot[idx], train.hour[idx])
            p_rul, p_risk = model(torch.from_numpy(ds.gather(data.x, s)))
            loss = huber(p_rul, y[idx]) + 0.2 * bce(p_risk, r[idx])
            if use_physics:
                before, _ = model(torch.from_numpy(ds.gather(data.x, s, ds.PAIR_GAP)))
                y_before = torch.from_numpy(data.h.rul_h[s.robot, s.hour - ds.PAIR_GAP] / RUL_CAP_H)
                loss = loss + cfg.physics_weight * physics_loss(p_rul, before, y[idx], y_before)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        v_rul, v_risk = predict(model, data, data.val)
        m = prognosis_metrics(v_rul, v_risk, val_rul, val_fails)
        point = {
            "epoch": epoch + 1,
            "train_loss": total / len(y),
            "val_mae_h": m["mae_h"],
            "val_mae_last30d_h": m["mae_last30d_h"],
        }
        curve.append(point)
        progress(point)
        if m["mae_last30d_h"] < best:
            best = m["mae_last30d_h"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    v_rul, v_risk = predict(model, data, data.val)
    intervals = fit_intervals(v_rul, val_rul)
    return {
        "model": model,
        "config": asdict(cfg),
        "curve": curve,
        "intervals": intervals,
        "val": prognosis_metrics(v_rul, v_risk, val_rul, val_fails),
        "test": test_report(*predict(model, data, data.test), data, intervals),
        "train_seconds": time.time() - t0,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def test_report(rul: np.ndarray, risk: np.ndarray, data: Data, intervals: dict | None) -> dict:
    true, fails = ds.labels(data.h, data.test)
    out = prognosis_metrics(rul, risk, true, fails)
    if intervals:
        low, high = apply_intervals(rul, intervals)
        out["interval_coverage"] = float(((true >= low) & (true <= high)).mean())
    pick = np.random.default_rng(0).permutation(np.argwhere(true < RUL_CAP_H))[:400]
    out["scatter"] = [[round(float(true[i, c])), round(float(rul[i, c])), int(c)] for i, c in pick]
    return out


# --- classical baselines ----------------------------------------------------------------------
def _baseline(data: Data, fit_predict: Callable) -> dict:
    """`fit_predict(evaluated_split)` returns (rul, risk); report validation and test alike."""
    v_true, v_fails = ds.labels(data.h, data.val)
    (v_rul, v_risk), (t_rul, t_risk) = fit_predict([data.val, data.test])
    intervals = fit_intervals(v_rul, v_true)
    return {
        "val": prognosis_metrics(v_rul, v_risk, v_true, v_fails),
        "test": test_report(t_rul, t_risk, data, intervals),
        "intervals": intervals,
    }


def score_graph(blob: bytes, data: Data) -> dict:
    """Metrics of a finished ONNX graph, computed exactly as it will be served."""

    def one(split: ds.Split) -> tuple[np.ndarray, np.ndarray]:
        rul, risk = run(blob, ds.gather(data.x, split))
        return np.clip(rul * RUL_CAP_H, 0, RUL_CAP_H), risk

    return _baseline(data, lambda splits: [one(s) for s in splits])


def baseline_age(data: Data) -> dict:
    """Scheduled maintenance: expected remaining life given only the component's age."""
    rul, fails = ds.labels(data.h, data.train)
    edges = np.arange(0, 9000, 100)
    b = np.digitize(data.h.age_h[data.train.robot, data.train.hour], edges)

    def one(split: ds.Split) -> tuple[np.ndarray, np.ndarray]:
        tb = np.digitize(data.h.age_h[split.robot, split.hour], edges)
        p_rul, p_risk = np.empty(tb.shape), np.empty(tb.shape)
        for c in range(N_COMPONENTS):
            for k in np.unique(tb[:, c]):
                near = np.abs(b[:, c] - k)
                m = near <= max(1, near.min())
                at = tb[:, c] == k
                p_rul[at, c], p_risk[at, c] = rul[m, c].mean(), fails[m, c].mean()
        return p_rul, p_risk

    return _baseline(data, lambda splits: [one(s) for s in splits])


def _summaries(data: Data, split: ds.Split) -> np.ndarray:
    return ds.summary_features(ds.gather(data.x, split))


def baseline_ridge(data: Data) -> dict:
    model = Ridge(1.0).fit(_summaries(data, data.train), ds.labels(data.h, data.train)[0])

    def one(split: ds.Split) -> tuple[np.ndarray, np.ndarray]:
        p = np.clip(model.predict(_summaries(data, split)), 0, RUL_CAP_H)
        return p, 1 - p / RUL_CAP_H

    return _baseline(data, lambda splits: [one(s) for s in splits])


def train_gbm(data: Data) -> dict:
    """Gradient boosting on window statistics, exported so that it can be deployed too."""
    x = _summaries(data, data.train)
    rul, fails = ds.labels(data.h, data.train)
    kw = {"max_iter": 200, "learning_rate": 0.08, "random_state": 0}
    reg = [HistGradientBoostingRegressor(**kw).fit(x, rul[:, c]) for c in range(N_COMPONENTS)]
    clf = [HistGradientBoostingClassifier(**kw).fit(x, fails[:, c]) for c in range(N_COMPONENTS)]
    few = ds.Split(data.val.robot[::40], data.val.hour[::40])
    blob = trees_to_onnx(reg, clf, ds.gather(data.x, few))
    return {"onnx": blob, **score_graph(blob, data)}


BASELINES = {"age": baseline_age, "ridge": baseline_ridge}


# --- anomaly detection ------------------------------------------------------------------------
FALSE_ALARM_TARGET = 0.005


def anomaly_windows(data: Data, robots: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows plus fault id. Windows touching a repair or the edge of a fault are left out."""
    x, fault = [], []
    for r in robots:
        for t in range(WINDOW, data.h.channels.shape[1], stride):
            seen = data.h.fault[r, t - WINDOW + 1 : t + 1]
            if not data.h.in_service[r, t - WINDOW + 1 : t + 1].all():
                continue
            if (seen[-Autoencoder.HOURS :] >= 0).all() or (seen < 0).all():
                x.append(data.x[r, t - WINDOW + 1 : t + 1, :N_CHANNELS])
                fault.append(seen[-1])
    return np.stack(x), np.array(fault)


def recent_change(x: np.ndarray) -> np.ndarray:
    """What the autoencoder rebuilds, for the baselines: last hours minus own baseline."""
    n = Autoencoder.HOURS
    return x[:, -n:] - x[:, :-n].mean(1, keepdims=True)


def train_anomaly(
    data: Data, epochs: int = 25, progress: Progress = lambda _: None, seed: int = 0
) -> dict:
    torch.manual_seed(seed)
    t0 = time.time()
    x, f = anomaly_windows(data, data.train_r, 7)
    xv, fv = anomaly_windows(data, data.val_r, 5)
    xt, ft = anomaly_windows(data, data.test_r, 5)
    x, xv = x[f < 0], xv[fv < 0]  # learns normal behaviour only, at every wear level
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
            val = model(torch.from_numpy(xv)).mean().item()
        curve.append({"epoch": epoch + 1, "train_loss": total / len(tx), "val_loss": val})
        progress(curve[-1])

    def residual(a: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(a)).numpy()

    def pca_residual(a: np.ndarray) -> np.ndarray:
        change = recent_change(a)
        flat = change.reshape(len(a), -1)
        rebuilt = pca.inverse_transform(pca.transform(flat))
        return ((rebuilt - flat) ** 2).reshape(change.shape).mean(1)

    pca = PCA(12, random_state=0).fit(recent_change(x).reshape(len(x), -1))
    methods = {
        "autoencoder": residual,
        "pca": pca_residual,
        "zscore": lambda a: recent_change(a).mean(1) ** 2,
    }
    report = {}
    for name, fn in methods.items():
        rv = fn(xv)
        scale = np.quantile(rv, 0.99, 0) + 1e-9
        threshold = float(np.quantile((rv / scale).max(1), 1 - FALSE_ALARM_TARGET))
        score = (fn(xt) / scale).max(1)
        report[name] = anomaly_metrics(score, ft >= 0, threshold)
        report[name]["recall_by_fault"] = {
            # a small fleet may not contain every fault
            k: float((score[ft == i] > threshold).mean()) if (ft == i).any() else None
            for i, k in enumerate(FAULT_KEYS)
        }
        if name == "autoencoder":
            keep = {"channel_scale": scale.tolist(), "threshold": threshold}
    return {
        "model": model,
        "curve": curve,
        "report": report,
        **keep,
        "test_windows": len(ft),
        "test_fault_windows": int((ft >= 0).sum()),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": time.time() - t0,
    }
