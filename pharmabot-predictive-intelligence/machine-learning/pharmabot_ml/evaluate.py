"""Metrics shared by every model, always computed on robots the model has never seen."""

from __future__ import annotations

import numpy as np
from pharmabot_features.outputs import CRITICAL_RISK, Prognosis, logit
from pharmabot_sim.spec import COMPONENT_KEYS, N_COMPONENTS, RUL_CAP_H
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .dataset import Labels


def expected_calibration_error(risk: np.ndarray, fails: np.ndarray, bins: int = 10) -> float:
    which = np.clip((risk * bins).astype(int), 0, bins - 1)
    gaps = [
        abs(risk[which == b].mean() - fails[which == b].mean()) * (which == b).mean()
        for b in range(bins)
        if (which == b).any()
    ]
    return float(sum(gaps))


def reliability(risk: np.ndarray, fails: np.ndarray, bins: int = 10) -> list[list[float]]:
    """[mean predicted risk, observed failure rate, windows] per occupied bin."""
    which = np.clip((risk * bins).astype(int), 0, bins - 1)
    return [
        [
            round(float(risk[which == b].mean()), 4),
            round(float(fails[which == b].mean()), 4),
            int((which == b).sum()),
        ]
        for b in range(bins)
        if (which == b).any()
    ]


def prognosis_metrics(p: Prognosis, y: Labels) -> dict:
    """Regression metrics use windows whose life is known; risk metrics those whose outcome
    within the horizon is known. `last30d` keeps only parts that fail within the cap, which is
    where an error matters."""
    err = p.rul - y.rul_h
    near = y.known & (y.rul_h < RUL_CAP_H)
    risk, fails = p.risk[y.known_risk], y.fails[y.known_risk]
    inside = (y.rul_h >= p.low) & (y.rul_h <= p.high)
    flagged = risk >= CRITICAL_RISK
    hit = float((flagged & (fails == 1)).sum())
    precision, recall = hit / max(int(flagged.sum()), 1), hit / max(int(fails.sum()), 1)
    soon = near & (y.rul_h < 72)
    return {
        "mae_h": float(np.abs(err[y.known]).mean()),
        "mae_last30d_h": float(np.abs(err[near]).mean()),
        "rmse_last30d_h": float(np.sqrt((err[near] ** 2).mean())),
        "median_ae_last30d_h": float(np.median(np.abs(err[near]))),
        "bias_last72h_h": float(err[soon].mean()) if soon.any() else 0.0,
        "risk_pr_auc": float(average_precision_score(fails, risk)),
        "risk_roc_auc": float(roc_auc_score(fails, risk)),
        "risk_precision": precision,
        "risk_recall": recall,
        "risk_f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "brier": float(((risk - fails) ** 2).mean()),
        "calibration_error": expected_calibration_error(risk, fails),
        "interval_coverage": float(inside[y.known].mean()),
        "interval_coverage_last30d": float(inside[near].mean()),
        "interval_width_last30d_h": float((p.high - p.low)[near].mean()),
        "per_component_mae_last30d_h": {
            k: float(np.abs(err[:, i][near[:, i]]).mean()) for i, k in enumerate(COMPONENT_KEYS)
        },
        "per_component_coverage_last30d": {
            k: float(inside[:, i][near[:, i]].mean()) for i, k in enumerate(COMPONENT_KEYS)
        },
    }


def fit_calibration(risk: np.ndarray, y: Labels) -> dict:
    """Platt scaling on calibration robots, so that 30% means 30 out of 100."""
    z, f = logit(risk[y.known_risk]), y.fails[y.known_risk]
    m = LogisticRegression(alpha=1e-6).fit(z[:, None], f)
    return {"slope": float(m.coef_[0, 0]), "intercept": float(m.intercept_[0])}


def alarm_table(risk: np.ndarray, y: Labels, robot: np.ndarray, hour: np.ndarray) -> dict:
    """What a maintenance team would live with, per robot and component, if every critical alarm
    was acted upon.

    Windows must be sorted by robot and hour, and evenly spaced. An alarm starts when the risk
    crosses the critical limit. It is false when the part then lives longer than twice the
    horizon. A failure counts as announced when an alarm was on at least 24 hours before it.
    """
    step = int(np.median(np.diff(hour)[np.diff(hour) > 0]))
    names, index = np.unique(robot, return_inverse=True)
    shape, on = (len(names), N_COMPONENTS), risk >= CRITICAL_RISK
    first = np.concatenate([[True], index[1:] != index[:-1]])
    before = np.concatenate([on[:1], on[:-1]]) & ~first[:, None]
    false = np.zeros(shape)
    w, c = np.nonzero(on & ~before & y.known & (y.rul_h > 336))
    np.add.at(false, (index[w], c), 1)

    # one life per failure: windows of the same life share hour + remaining life
    w, c = np.nonzero(y.known & (y.rul_h < RUL_CAP_H))
    rul, end = y.rul_h[w, c], (hour[w] + y.rul_h[w, c]).round().astype(np.int64)
    lives, life = np.unique(np.stack([index[w], c, end]), axis=1, return_inverse=True)
    last, lead = np.full(lives.shape[1], np.inf), np.full(lives.shape[1], -np.inf)
    np.minimum.at(last, life, rul)
    np.maximum.at(lead, life, np.where(on[w, c], rul, -np.inf))
    seen = last <= 2 * step  # otherwise the history stops before the failure
    announced = seen & (lead >= 24)
    failures, warned = np.zeros(shape), np.zeros(shape)
    np.add.at(failures, tuple(lives[:2, seen]), 1)
    np.add.at(warned, tuple(lives[:2, announced]), 1)
    months = np.bincount(index) * step / 720
    return {"warned": warned, "failures": failures, "false": false, "months": months,
            "leads": lead[announced].tolist()}  # fmt: skip


def alarm_metrics(risk: np.ndarray, y: Labels, robot: np.ndarray, hour: np.ndarray) -> dict:
    t = alarm_table(risk, y, robot, hour)
    n = int(t["failures"].sum())
    return {
        "failures": n,
        "warned_a_day_ahead": float(t["warned"].sum()) / max(n, 1),
        "median_lead_h": float(np.median(t["leads"])) if t["leads"] else 0.0,
        "false_alarms_per_robot_month": float(t["false"].sum() / max(t["months"].sum(), 1e-9)),
    }


def anomaly_metrics(score: np.ndarray, is_fault: np.ndarray, threshold: float) -> dict:
    flagged = score > threshold
    return {
        "roc_auc": float(roc_auc_score(is_fault, score)),
        "pr_auc": float(average_precision_score(is_fault, score)),
        "recall": float(flagged[is_fault].mean()),
        "false_alarm_rate": float(flagged[~is_fault].mean()),
    }
