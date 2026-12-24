"""Metrics shared by every model, always computed on robots the model has never seen."""

from __future__ import annotations

import numpy as np
from pharmabot_features.outputs import (
    CRITICAL_RISK,
    INTERVAL_COVERAGE,
    INTERVAL_EDGES,
    Prognosis,
    logit,
)
from pharmabot_sim.spec import COMPONENT_KEYS, N_COMPONENTS, RUL_CAP_H
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .dataset import Labels

MIN_CALIBRATION_WINDOWS = 40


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


def fit_intervals(rul_pred: np.ndarray, y: Labels) -> dict:
    """Error quantiles on validation robots, by component and predicted value.

    Most parts are healthy, so quantiles over all windows describe healthy parts and are far too
    narrow for worn ones. The lower and upper bound therefore also have to hold for the windows
    that end in a failure within the cap.
    """
    tail = (1 - INTERVAL_COVERAGE) / 2
    residual = np.where(y.known, y.rul_h - rul_pred, np.nan)
    near = y.known & (y.rul_h < RUL_CAP_H)
    which = np.clip(np.digitize(rul_pred, INTERVAL_EDGES) - 1, 0, len(INTERVAL_EDGES) - 2)
    low, high = np.zeros((N_COMPONENTS, len(INTERVAL_EDGES) - 1)), None
    high = low.copy()
    for b in range(low.shape[1]):
        for c in range(N_COMPONENTS):
            groups = []
            for keep in (y.known, near):
                r = residual[:, c][(which[:, c] == b) & keep[:, c]]
                if len(r) < MIN_CALIBRATION_WINDOWS:  # too few for this part, use all parts
                    r = residual[(which == b) & keep]
                if len(r):
                    groups.append((np.quantile(r, tail), np.quantile(r, 1 - tail)))
            low[c, b] = min((g[0] for g in groups), default=-RUL_CAP_H / 4)
            high[c, b] = max((g[1] for g in groups), default=RUL_CAP_H / 4)
    return {
        "edges": INTERVAL_EDGES.tolist(),
        "low": low.round(2).tolist(),
        "high": high.round(2).tolist(),
        "coverage": INTERVAL_COVERAGE,
    }


def fit_calibration(risk: np.ndarray, y: Labels) -> dict:
    """Platt scaling on validation robots, so that 30% means 30 out of 100."""
    z, f = logit(risk[y.known_risk]), y.fails[y.known_risk]
    m = LogisticRegression(alpha=1e-6).fit(z[:, None], f)
    return {"slope": float(m.coef_[0, 0]), "intercept": float(m.intercept_[0])}


def alarm_metrics(risk: np.ndarray, y: Labels, robot: np.ndarray, hour: np.ndarray) -> dict:
    """What a maintenance team would live with, if every critical alarm was acted upon.

    Windows must be sorted by robot and evenly spaced. An alarm starts when the risk crosses the
    critical limit. It is false when the part then lives longer than twice the horizon.
    """
    leads, misses, false, months = [], 0, 0, 0.0
    step = int(np.median(np.diff(hour)[np.diff(hour) > 0]))
    for r in np.unique(robot):
        m = robot == r
        months += m.sum() * step / 720
        for c in range(N_COMPONENTS):
            k, rul, on = y.known[m, c], y.rul_h[m, c], risk[m, c] >= CRITICAL_RISK
            starts = on & ~np.concatenate([[False], on[:-1]])
            false += int((starts & k & (rul > 336)).sum())
            # one life per failure: windows of the same life share hour + rul
            end = (hour[m] + rul)[k & (rul < RUL_CAP_H)].round().astype(int)
            rul_c, on_c = rul[k & (rul < RUL_CAP_H)], on[k & (rul < RUL_CAP_H)]
            for e in np.unique(end):
                life = end == e
                if rul_c[life].min() > 2 * step:
                    continue  # the history stops before the failure
                warned = rul_c[life][on_c[life]]
                if len(warned) and warned.max() >= 24:
                    leads.append(float(warned.max()))
                else:
                    misses += 1
    n = len(leads) + misses
    return {
        "failures": n,
        "warned_a_day_ahead": len(leads) / max(n, 1),
        "median_lead_h": float(np.median(leads)) if leads else 0.0,
        "false_alarms_per_robot_month": false / max(months, 1e-9),
    }


def anomaly_metrics(score: np.ndarray, is_fault: np.ndarray, threshold: float) -> dict:
    flagged = score > threshold
    return {
        "roc_auc": float(roc_auc_score(is_fault, score)),
        "pr_auc": float(average_precision_score(is_fault, score)),
        "recall": float(flagged[is_fault].mean()),
        "false_alarm_rate": float(flagged[~is_fault].mean()),
    }
