"""Metrics shared by neural models and baselines, always computed on unseen robots."""

from __future__ import annotations

import numpy as np
from pharmabot_sim.spec import COMPONENT_KEYS, RUL_CAP_H
from sklearn.metrics import average_precision_score, roc_auc_score

INTERVAL_COVERAGE = 0.8
INTERVAL_BINS = 8


def prognosis_metrics(
    rul_pred: np.ndarray, risk: np.ndarray, rul_true: np.ndarray, fails: np.ndarray
) -> dict:
    """`rul_*` in hours, `risk` a probability or any monotonic score."""
    err = np.abs(rul_pred - rul_true)
    near = rul_true < RUL_CAP_H
    return {
        "mae_h": float(err.mean()),
        "mae_last30d_h": float(err[near].mean()),
        "rmse_last30d_h": float(np.sqrt((err[near] ** 2).mean())),
        "risk_pr_auc": float(average_precision_score(fails.ravel(), risk.ravel())),
        "risk_roc_auc": float(roc_auc_score(fails.ravel(), risk.ravel())),
        "per_component_mae_last30d_h": {
            k: float(err[:, i][near[:, i]].mean()) for i, k in enumerate(COMPONENT_KEYS)
        },
    }


def fit_intervals(rul_pred: np.ndarray, rul_true: np.ndarray) -> dict:
    """Error quantiles by predicted value on validation robots (split-conformal style)."""
    edges = np.linspace(0, RUL_CAP_H, INTERVAL_BINS + 1)
    tail = (1 - INTERVAL_COVERAGE) / 2
    low, high = [], []
    residual = (rul_true - rul_pred).ravel()
    which = np.clip(np.digitize(rul_pred.ravel(), edges) - 1, 0, INTERVAL_BINS - 1)
    for b in range(INTERVAL_BINS):
        r = residual[which == b]
        low.append(float(np.quantile(r, tail)) if len(r) > 20 else -RUL_CAP_H / 4)
        high.append(float(np.quantile(r, 1 - tail)) if len(r) > 20 else RUL_CAP_H / 4)
    return {"edges": edges.tolist(), "low": low, "high": high, "coverage": INTERVAL_COVERAGE}


def apply_intervals(rul: np.ndarray, iv: dict) -> tuple[np.ndarray, np.ndarray]:
    b = np.clip(np.digitize(rul, iv["edges"]) - 1, 0, len(iv["low"]) - 1)
    low = np.clip(rul + np.asarray(iv["low"])[b], 0, RUL_CAP_H)
    high = np.clip(rul + np.asarray(iv["high"])[b], 0, RUL_CAP_H)
    return low, high


def anomaly_metrics(score: np.ndarray, is_fault: np.ndarray, threshold: float) -> dict:
    flagged = score > threshold
    return {
        "roc_auc": float(roc_auc_score(is_fault, score)),
        "pr_auc": float(average_precision_score(is_fault, score)),
        "recall": float(flagged[is_fault].mean()),
        "false_alarm_rate": float(flagged[~is_fault].mean()),
    }
