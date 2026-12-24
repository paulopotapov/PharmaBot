"""From raw model outputs to the numbers people see: hours, interval, calibrated probability.
Evaluation and serving share this code."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pharmabot_sim.spec import N_COMPONENTS, RUL_CAP_H

INTERVAL_COVERAGE = 0.8
INTERVAL_EDGES = np.array([0, 60, 120, 200, 300, 420, 540, 660, RUL_CAP_H])
CRITICAL_RISK = 0.5
WARNING_RISK = 0.15
WARNING_RUL_H = 336.0


@dataclass
class Prognosis:
    rul: np.ndarray  # hours, at most RUL_CAP_H
    low: np.ndarray
    high: np.ndarray
    risk: np.ndarray  # probability of failing within the risk horizon


def interpret(rul_share: np.ndarray, risk: np.ndarray, meta: dict) -> Prognosis:
    rul = remaining_life(rul_share, meta)
    if table := meta.get("life_table"):
        low, high = (look_up(rul_share, table, end) for end in ("low_h", "high_h"))
    else:
        low, high = apply_intervals(rul, meta["intervals"])
    return Prognosis(
        rul, np.minimum(low, rul), np.maximum(high, rul), calibrate(risk, meta.get("calibration"))
    )


def remaining_life(rul_share: np.ndarray, meta: dict) -> np.ndarray:
    """The hours people see. Models from version 2.0.0 have no table and show the raw answer."""
    if table := meta.get("life_table"):
        return look_up(rul_share, table, "life_h")
    return np.clip(rul_share * RUL_CAP_H, 0, RUL_CAP_H)


def look_up(rul_share: np.ndarray, table: dict, column: str) -> np.ndarray:
    """One value per component, interpolated between the rows of its calibration table."""
    raw = np.clip(np.asarray(rul_share, np.float64) * RUL_CAP_H, 0, RUL_CAP_H)
    values = [np.interp(raw[:, c], table["raw_h"], table[column][c]) for c in range(N_COMPONENTS)]
    return np.stack(values, 1).astype(np.float32)


def apply_intervals(rul: np.ndarray, iv: dict) -> tuple[np.ndarray, np.ndarray]:
    """`iv["low"]` and `iv["high"]` hold one row per component and one column per bin."""
    b = np.clip(np.digitize(rul, iv["edges"]) - 1, 0, len(iv["edges"]) - 2)
    c = np.arange(N_COMPONENTS)
    low, high = np.asarray(iv["low"])[c, b], np.asarray(iv["high"])[c, b]
    return np.clip(rul + low, 0, RUL_CAP_H), np.clip(rul + high, 0, RUL_CAP_H)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrate(risk: np.ndarray, calibration: dict | None) -> np.ndarray:
    if not calibration:
        return risk
    z = calibration["slope"] * logit(risk) + calibration["intercept"]
    return (1 / (1 + np.exp(-z))).astype(np.float32)


def relative_residual(residual: np.ndarray, complete: np.ndarray, meta: dict) -> np.ndarray:
    """Per channel, 1.0 is the alarm threshold. Channels with unknown readings count as 0."""
    return residual / np.asarray(meta["channel_scale"]) / meta["threshold"] * complete
