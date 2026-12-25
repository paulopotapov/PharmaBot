"""Measurements for the acceptance gates: near-failure bias, coverage and their uncertainty.

Windows of the same robot are not independent, and robots differ more than windows do. Every
interval here therefore comes from resampling whole robots. Two models are compared on the same
resampled robots (a paired bootstrap), so a difference is judged with the robots they share.

Terms used in every report:

* error = predicted minus true hours, so a positive error promises more life than there is
* final 72 hours: windows of a part that fails less than 72 operating hours later
* last 30 days: windows of a part that fails before the 720 h cap
* interval score (Winkler): width plus 2/alpha times the distance to a missed value, lower is
  better; narrow intervals that miss and wide ones that never miss both score badly
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pharmabot_features.outputs import CRITICAL_RISK, INTERVAL_COVERAGE, Prognosis, interpret
from pharmabot_sim.spec import COMPONENT_KEYS, N_COMPONENTS, RUL_CAP_H
from sklearn.metrics import average_precision_score

from .combine import run
from .dataset import (
    History,
    Labels,
    Normaliser,
    Split,
    features,
    gather,
    labels,
    windows,
)
from .evaluate import alarm_table, expected_calibration_error

NEAR_H = 72.0
RANGES = {"0-72h": (0, 72), "72-168h": (72, 168), "168-336h": (168, 336), "336-720h": (336, 720)}
ALPHA = 1 - INTERVAL_COVERAGE
OVERESTIMATE_H = 48.0  # promises two more days than a part in its last three days has
LONG_FORECAST_H = 168.0  # a part in its last three days shown as good for more than a week
PERCENTILES = (5, 25, 50, 75, 90, 95, 99)


@dataclass
class Scored:
    """The answers of one model on one fleet. Rows are windows, columns are components."""

    p: Prognosis
    y: Labels
    robot: np.ndarray
    hour: np.ndarray
    tables: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    leads: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.names, self.index = np.unique(self.robot, return_inverse=True)
        self.tables = self._tables()

    @property
    def error(self) -> np.ndarray:
        return self.p.rul - self.y.rul_h

    @property
    def last30d(self) -> np.ndarray:
        return self.y.known & (self.y.rul_h < RUL_CAP_H)

    @property
    def final72h(self) -> np.ndarray:
        return self.y.known & (self.y.rul_h < NEAR_H)

    def interval_score(self) -> np.ndarray:
        low, high, y = self.p.low, self.p.high, self.y.rul_h
        miss = np.maximum(low - y, 0) + np.maximum(y - high, 0)
        return (high - low) + 2 / ALPHA * miss

    def by_robot(self, value: np.ndarray, where: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sum of `value` and number of windows per robot and component."""
        n = len(self.names)
        total = np.stack(
            [np.bincount(self.index, (value * where)[:, c], n) for c in range(N_COMPONENTS)], 1
        )
        count = np.stack([np.bincount(self.index, where[:, c], n) for c in range(N_COMPONENTS)], 1)
        return total, count

    def _tables(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Everything that is a mean over windows, kept as sums per robot and component."""
        near, final = self.last30d, self.final72h
        inside = (self.y.rul_h >= self.p.low) & (self.y.rul_h <= self.p.high)
        width, score = self.p.high - self.p.low, self.interval_score()
        out = {
            "mae_h": self.by_robot(np.abs(self.error), self.y.known),
            "mae_last30d_h": self.by_robot(np.abs(self.error), near),
            "bias_last30d_h": self.by_robot(self.error, near),
            "bias_final72h_h": self.by_robot(self.error, final),
            "overestimate_rate": self.by_robot(self.error > OVERESTIMATE_H, final),
            "long_forecast_rate": self.by_robot(self.p.rul > LONG_FORECAST_H, final),
            "coverage_all": self.by_robot(inside, self.y.known),
            "width_all_h": self.by_robot(width, self.y.known),
            "interval_score_all_h": self.by_robot(score, self.y.known),
            "coverage_last30d": self.by_robot(inside, near),
            "width_last30d_h": self.by_robot(width, near),
            "interval_score_last30d_h": self.by_robot(score, near),
        }
        for name, (a, b) in RANGES.items():
            part = near & (self.y.rul_h >= a) & (self.y.rul_h < b)
            out[f"bias_{name}_h"] = self.by_robot(self.error, part)
            out[f"coverage_{name}"] = self.by_robot(inside, part)
            out[f"width_{name}_h"] = self.by_robot(width, part)
        # the same bias seen from the forecast: of all parts told "less than 72 h", how wrong?
        told = self.y.known & (self.p.rul < NEAR_H)
        out["bias_when_told_under_72h_h"] = self.by_robot(self.error, told)
        t = alarm_table(self.p.risk, self.y, self.robot, self.hour)
        out["warned_a_day_ahead"] = (t["warned"], t["failures"])
        # The robot's months are split evenly, so that all components together give the rate of the
        # robot. The value of a single component is therefore eight times its own rate.
        share = np.repeat(t["months"][:, None], N_COMPONENTS, 1) / N_COMPONENTS
        out["false_alarms_per_robot_month"] = (t["false"], share)
        self.leads = t["leads"]
        return out


def score(blob: bytes, meta: dict, h: History, stride: int = 24) -> Scored:
    """A model on a fleet it has never seen, computed exactly as it is served."""
    x = features(h, Normaliser.from_json(meta["normaliser"]))
    s = windows(h, np.arange(len(x)), stride)
    parts = [
        run(blob, gather(x, Split(s.robot[i : i + 8192], s.hour[i : i + 8192])))
        for i in range(0, len(s.hour), 8192)
    ]
    p = interpret(*(np.concatenate(k) for k in zip(*parts, strict=True)), meta)
    return Scored(p, labels(h, s), s.robot, s.hour)


# --- point values ------------------------------------------------------------------------------
def ratio(table: tuple[np.ndarray, np.ndarray], weight: np.ndarray, per_component: bool):
    """Weighted mean from per-robot sums. `weight` is (resamples, robots)."""
    total, count = (weight @ t for t in table)
    if not per_component:
        total, count = total.sum(-1), count.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count


def failures_per_component(s: Scored) -> dict[str, int]:
    """Distinct lives that ended in a failure inside the evaluated windows."""
    out = {}
    for c, name in enumerate(COMPONENT_KEYS):
        near = s.last30d[:, c]
        end = (s.hour + s.y.rul_h[:, c])[near].round().astype(np.int64)
        out[name] = len({(r, e) for r, e in zip(s.index[near], end, strict=True)})
    return out


def error_percentiles(s: Scored) -> dict:
    """Signed errors in the final 72 hours, overall and by component."""
    e, final = s.error, s.final72h
    rows = {"all": e[final]} | {k: e[:, c][final[:, c]] for c, k in enumerate(COMPONENT_KEYS)}
    return {
        k: {f"p{q:02d}": float(np.percentile(v, q)) for q in PERCENTILES} | {"windows": len(v)}
        for k, v in rows.items()
        if len(v)
    }


def summary(s: Scored) -> dict:
    """Every reported number of one model on one fleet, without uncertainty."""
    one = np.ones((1, len(s.names)))
    overall = {k: float(ratio(t, one, False)[0]) for k, t in s.tables.items()}
    parts = {
        k: dict(zip(COMPONENT_KEYS, ratio(t, one, True)[0].tolist(), strict=True))
        for k, t in s.tables.items()
    }
    risk, fails = s.p.risk[s.y.known_risk], s.y.fails[s.y.known_risk]
    flagged = risk >= CRITICAL_RISK
    hit = float((flagged & (fails == 1)).sum())
    precision, recall = hit / max(int(flagged.sum()), 1), hit / max(int(fails.sum()), 1)
    near, final = s.last30d, s.final72h
    return {
        "windows": int(s.y.known.sum()),
        "windows_last30d": int(near.sum()),
        "windows_final72h": int(final.sum()),
        "robots": len(s.names),
        "failures": failures_per_component(s),
        **overall,
        "rmse_last30d_h": float(np.sqrt((s.error[near] ** 2).mean())),
        "median_ae_last30d_h": float(np.median(np.abs(s.error[near]))),
        "risk_pr_auc": float(average_precision_score(fails, risk)),
        "risk_precision": precision,
        "risk_recall": recall,
        "risk_f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "brier": float(((risk - fails) ** 2).mean()),
        "calibration_error": expected_calibration_error(risk, fails),
        "median_warning_h": float(np.median(s.leads)) if s.leads else 0.0,
        "error_percentiles_final72h": error_percentiles(s),
        "per_component": parts,
    }


# --- uncertainty over robots -------------------------------------------------------------------
def resamples(robots: int, times: int, seed: int) -> np.ndarray:
    """How often each robot is drawn, one row per resampled fleet."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(robots, np.full(robots, 1 / robots), times).astype(np.float64)


def bootstrap_pr_auc(s: Scored, weight: np.ndarray, bins: int = 4000) -> np.ndarray:
    """PR-AUC of every resampled fleet. Risks are first put into bins that hold equally many
    failures, which changes the result by less than 0.001 and makes it a matrix product."""
    known = s.y.known_risk
    risk, fails = s.p.risk[known], s.y.fails[known] == 1
    robot = np.broadcast_to(s.index[:, None], known.shape)[known]
    edges = np.unique(np.quantile(risk[fails], np.linspace(0, 1, bins + 1)))
    # bin 0 holds the highest risks
    which = len(edges) - np.searchsorted(edges, risk, side="right")
    shape = (len(s.names), len(edges) + 1)
    flat = robot * shape[1] + which
    # as floats, because the product of whole numbers is twenty times slower
    every, hits = (
        np.bincount(k, minlength=shape[0] * shape[1]).reshape(shape).astype(np.float64)
        for k in (flat, flat[fails])
    )
    shown, found = np.cumsum(weight @ every, 1), np.cumsum(weight @ hits, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(shown > 0, found / shown, 0)
        recall = found / found[:, -1:]
    return (np.diff(recall, axis=1, prepend=0) * precision).sum(1)


HEADLINE = (
    "mae_last30d_h",
    "bias_final72h_h",
    "overestimate_rate",
    "long_forecast_rate",
    "coverage_last30d",
    "width_last30d_h",
    "interval_score_last30d_h",
    "interval_score_all_h",
    "warned_a_day_ahead",
    "false_alarms_per_robot_month",
)


def distributions(s: Scored, weight: np.ndarray, pr_auc: bool = True) -> dict[str, np.ndarray]:
    """Bootstrap values of the headline metrics, overall and by component."""
    out: dict[str, np.ndarray] = {}
    for k in (*HEADLINE, *[f"coverage_{r}" for r in RANGES], *[f"bias_{r}_h" for r in RANGES]):
        out[k] = ratio(s.tables[k], weight, False)
        parts = ratio(s.tables[k], weight, True)
        out |= {f"{k}/{c}": parts[:, i] for i, c in enumerate(COMPONENT_KEYS)}
    if pr_auc:
        out["risk_pr_auc"] = bootstrap_pr_auc(s, weight)
    return out


def interval(values: np.ndarray, level: float = 0.95) -> list[float]:
    tail = (1 - level) / 2
    return [float(np.nanquantile(values, tail)), float(np.nanquantile(values, 1 - tail))]


def confidence(d: dict[str, np.ndarray], level: float = 0.95) -> dict[str, list[float]]:
    return {k: interval(v, level) for k, v in d.items()}


def paired(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray], level: float = 0.95
) -> dict[str, dict]:
    """Difference a - b on the same resampled robots."""
    out = {}
    for k in a.keys() & b.keys():
        gap = a[k] - b[k]
        low, high = interval(gap, level)
        out[k] = {
            "difference": float(np.nanmean(gap)),
            "interval": [low, high],
            "meaningful": bool(low > 0 or high < 0),
        }
    return dict(sorted(out.items()))
