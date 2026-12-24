"""Turns the raw forecast of a model into the life and the range that people see.

Both are read from one table per component, fitted on calibration robots that no weight was
trained on. For raw forecasts every 20 hours it holds the life to show and the two ends of the
80% range; values in between are interpolated.

*Life.* Among parts that look alike, those that fail first are the ones an average overestimates.
A forecast that is right on average is therefore too optimistic shortly before a failure, and no
better average can change that. It has to lean to the careful side, and the least costly way
follows from the task itself. Minimising the absolute error under the condition that the mean
error in the final 72 hours is zero gives a quantile of the true lives behind the same forecast,

    level = (1 - s * chance that such a part is in its final 72 hours) / 2

with one number s per component. Where no failure is near, that chance is zero and the forecast
is the plain median.

*Range.* The 10% and 90% quantiles of the true lives behind the same raw forecast, with the
finite-sample correction of conformal prediction. Only parts that fail within 30 days count,
because healthy parts at the 720 h cap would hide errors on worn ones. Where more than one in ten
parts with this forecast outlive the cap, the range reaches up to it and the lower end is the 20%
quantile.
"""

from __future__ import annotations

import numpy as np
from pharmabot_features.outputs import INTERVAL_COVERAGE
from pharmabot_sim.spec import N_COMPONENTS, RUL_CAP_H

from .dataset import Labels

KNOTS = np.linspace(0, RUL_CAP_H, 37)  # raw forecast, every 20 h
WIDTH = 20.0  # a knot looks at forecasts this close to it ...
LEAST = 400  # ... and at no fewer windows than this
NEAR_H = 72.0
HEALTHY = 0.2  # weight of parts that outlive the cap: they are three times as many as the others
SOON = 1.5  # extra weight of parts close to failure, as in training
# the range leaves out one part in ten above its upper end. Where more than that outlive the cap,
# the upper end can only be the cap itself
OPEN_END = (1 - INTERVAL_COVERAGE) / 2


def neighbours(p: np.ndarray) -> list[np.ndarray]:
    """For every knot, the windows whose forecast is close to it."""
    order = np.argsort(p, kind="stable")
    ranked, out = p[order], []
    for knot in KNOTS:
        a, b = np.searchsorted(ranked, [knot - WIDTH, knot + WIDTH])
        if b - a < LEAST:
            a = int(np.clip(np.searchsorted(ranked, knot) - LEAST // 2, 0, max(len(p) - LEAST, 0)))
            b = a + LEAST
        out.append(order[a:b])
    return out


def rising(values: np.ndarray) -> np.ndarray:
    """More raw life never means less life."""
    return np.clip(np.maximum.accumulate(values), 0, RUL_CAP_H)


def careful_life(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Life to show for every knot, for the raw forecasts and true lives of one component."""
    weight = np.where(y < RUL_CAP_H, 1.0, HEALTHY) * (1 + SOON * np.exp(-y / 120))
    final, off = y < NEAR_H, y - p
    ranked, chance = [], []
    for n in neighbours(p):
        n = n[np.argsort(off[n], kind="stable")]
        ranked.append((off[n], np.cumsum(weight[n]) / weight[n].sum()))
        chance.append(np.average(final[n], weights=weight[n]))
    chance = np.array(chance)

    def life(s: float) -> np.ndarray:
        level = (1 - s * chance) / 2
        shift = [o[np.searchsorted(w, q)] for (o, w), q in zip(ranked, level, strict=True)]
        return rising(KNOTS + shift)

    def bias(s: float) -> float:
        return float((np.interp(p[final], KNOTS, life(s)) - y[final]).mean())

    low, high = 0.0, 1.0
    if not final.any() or bias(low) <= 0:
        return life(low)
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if bias(middle) > 0 else (low, middle)
    return life(high)


def quantile(sample: np.ndarray, level: float) -> float:
    """Conformal quantile: a little more careful than the plain one, for finite samples."""
    n = len(sample)
    if level < 0.5:
        return -quantile(-sample, 1 - level)
    return float(np.quantile(sample, min(np.ceil((n + 1) * level) / n, 1.0), method="higher"))


def honest_range(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper end for every knot."""
    miss, failing = 1 - INTERVAL_COVERAGE, y < RUL_CAP_H
    healthy = np.array([1 - failing[n].mean() for n in neighbours(p)])
    off = (y - p)[failing]
    low, high = np.empty(len(KNOTS)), np.empty(len(KNOTS))
    for i, n in enumerate(neighbours(p[failing])):
        is_open = healthy[i] > OPEN_END
        low[i] = KNOTS[i] + quantile(off[n], miss if is_open else miss / 2)
        high[i] = RUL_CAP_H if is_open else KNOTS[i] + quantile(off[n], 1 - miss / 2)
    return rising(low), rising(high)


def fit_life_table(raw_h: np.ndarray, y: Labels) -> dict:
    """`raw_h` are the forecasts of the model in hours, (window, component)."""
    rows = []
    for c in range(N_COMPONENTS):
        k = y.known[:, c]
        p, true = raw_h[k, c].astype(np.float64), y.rul_h[k, c].astype(np.float64)
        life, (low, high) = careful_life(p, true), honest_range(p, true)
        rows.append((life, np.minimum(low, life), np.maximum(high, life)))
    life, low, high = (np.stack(v).round(1).tolist() for v in zip(*rows, strict=True))
    return {
        "raw_h": KNOTS.tolist(),
        "life_h": life,
        "low_h": low,
        "high_h": high,
        "coverage": INTERVAL_COVERAGE,
    }
