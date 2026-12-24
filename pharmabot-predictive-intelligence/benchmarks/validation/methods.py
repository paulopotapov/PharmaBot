"""Every correction of the point forecast and every kind of range that the study compares.

All of them are fitted on calibration fleets only. `y` below is the true remaining life, `p` the
forecast, both in hours, with one column per component.

Why a mean error of zero is not enough. A forecast that is right on average *given what it says*
is still too optimistic for parts that are about to fail: among all parts that look alike, those
that fail first are by definition the ones the average overestimates. Bias in the final 72 hours
can therefore only be removed by leaning towards the pessimistic side, and the question is where
to lean, how much, and at what price elsewhere.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from pharmabot_features.outputs import INTERVAL_COVERAGE, INTERVAL_EDGES, look_up
from pharmabot_ml.calibration import fit_life_table
from pharmabot_ml.dataset import Labels
from pharmabot_sim.spec import N_COMPONENTS, RUL_CAP_H
from sklearn.isotonic import IsotonicRegression

NEAR_H = 72.0
KNOTS = np.linspace(0, RUL_CAP_H, 37)  # every 20 h
LEAST = 400  # windows behind every knot
Map = Callable[[np.ndarray], np.ndarray]
ALPHA = 1 - INTERVAL_COVERAGE


# --- corrections of the point forecast ---------------------------------------------------------
def neighbours(p: np.ndarray, width: float = 20.0) -> list[np.ndarray]:
    """For every knot, the windows whose forecast is within `width` hours, at least LEAST."""
    order = np.argsort(p, kind="stable")
    s, out = p[order], []
    for g in KNOTS:
        a, b = np.searchsorted(s, [g - width, g + width])
        if b - a < LEAST:
            middle = int(np.searchsorted(s, g))
            a = max(min(a, middle - LEAST // 2), 0)
            b = min(max(b, a + LEAST), len(s))
            a = max(min(a, b - LEAST), 0)
        out.append(order[a:b])
    return out


def table(values: np.ndarray) -> Map:
    """A forecast per component read from a monotone table: more raw life never means less."""
    v = np.clip(np.maximum.accumulate(values, 1), 0, RUL_CAP_H)
    return lambda p: np.stack([np.interp(p[:, c], KNOTS, v[c]) for c in range(N_COMPONENTS)], 1)


def unchanged(p: np.ndarray, y: Labels) -> Map:
    return lambda q: q


def by_component(fit: Callable[[np.ndarray, np.ndarray], np.ndarray]):
    def make(p: np.ndarray, y: Labels) -> Map:
        rows = []
        for c in range(N_COMPONENTS):
            k = y.known[:, c]
            rows.append(fit(p[k, c].astype(np.float64), y.rul_h[k, c].astype(np.float64)))
        return table(np.stack(rows))

    return make


@by_component
def isotonic_mean(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The average true life of parts with this forecast. The textbook calibration."""
    return IsotonicRegression(out_of_bounds="clip").fit(p, y).predict(KNOTS)


@by_component
def inverse(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Classical calibration: how the forecast responds to the true life, read backwards."""
    near = y < RUL_CAP_H
    seen = IsotonicRegression(out_of_bounds="clip").fit(y[near], p[near]).predict(KNOTS)
    seen = seen + np.arange(len(KNOTS)) * 1e-6  # strictly rising, so it can be read backwards
    return np.interp(KNOTS, seen, KNOTS)


def quantile(level: float):
    @by_component
    def fit(p: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.array([g + np.quantile((y - p)[n], level)
                         for g, n in zip(KNOTS, neighbours(p), strict=True)])  # fmt: skip

    return fit


def lean(kind: str, healthy: float = 1.0, near_weight: float = 0.0, target: float = 0.0):
    """The least damaging correction that removes the bias of the final 72 hours.

    Minimising the error subject to a mean error of `target` for windows with y < 72 h gives, for
    the squared error, the conditional mean minus s * share, and for the absolute error the
    conditional quantile (1 - s * share) / 2. Here `share` is the chance that a part with this
    forecast is in its final 72 hours and s one number per component. Where no part is close to
    failure the share is zero and nothing changes.

    `healthy` is the weight of parts that outlive the 720 h cap. They are the large majority, so
    with weight 1 they pull the forecasts of worn parts up.
    """

    @by_component
    def fit(p: np.ndarray, y: np.ndarray) -> np.ndarray:
        w = np.where(y < RUL_CAP_H, 1.0, healthy) * (1 + near_weight * np.exp(-y / 120))
        near, r, final = neighbours(p), y - p, y < NEAR_H
        share = np.array([np.average(final[n], weights=w[n]) for n in near])
        mean = np.array([np.average(r[n], weights=w[n]) for n in near])
        ranked = []
        for n in near:
            n = n[np.argsort(r[n])]
            ranked.append((r[n], np.cumsum(w[n]) / w[n].sum()))

        def values(s: float) -> np.ndarray:
            if kind == "mean":
                v = KNOTS + mean - s * share
            else:
                level = np.clip((1 - s * share) / 2, 0.02, 0.5)
                v = KNOTS + [q[np.searchsorted(cum, a)]
                             for (q, cum), a in zip(ranked, level, strict=True)]  # fmt: skip
            return np.clip(np.maximum.accumulate(v), 0, RUL_CAP_H)

        def bias(s: float) -> float:
            return float((np.interp(p[final], KNOTS, values(s)) - y[final]).mean())

        low, high = 0.0, 1.0 if kind == "quantile" else 400.0
        if bias(low) <= target:
            return values(low)
        for _ in range(30):
            middle = (low + high) / 2
            low, high = (middle, high) if bias(middle) > target else (low, middle)
        return values(high)

    return fit


def careful_quantile(p: np.ndarray, y: Labels) -> Map:
    """The method of the product, see pharmabot_ml/calibration.py."""
    table = fit_life_table(p, y)
    return lambda q: look_up(q / RUL_CAP_H, table, "life_h")


POINT = {
    "as trained": unchanged,
    "isotonic mean": isotonic_mean,
    "inverse regression": inverse,
    "quantile 0.40": quantile(0.40),
    "quantile 0.30": quantile(0.30),
    "leaning mean": lean("mean"),
    "leaning quantile": lean("quantile"),
    "leaning mean, balanced": lean("mean", healthy=0.3),
    "leaning quantile, balanced": lean("quantile", healthy=0.3),
    "life table": careful_quantile,
}


# --- ranges ------------------------------------------------------------------------------------
@dataclass
class Forecast:
    """What a range method may look at: the forecast, and optionally other model outputs."""

    rul: np.ndarray
    raw: np.ndarray | None = None  # before the correction
    spread: np.ndarray | None = None  # disagreement between members of an average
    low: np.ndarray | None = None  # model quantiles
    high: np.ndarray | None = None

    def take(self, k: np.ndarray) -> Forecast:
        parts = (self.rul, self.raw, self.spread, self.low, self.high)
        return Forecast(*(None if v is None else v[k] for v in parts))


Ranges = Callable[[Forecast], tuple[np.ndarray, np.ndarray]]


def rank(n: int, level: float) -> float:
    """The conformal quantile level for n scores: a little more than nominal, for finite n."""
    return min(np.ceil((n + 1) * level) / n, 1.0)


def clip(f: Forecast, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.clip(np.minimum(low, f.rul), 0, RUL_CAP_H), np.clip(
        np.maximum(high, f.rul), 0, RUL_CAP_H
    )


def failing(y: Labels) -> np.ndarray:
    return y.known & (y.rul_h < RUL_CAP_H)


def split_conformal(f: Forecast, y: Labels) -> Ranges:
    """One width for everything: the plain method."""
    k = failing(y)
    r = np.abs(y.rul_h - f.rul)[k]
    q = np.quantile(r, rank(len(r), INTERVAL_COVERAGE), method="higher")
    return lambda g: clip(g, g.rul - q, g.rul + q)


def component_conformal(f: Forecast, y: Labels) -> Ranges:
    """One lower and one upper distance per component."""
    k, r = failing(y), y.rul_h - f.rul
    low, high = np.empty(N_COMPONENTS), np.empty(N_COMPONENTS)
    for c in range(N_COMPONENTS):
        v = r[k[:, c], c]
        low[c] = -np.quantile(-v, rank(len(v), 1 - ALPHA / 2), method="higher")
        high[c] = np.quantile(v, rank(len(v), 1 - ALPHA / 2), method="higher")
    return lambda g: clip(g, g.rul + low, g.rul + high)


def bins(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(v, edges) - 1, 0, len(edges) - 2)


def forecast_offsets(
    f: Forecast, y: Labels, edges: np.ndarray, both: bool, least: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Error quantiles by component and by what was forecast.

    With `both`, the range must hold for the parts that fail within 30 days and for all parts
    (the rule of version 2). Otherwise only the failing parts count, except that a range whose
    forecast mostly belongs to healthy parts reaches up to the 720 h cap.
    """
    r, which = y.rul_h - f.rul, bins(f.rul, edges)
    near, n = failing(y), len(edges) - 1
    low, high = np.zeros((N_COMPONENTS, n)), np.zeros((N_COMPONENTS, n))
    for c in range(N_COMPONENTS):
        for b in range(n):
            groups = []
            for keep in (near, y.known) if both else (near,):
                v = r[:, c][(which[:, c] == b) & keep[:, c]]
                if len(v) < least:
                    v = r[(which == b) & keep]
                if len(v):
                    tail = rank(len(v), 1 - ALPHA / 2)
                    groups.append((-np.quantile(-v, tail, method="higher"),
                                   np.quantile(v, tail, method="higher")))  # fmt: skip
            low[c, b] = min((g[0] for g in groups), default=-RUL_CAP_H / 4)
            high[c, b] = max((g[1] for g in groups), default=RUL_CAP_H / 4)
    return low, high


def mondrian(both: bool, edges: np.ndarray = INTERVAL_EDGES):
    """Own distances for every component and forecast range (Mondrian conformal)."""

    def fit(f: Forecast, y: Labels) -> Ranges:
        low, high = forecast_offsets(f, y, edges, both)

        def ranges(g: Forecast) -> tuple[np.ndarray, np.ndarray]:
            b, c = bins(g.rul, edges), np.arange(N_COMPONENTS)
            return clip(g, g.rul + low[c, b], g.rul + high[c, b])

        return ranges

    return fit


def scaled(shape, share: float = 0.5, seed: int = 0):
    """Two steps on different robots: the first fits a shape, the second stretches or shrinks it
    per component until it holds for exactly the nominal share of failing parts."""

    def fit(f: Forecast, y: Labels, robot: np.ndarray) -> Ranges:
        names = np.unique(robot)
        first = np.random.default_rng(seed).permutation(names)[: int(share * len(names))]
        a = np.isin(robot, first)
        inner = shape(f.take(a), pick(y, a))
        g, z = f.take(~a), pick(y, ~a)
        low, high = inner(g)
        # how far the shape would have to be stretched to reach the true value
        below = (g.rul - z.rul_h) / np.maximum(g.rul - low, 1.0)
        above = (z.rul_h - g.rul) / np.maximum(high - g.rul, 1.0)
        score, k = np.maximum(below, above), failing(z)
        s = np.array([np.quantile(score[k[:, c], c], rank(k[:, c].sum(), INTERVAL_COVERAGE),
                                  method="higher") for c in range(N_COMPONENTS)])  # fmt: skip

        def ranges(h: Forecast) -> tuple[np.ndarray, np.ndarray]:
            lo, hi = inner(h)
            return clip(h, h.rul - s * np.maximum(h.rul - lo, 1.0),
                        h.rul + s * np.maximum(hi - h.rul, 1.0))  # fmt: skip

        return ranges

    fit.needs_robots = True
    return fit


TRUE_EDGES = np.array([0, 72, 168, 336, RUL_CAP_H])


def label_conditional(edges: np.ndarray = TRUE_EDGES):
    """A value belongs to the range if a part with that true life would have been accepted.

    Holds for every range of the *true* life, which a method that looks only at the forecast cannot
    promise. The accepted values are searched on a grid and the range is their hull.
    """
    grid = np.arange(0, RUL_CAP_H + 1, 8.0)

    def fit(f: Forecast, y: Labels) -> Ranges:
        r, which, near = f.rul - y.rul_h, bins(y.rul_h, edges), failing(y)
        low, high = np.empty((N_COMPONENTS, len(edges) - 1)), None
        high = low.copy()
        for c in range(N_COMPONENTS):
            for b in range(len(edges) - 1):
                v = r[(which[:, c] == b) & near[:, c], c]
                tail = rank(len(v), 1 - ALPHA / 2)
                low[c, b] = -np.quantile(-v, tail, method="higher")
                high[c, b] = np.quantile(v, tail, method="higher")
        at = bins(grid, edges)

        def ranges(g: Forecast) -> tuple[np.ndarray, np.ndarray]:
            lo, hi = np.empty_like(g.rul), np.empty_like(g.rul)
            for c in range(N_COMPONENTS):
                gap = g.rul[:, c, None] - grid
                ok = (gap >= low[c, at]) & (gap <= high[c, at])
                last = len(grid) - 1 - ok[:, ::-1].argmax(1)
                lo[:, c] = np.where(ok.any(1), grid[ok.argmax(1)], g.rul[:, c])
                hi[:, c] = np.where(ok.any(1), grid[last], g.rul[:, c])
            return clip(g, lo, hi)

        return ranges

    return fit


def conformal_quantiles(f: Forecast, y: Labels) -> Ranges:
    """Conformalised quantile regression, corrected per component."""
    k = failing(y)
    miss = np.maximum(f.low - y.rul_h, y.rul_h - f.high)
    s = np.array([np.quantile(miss[k[:, c], c], rank(k[:, c].sum(), INTERVAL_COVERAGE),
                              method="higher") for c in range(N_COMPONENTS)])  # fmt: skip
    return lambda g: clip(g, g.low - s, g.high + s)


def spread_conformal(f: Forecast, y: Labels) -> Ranges:
    """Wider where the members of the average disagree, which they do on unfamiliar robots."""
    k, floor = failing(y), 20.0
    score = np.abs(y.rul_h - f.rul) / (f.spread + floor)
    s = np.array([np.quantile(score[k[:, c], c], rank(k[:, c].sum(), INTERVAL_COVERAGE),
                              method="higher") for c in range(N_COMPONENTS)])  # fmt: skip
    return lambda g: clip(g, g.rul - s * (g.spread + floor), g.rul + s * (g.spread + floor))


def life_table(f: Forecast, y: Labels) -> Ranges:
    """The method of the product: quantiles of the true lives behind every raw forecast."""
    table = fit_life_table(f.raw, y)
    return lambda g: clip(g, *(look_up(g.raw / RUL_CAP_H, table, k) for k in ("low_h", "high_h")))


def pick(y: Labels, k: np.ndarray) -> Labels:
    return Labels(y.rul_h[k], y.fails[k], y.known[k], y.known_risk[k])


RANGES = {
    "split": split_conformal,
    "by component": component_conformal,
    "by component and forecast, version 2 rule": mondrian(both=True),
    "by component and forecast": mondrian(both=False),
    "by component and forecast, scaled": scaled(mondrian(both=True)),
    "by component and true life": label_conditional(),
    "by member spread": spread_conformal,
    "conformal quantiles": conformal_quantiles,
    "life table": life_table,
}
