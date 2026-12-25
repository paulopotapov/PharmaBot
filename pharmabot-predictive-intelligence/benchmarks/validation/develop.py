"""The development study: every method and model on the development fleets.

    python benchmarks/validation/develop.py point             task B, corrections, other losses
    python benchmarks/validation/develop.py thresholds MODEL  task B, when to act on a forecast
    python benchmarks/validation/develop.py ages              task B, old parts and what helps them
    python benchmarks/validation/develop.py ranges MODEL      task C, kinds of ranges
    python benchmarks/validation/develop.py costs             task D, time, memory and size
    python benchmarks/validation/develop.py models            task D, which model to serve

Corrections and ranges are fitted on calibration fleets and compared on development fleets. The
final fleets do not exist yet at this point: their seeds come from the protocol that is written
after this study.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import replace
from functools import cache

import numpy as np
from answers import available, life, members_of, risk, spread
from common import RESULTS, environment, save
from fleets import (
    ALL,
    CALIBRATION,
    CHANGED,
    DEVELOPMENT,
    MEMBERS,
    OLDER,
    Fleet,
    model_file,
    registry,
)
from methods import (
    POINT,
    RANGES,
    Forecast,
    Map,
    Ranges,
    clip,
    failing,
    mondrian,
    unchanged,
)
from pharmabot_features.outputs import Prognosis, apply_intervals, calibrate, look_up
from pharmabot_ml import assessment as A
from pharmabot_ml.calibration import fit_life_table
from pharmabot_ml.combine import average, component_weights
from pharmabot_ml.dataset import SHIFTED, Labels, Split, gather, join, summary
from pharmabot_ml.evaluate import alarm_metrics, alarm_table, fit_calibration
from pharmabot_mlops.evaluation import resources
from pharmabot_mlops.gate import judge_prognosis, limits, verdict
from pharmabot_sim.spec import COMPONENT_KEYS, N_COMPONENTS, RUL_CAP_H
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

USUAL = tuple(CALIBRATION)  # the calibration fleets of the product
MILD = (*USUAL, *CHANGED)  # the same and five that differ a little
RESAMPLES = 1000
ROUNDS = 3  # the stopwatch runs again after everything else was measured
EQUIVALENT_H = 2.0  # models this close in error are equal, and the fastest one wins (protocol)
CHOSEN = "life table"  # the correction and the range of the product
Answers = Callable[[Fleet], tuple[np.ndarray, np.ndarray]]  # raw hours, uncalibrated risk


@cache
def fleet(name: str) -> Fleet:
    return Fleet(ALL[name])


def pooled(names: tuple[str, ...], values: Callable[[Fleet], np.ndarray]) -> np.ndarray:
    return np.concatenate([values(fleet(n)) for n in names])


def labels(names: tuple[str, ...]) -> Labels:
    return join([fleet(n).y for n in names])


def robots(names: tuple[str, ...]) -> np.ndarray:
    """Robot numbers that stay unique when fleets are pooled."""
    return np.concatenate([fleet(n).split.robot + 10_000 * i for i, n in enumerate(names)])


def scored(f: Fleet, rul: np.ndarray, low: np.ndarray, high: np.ndarray, p: np.ndarray) -> A.Scored:
    return A.Scored(Prognosis(rul, low, high, p), f.y, f.split.robot, f.split.hour)


def rounded(value: object, digits: int = 5) -> object:
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    return round(value, digits) if isinstance(value, float) else value


# --- task B ------------------------------------------------------------------------------------
TRAINED = (
    "gru", "gbm", "survival",
    "gru_asym2", "gru_asym4", "gru_near6",
    "gru_quantiles:0.5", "gru_quantiles:0.4", "gru_quantiles:0.25",
    "gbm_near6", "gbm_near20",
    "gbm_quantiles:0.5", "gbm_quantiles:0.4", "gbm_quantiles:0.25",
    "survival:0.4", "survival:0.3",
    "gbm_more", "gbm_varied", "gru_varied", "pair_varied", "mixture_varied",
)  # fmt: skip


def corrected(model: str, correction: str, source: tuple[str, ...] = USUAL) -> Map:
    return POINT[correction](pooled(source, lambda f: life(model, f)), labels(source))


def platt(model: str, source: tuple[str, ...] = USUAL) -> dict:
    return fit_calibration(pooled(source, lambda f: risk(model, f)), labels(source))


def point() -> None:
    """Which way of removing the optimism near failure costs the least elsewhere?"""
    rows = []
    jobs = [("hybrid", c) for c in POINT]
    jobs += [(m, c) for m in TRAINED if available(m) for c in ("as trained", CHOSEN)]
    for model, correction in jobs:
        fix = corrected(model, correction)
        row = {"model": model, "correction": correction, "fleets": {}}
        for name in DEVELOPMENT:
            f = fleet(name)
            rul = fix(life(model, f))
            full = A.summary(scored(f, rul, rul, rul, np.zeros_like(rul)))
            keep = ("mae_h", "mae_last30d_h", "rmse_last30d_h", "median_ae_last30d_h",
                    "bias_when_told_under_72h_h", "overestimate_rate", "long_forecast_rate",
                    *[k for k in full if k.startswith("bias_")])  # fmt: skip
            parts = ("mae_last30d_h", "bias_final72h_h", "overestimate_rate")
            row["fleets"][name] = rounded({k: full[k] for k in keep}) | {
                "error_percentiles_final72h": rounded(full["error_percentiles_final72h"], 1),
                "per_component": rounded({k: full["per_component"][k] for k in parts}),
            }
        rows.append(row)
        a = row["fleets"]["dev_new_robots"]
        print(f"{model:20} {correction:26} MAE {a['mae_last30d_h']:5.1f} all {a['mae_h']:5.1f} "
              f"bias<72 {a['bias_final72h_h']:+6.1f}  >48h {100 * a['overestimate_rate']:4.1f}% "
              f"told {a['bias_when_told_under_72h_h']:+4.0f} | " +
              " ".join(f"{r['bias_final72h_h']:+5.1f}" for k, r in row["fleets"].items()
                       if k != "dev_new_robots"), flush=True)  # fmt: skip
    save("development/point", {"environment": environment(), "simulated": True,
                               "calibrated_on": USUAL, "rows": rows})  # fmt: skip


RULES = (
    *[("risk at least", v) for v in (0.15, 0.3, 0.5, 0.7, 0.9)],
    *[("life below", v) for v in (24, 48, 72, 96, 120, 168, 240)],
    *[("lower end below", v) for v in (12, 24, 48, 72, 96, 120)],
)


def thresholds(model: str) -> None:
    """What acting on a rule would mean: failures caught a day ahead, how early, and alarms for
    parts that would have lasted two more weeks. The same rules on the raw answers with the
    ranges of version 2 and on the corrected ones."""
    out = {}
    f = fleet("dev_new_robots")
    raw, p = life(model, f), calibrate(risk(model, f), platt(model))
    table = fit_life_table(pooled(USUAL, lambda g: life(model, g)), labels(USUAL))
    before = mondrian(both=True)(forecast(model, unchanged(None, None), USUAL), labels(USUAL))
    seen = {
        "raw": (raw, before(Forecast(raw))[0]),
        "corrected": tuple(look_up(raw / RUL_CAP_H, table, k) for k in ("life_h", "low_h")),
    }
    for name, (rul, low) in seen.items():
        out[name] = []
        for rule, limit in RULES:
            on = {"risk at least": p >= limit, "life below": rul < limit,
                  "lower end below": low < limit}[rule]  # fmt: skip
            a = alarm_metrics(on.astype(np.float32), f.y, f.split.robot, f.split.hour)
            out[name].append({"rule": rule, "limit": limit, **a})
            print(f"{name:10} {rule:16} {limit:6g}  caught {100 * a['warned_a_day_ahead']:5.1f}%  "
                  f"median lead {a['median_lead_h']:4.0f} h  false alarms "
                  f"{a['false_alarms_per_robot_month']:.3f}")  # fmt: skip
    save(f"development/thresholds-{model}", {"environment": environment(), "simulated": True,
                                             "model": model, "rules": out})  # fmt: skip


AGES = ((0, 2000), (2000, 4000), (4000, 6000), (6000, 9000))
OLD_PART_H = 5000
TREATMENTS = {
    # the models inside, calibration robots, a table of their own for old parts?
    "hybrid": ("hybrid", USUAL, False),
    "trained on new parts only": ("gru_new_parts_varied gbm_new_parts_varied", USUAL, False),
    "trained on older robots too": ("gru_varied gbm_varied", USUAL, False),
    "calibrated on older robots too": ("gru_varied gbm_varied", (*USUAL, *OLDER), False),
    "with a table for old parts": ("gru_varied gbm_varied", (*USUAL, *OLDER), True),
}


def by_age(answers: Answers, source: tuple[str, ...]) -> Callable[[str], A.Scored]:
    """One table for parts that worked less than OLD_PART_H hours and one for the others."""
    raw, p = (pooled(source, lambda f, i=i: answers(f)[i]) for i in (0, 1))
    old, y = pooled(source, lambda f: f.age) >= OLD_PART_H, labels(source)
    scale = fit_calibration(p, y)
    tables = [
        fit_life_table(raw, Labels(y.rul_h, y.fails, y.known & part, y.known_risk & part))
        for part in (~old, old)
    ]

    def on(key: str) -> A.Scored:
        f = fleet(key)
        (raw, p), worn = answers(f), f.age >= OLD_PART_H
        young, aged = (
            [look_up(raw / RUL_CAP_H, t, k) for k in ("life_h", "low_h", "high_h")] for t in tables
        )
        columns = (np.where(worn, b, a) for a, b in zip(young, aged, strict=True))
        return scored(f, *columns, calibrate(p, scale))

    return on


def ages() -> None:
    """Bias in the final 72 hours and failures announced a day ahead by age of the part, on robots
    that have worked for 6,000 hours, and what each remedy does to robots with new parts."""
    f, out = fleet("dev_later"), {}
    age, at_failure = f.age, f.age + f.y.rul_h
    for name, (inside, source, split) in TREATMENTS.items():
        members = inside.split()
        answers = average_of(inside)
        if len(members) > 1:
            answers = mixture_of(members, per_component("weights", members))
        on = by_age(answers, source) if split else as_product(answers, source)
        s, new, rows = on("dev_later"), A.summary(on("dev_new_robots")), {}
        for a, b in AGES:
            part = s.final72h & (age >= a) & (age < b)
            weights = A.resamples(len(s.names), RESAMPLES, 0)
            life = f.y.known & (at_failure >= a) & (at_failure < b)
            t = alarm_table(s.p.risk, replace(f.y, known=life), s.robot, s.hour)
            told = t["warned"], t["failures"]
            rows[f"{a}-{b}"] = {
                "windows": int(part.sum()),
                "bias_final72h_h": float(s.error[part].mean()),
                "interval": A.interval(A.ratio(s.by_robot(s.error, part), weights, False)),
                "overestimate_rate": float((s.error[part] > A.OVERESTIMATE_H).mean()),
                "failures": int(told[1].sum()),
                "warned_a_day_ahead": float(told[0].sum() / told[1].sum()),
                "warned_interval": A.interval(A.ratio(told, weights, False)),
            }
        parts = new["per_component"]
        out[name] = {
            "members": members, "calibrated_on": source, "own_table_from_h": OLD_PART_H * split,
            "ages_h": rows,
            "new_robots": {k: parts[k] for k in ("coverage_last30d", "bias_final72h_h")},
        }  # fmt: skip
        cover, bias = (list(parts[k].values()) for k in ("coverage_last30d", "bias_final72h_h"))
        print(f"{name:36}", " | ".join(f"{k}: {r['bias_final72h_h']:+.1f} ({r['windows']})"
                                      for k, r in rows.items()),
              "| announced", " ".join(f"{r['warned_a_day_ahead']:.1%}" for r in rows.values()),
              f"| new robots: holds {min(cover):.1%} to {max(cover):.1%}, "
              f"worst bias {max(bias, key=abs):+.1f}", flush=True)  # fmt: skip
    save("development/ages", {"environment": environment(), "simulated": True,
                              "fleet": "dev_later", "models": rounded(out)})  # fmt: skip


# --- task C ------------------------------------------------------------------------------------
QUANTILE_MODELS = {"gru": "gru_quantiles", "gbm": "gbm_quantiles", "survival": "survival"}


def forecast(model: str, fix: Map, names: tuple[str, ...], quantiles: str = "") -> Forecast:
    """The corrected forecast of pooled fleets, with what a range method may need."""
    raw = pooled(names, lambda g: life(model, g))
    f = Forecast(fix(raw), raw, pooled(names, lambda g: spread(model, g)))
    if quantiles:
        f.low, f.high = (pooled(names, lambda g, q=q: life(f"{quantiles}:{q}", g))
                         for q in ("0.1", "0.9"))  # fmt: skip
    return f


def shipped_ranges(model: str) -> Ranges:
    """The ranges of version 2, exactly as served."""
    iv = registry()[model]["meta"]["intervals"]
    return lambda g: apply_intervals(g.rul, iv)


def widest(shape, model: str, fix: Map) -> Ranges:
    """Fitted on every kind of fleet alone; at every point the widest answer counts."""
    groups = [USUAL, *[(n,) for n in CHANGED]]
    parts = [shape(forecast(model, fix, g), labels(g)) for g in groups]

    def ranges(g: Forecast) -> tuple[np.ndarray, np.ndarray]:
        out = [p(g) for p in parts]
        return np.min([o[0] for o in out], 0), np.max([o[1] for o in out], 0)

    return ranges


@cache
def shift_weights(target: str) -> np.ndarray:
    """How much more common every calibration window is in the target fleet, from a classifier
    that sees the readings of both but no failure of the target."""
    source, goal = fleet(USUAL[0]), fleet(target)
    a, b = (g.keep("summary", summary) for g in (source, goal))
    x, z = np.concatenate([a, b]), np.repeat([0, 1], [len(a), len(b)])
    groups = np.concatenate([source.split.robot, goal.split.robot + 10_000])
    chance = np.empty(len(x))
    for train, test in GroupKFold(3).split(x, z, groups):
        m = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, random_state=0)
        chance[test] = m.fit(x[train], z[train]).predict_proba(x[test])[:, 1]
    chance = np.clip(chance[: len(a)], 0.02, 0.98)
    return chance / (1 - chance) * len(a) / len(b)


def weighted(model: str, fix: Map, target: str) -> tuple[Ranges, float]:
    """Conformal under covariate shift: calibration windows count by how typical they are for the
    target. Needs readings of the target fleet, but not its failures."""
    source = USUAL[:1]  # enough for a classifier
    f, y, w = forecast(model, fix, source), labels(source), shift_weights(target)
    shape = RANGES[CHOSEN](f, y)
    low, high = shape(f)
    score = np.maximum((f.rul - y.rul_h) / np.maximum(f.rul - low, 1),
                       (y.rul_h - f.rul) / np.maximum(high - f.rul, 1))  # fmt: skip
    k, stretch = failing(y), np.empty(N_COMPONENTS)
    for c in range(N_COMPONENTS):
        order = np.argsort(score[k[:, c], c])
        share = np.cumsum(w[k[:, c]][order]) / w[k[:, c]].sum()
        stretch[c] = score[k[:, c], c][order][np.searchsorted(share, 0.8)]

    def ranges(g: Forecast) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = shape(g)
        return clip(g, g.rul - stretch * np.maximum(g.rul - lo, 1),
                    g.rul + stretch * np.maximum(hi - g.rul, 1))  # fmt: skip

    return ranges, float(w.sum() ** 2 / (w**2).sum() / len(w))


def ranges(model: str) -> None:
    raw_life, fix, y, who = unchanged(None, None), corrected(model, CHOSEN), labels(USUAL), None
    base, who = forecast(model, fix, USUAL), robots(USUAL)
    before = mondrian(both=True)(forecast(model, raw_life, USUAL), y)
    fitted: dict[str, tuple[Map, Ranges, str]] = {
        "version 2 method on the raw forecast": (raw_life, before, "")
    }
    if model in registry():
        fitted["version 2, as shipped"] = (raw_life, shipped_ranges(model), "")
    for name, fit in RANGES.items():
        if name == "conformal quantiles":
            for label, q in QUANTILE_MODELS.items():
                fitted[f"{name}, {label}"] = (fix, fit(forecast(model, fix, USUAL, q), y), q)
        elif getattr(fit, "needs_robots", False):
            fitted[name] = (fix, fit(base, y, who), "")
        else:
            fitted[name] = (fix, fit(base, y), "")
    pool, pool_y = forecast(model, fix, MILD), labels(MILD)
    for name in ("by component", CHOSEN):
        fitted[f"{name}, mild shifts pooled"] = (fix, RANGES[name](pool, pool_y), "")
    fitted[f"{CHOSEN}, widest of the mild shifts"] = (fix, widest(RANGES[CHOSEN], model, fix), "")

    rows, kept = {}, {}
    for name, (move, method, q) in fitted.items():
        rows[name] = {}
        for key in DEVELOPMENT:
            f, g = fleet(key), forecast(model, move, (key,), q)
            rows[name][key] = scored(f, g.rul, *method(g), np.zeros_like(g.rul))
        show_ranges(name, rows[name])
    name = f"{CHOSEN}, weighted by similarity"
    rows[name] = {}
    for key in DEVELOPMENT:
        g = forecast(model, fix, (key,))
        method, kept[key] = weighted(model, fix, key)
        rows[name][key] = scored(fleet(key), g.rul, *method(g), np.zeros_like(g.rul))
    show_ranges(name, rows[name])

    out: dict = {}
    wanted = (
        "coverage_last30d",
        "width_last30d_h",
        "interval_score_last30d_h",
        "coverage_all",
        "width_all_h",
        "interval_score_all_h",
        *[f"{k}_{r}{u}" for r in A.RANGES for k, u in (("coverage", ""), ("width", "_h"))],
    )
    for name, fleets in rows.items():
        out[name] = {}
        for key, s in fleets.items():
            one = np.ones((1, len(s.names)))
            d = A.distributions(s, A.resamples(len(s.names), RESAMPLES, 0), pr_auc=False)
            out[name][key] = rounded({
                **{k: float(A.ratio(s.tables[k], one, False)[0]) for k in wanted},
                "per_component": {
                    k: dict(zip(COMPONENT_KEYS, A.ratio(s.tables[k], one, True)[0].tolist(),
                                strict=True))
                    for k in wanted[:3]
                },
                "confidence_95": A.confidence(
                    {k: v for k, v in d.items() if k.startswith(("cov", "width", "interval"))}
                ),
            }, 4)  # fmt: skip
    save(f"development/ranges-{model}", {
        "environment": environment(), "simulated": True, "model": model, "correction": CHOSEN,
        "effective_share_of_weighted_windows": kept, "methods": out,
    })  # fmt: skip


def show_ranges(name: str, fleets: dict[str, A.Scored]) -> None:
    line = []
    for key, s in fleets.items():
        one = np.ones((1, len(s.names)))
        cover = A.ratio(s.tables["coverage_last30d"], one, True)[0]
        total, width, score = (
            A.ratio(s.tables[k], one, False)[0]
            for k in ("coverage_last30d", "width_last30d_h", "interval_score_last30d_h")
        )
        line.append(f"{key[4:]:.6} {100 * total:.0f}% ({100 * cover.min():.0f}-"
                    f"{100 * cover.max():.0f}) {width:.0f}/{score:.0f}")  # fmt: skip
    print(f"{name:44}", " | ".join(line), flush=True)


# --- task D ------------------------------------------------------------------------------------
def generation(name: str) -> list[str]:
    """The seven models trained on the usual fleet, or the same seven trained on varied robots."""
    return [f"{m}{name}" for m in MEMBERS if available(f"{m}{name}")]


@cache
def near_failure(members: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Their answers on the calibration robots, the true lives and which of them count."""
    y = labels(USUAL)
    parts = pooled(USUAL, lambda f: np.stack([life(m, f) for m in members], -1))
    return parts, y.rul_h, failing(y)


def subsets(members: list[str]) -> dict[str, str]:
    """The most accurate average of every size, searched on the calibration robots. All
    combinations are tried on robots that play no part in the comparison afterwards."""
    parts, y, near = near_failure(tuple(members))
    x, y, best = parts[near], y[near], {}
    for code in range(1, 2 ** len(members)):
        use = [i for i in range(len(members)) if code >> i & 1]
        error = float(np.abs(x[:, use].mean(1) - y).mean())
        if len(use) not in best or error < best[len(use)][0]:
            best[len(use)] = (error, "+".join(members[i] for i in use))
    for n, (error, names) in sorted(best.items()):
        print(f"best of {n}: {names} ({error:.2f} h on the calibration robots)")
    return {f"best {n}": names for n, (_, names) in sorted(best.items()) if 1 < n < len(members)}


def per_component(kind: str, members: list[str]) -> np.ndarray:
    """Weights (component, member) fitted on the calibration robots. `single` picks one model for
    every component, `weights` mixes them without negative weights."""
    parts, true, near = near_failure(tuple(members))
    if kind == "weights":
        return component_weights(parts, labels(USUAL)).T
    out = np.zeros((N_COMPONENTS, len(members)))
    for c in range(N_COMPONENTS):
        x, y = parts[near[:, c], c], true[near[:, c], c]
        out[c, np.abs(x - y[:, None]).mean(0).argmin()] = 1
    return out


def average_of(name: str) -> Answers:
    return lambda f: (life(name, f), risk(name, f))


def mixture_of(members: list[str], weights: np.ndarray) -> Answers:
    def answers(f: Fleet) -> tuple[np.ndarray, np.ndarray]:
        return tuple(np.einsum("wcm,cm->wc", np.stack([get(m, f) for m in members], -1), weights)
                     for get in (life, risk))  # fmt: skip

    return answers


def candidates() -> dict[str, tuple[list[str], Answers, dict]]:
    """Name, the files it is made of, its answers and what is special about it. First everything
    that version 2 could have been, then the same models trained on varied robots."""
    out = {}
    for tag in ("", "_varied"):
        members = generation(tag)
        whole = [n for n in ("hybrid", "ensemble", "pair", "gbm", "gru") if available(f"{n}{tag}")]
        out |= {f"{n}{tag}": (members_of(f"{n}{tag}"), average_of(f"{n}{tag}"), {}) for n in whole}
        groups = {"": members, ", gru and gbm": [f"gru{tag}", f"gbm{tag}"]}
        for label, names in (subsets(members) if len(members) > 2 else {}).items():
            out[f"{label}{tag}"] = (names.split("+"), average_of(names), {})
        for label, group in groups.items():
            if len(group) < 2 or not all(map(available, group)):
                continue
            for kind in ("single", "weights"):
                w = per_component(kind, group)
                used = [m for i, m in enumerate(group) if w[:, i].any()]
                table = {c: dict(zip(group, r.round(3).tolist(), strict=True))
                         for c, r in zip(COMPONENT_KEYS, w, strict=True)}  # fmt: skip
                name = f"by component, {kind}{label}{tag}"
                out[name] = (used, mixture_of(group, w), {"weights": table})
    if model_file("mixture_varied").exists():  # this one won and was then built as one file
        members, _, more = out.pop("by component, weights, gru and gbm_varied")
        out["mixture_varied"] = (members, average_of("mixture_varied"), more)
    return out


def version_2(key: str) -> A.Scored:
    """The champion of version 2 with the ranges and the risk scale it was shipped with."""
    f, meta = fleet(key), registry()["hybrid"]["meta"]
    raw = life("hybrid", f)
    low, high = apply_intervals(raw, meta["intervals"])
    p = calibrate(risk("hybrid", f), meta["calibration"])
    return scored(f, raw, np.minimum(low, raw), np.maximum(high, raw), p)


def as_product(answers: Answers, source: tuple[str, ...] = USUAL) -> Callable[[str], A.Scored]:
    """A model with the correction, the ranges and the risk scale of the product."""
    y, parts = labels(source), [answers(fleet(n)) for n in source]
    raw, p = (np.concatenate([a[i] for a in parts]) for i in (0, 1))
    table, scale = fit_life_table(raw, y), fit_calibration(p, y)

    def on(key: str) -> A.Scored:
        raw, p = answers(fleet(key))
        columns = (look_up(raw / RUL_CAP_H, table, k) for k in ("life_h", "low_h", "high_h"))
        return scored(fleet(key), *columns, calibrate(p, scale))

    return on


def costs() -> None:
    """Time, memory and size of the ONNX graph behind every candidate, on a quiet machine. Those
    without a file cost what the plain average of their members does. Other tenants of the host
    can only slow a run down, so the fastest of several rounds counts."""
    f = fleet("dev_new_robots")
    pick = np.linspace(0, len(f.split.hour) - 1, 64).astype(int)
    windows = gather(f.x, Split(f.split.robot[pick], f.split.hour[pick]))
    graphs, out = {}, {}
    for name, (members, *_) in candidates().items():
        file = model_file(name)
        graphs[name] = file.read_bytes() if file.exists() else average(
            [model_file(m).read_bytes() for m in members]
        )  # fmt: skip
    once = dict.fromkeys(graphs.values())  # some candidates are the same graph
    rounds = [{g: resources(g, windows) for g in once} for _ in range(ROUNDS)]
    for name, g in graphs.items():
        best = {k: (max if k == "windows_per_second" else min)(r[g][k] for r in rounds)
                for k in rounds[0][g]}  # fmt: skip
        speeds = [r[g]["latency_ms_p50"] for r in rounds]
        out[name] = best | {"latency_ms_p50_by_round": speeds}
        print(f"{name:40}", " ".join(f"{k} {v:.4g}" for k, v in best.items()),
              f"slowest round {max(speeds):.3f} ms", flush=True)  # fmt: skip
    save("development/costs", {"environment": environment(), "simulated": True,
                               "models": rounded(out)})  # fmt: skip


def gate_of(results: dict, cost: dict) -> dict:
    """The verdict of the promotion gate, had these been its own robots."""
    seen = {k.removeprefix("dev_"): r for k, r in results.items()}
    named = {k: r | {"label": SHIFTED[k][0]} for k, r in seen.items()}
    return verdict(judge_prognosis({"fleets": named, "resources": cost}, limits()["prognosis"]))


def choose(out: dict, error: dict[str, np.ndarray]) -> dict:
    """The rule of the protocol: among the models that pass every gate, the fastest of those that
    are as accurate as the most accurate one. `error` holds the resampled mean errors."""
    fit = [n for n, m in out.items() if m.get("gate", {}).get("passed")]
    if not fit:
        return {"eligible": [], "chosen": None}
    mean = {n: out[n]["fleets"]["dev_new_robots"]["mae_last30d_h"] for n in fit}
    best = min(fit, key=mean.get)
    rows = {}
    for n in sorted(fit, key=mean.get):
        ends = np.quantile(error[n] - error[best], [0.025, 0.975]).tolist()
        rows[n] = {"mae_last30d_h": mean[n], "behind_h": mean[n] - mean[best], "interval": ends,
                   "equivalent": n == best or ends[1] < EQUIVALENT_H,
                   "latency_ms_p50": out[n]["cost"]["latency_ms_p50"]}  # fmt: skip
    equal = [n for n in rows if rows[n]["equivalent"]]
    # a mixture by component needs its members and its weights, so it is never faster than their
    # plain average and loses a tie against it
    chosen = min(equal, key=lambda n: (rows[n]["latency_ms_p50"], "weights" in out[n]))
    return {"most_accurate": best, "eligible": rows, "chosen": chosen}


def models() -> None:
    """Every model gets the same treatment, then robots decide. There are two references: version
    2 as it was shipped, and the same model with the new correction and ranges."""
    cost = json.loads((RESULTS / "development/costs.json").read_text())["models"]
    draws = {
        k: A.resamples(len(np.unique(fleet(k).split.robot)), RESAMPLES, 0) for k in DEVELOPMENT
    }
    old = {k: version_2(k) for k in DEVELOPMENT}
    shipped = {k: A.distributions(s, draws[k]) for k, s in old.items()}
    out = {"version 2 as shipped": {
        "members": members_of("hybrid"),
        "fleets": {k: facts(s, shipped[k]) for k, s in old.items()},
    }}  # fmt: skip
    show_ranges("version 2 as shipped", old)
    hybrid: dict = {}
    error = {}
    for name, (members, answers, more) in candidates().items():
        on = as_product(answers)
        rows, results = {}, {}
        for key in DEVELOPMENT:
            s = rows[key] = on(key)
            d = A.distributions(s, draws[key])
            hybrid.setdefault(key, d)  # the first candidate
            results[key] = facts(s, d) | {
                "against_champion": gaps(d, shipped[key]),
                "against_hybrid": gaps(d, hybrid[key]),
            }
            if key == "dev_new_robots":
                error[name] = d["mae_last30d_h"]
        gate = gate_of(results, cost[name])
        out[name] = {"members": members, **more, "fleets": results, "cost": cost[name],
                     "gate": gate}  # fmt: skip
        show_ranges(name, rows)
        a = results["dev_new_robots"]
        g = a["against_hybrid"]["mae_last30d_h"]
        gap = f"{g['difference']:+.2f} [{g['interval'][0]:+.2f}, {g['interval'][1]:+.2f}]"
        print(f"{'':10}MAE {a['mae_last30d_h']:.2f} ({gap} to the recalibrated hybrid)  "
              f"PR-AUC {a['risk_pr_auc']:.4f}  bias "
              + " ".join(f"{r['bias_final72h_h']:+.1f}" for r in results.values())
              + f"  {cost[name]['latency_ms_p50']:.2f} ms", flush=True)  # fmt: skip
        failed = [c["text"] for c in gate["checks"] if not c["passed"]]
        print(f"{'':10}" + (f"fails: {'; '.join(failed)}" if failed else "passes every gate"))
    choice = choose(out, error)
    print(json.dumps(rounded(choice), indent=1))
    save("development/models", {"environment": environment(), "simulated": True,
                                "calibrated_on": USUAL, "choice": rounded(choice),
                                "models": out})  # fmt: skip


def facts(s: A.Scored, d: dict[str, np.ndarray]) -> dict:
    return rounded(A.summary(s) | {"confidence_95": A.confidence(d)})


def gaps(d: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> dict:
    """Paired differences over all components."""
    return rounded({k: v for k, v in A.paired(d, other).items() if "/" not in k})


if __name__ == "__main__":
    steps = (point, thresholds, ages, ranges, costs, models)
    {f.__name__: f for f in steps}[sys.argv[1]](*sys.argv[2:])
