"""How many robots does the promotion gate need?

    python benchmarks/validation/power.py CANDIDATE ...

A gate can be wrong twice: it can keep a good model out because a small fleet was unlucky, and it
can let a bad one in. Both are counted here with the real gate and the real limits. Fleets of
different sizes are drawn from the development robots, with replacement, and judged one by one.
"""

from __future__ import annotations

import sys
from collections import Counter
from functools import cache

import numpy as np
from common import environment, save
from develop import DEVELOPMENT, as_product, average_of, rounded, version_2
from pharmabot_ml import assessment as A
from pharmabot_mlops.gate import judge_prognosis, limits
from pharmabot_sim.spec import COMPONENT_KEYS

# robots in the main fleet and in each of the four shifted ones
SIZES = ((40, 40), (100, 40), (200, 80), (400, 150), (600, 200), (1000, 400))
FLEETS, INNER = 200, 60
COMPARED = ("risk_pr_auc", "warned_a_day_ahead", "interval_score_all_h")
# what a model costs does not depend on robots; the limits are checked on their own
FREE = {"latency_ms_p95": 0.1, "windows_per_second": 1e6, "memory_mb": 1, "file_mb": 1}


def lives(s: A.Scored) -> np.ndarray:
    """Failures per robot and component."""
    out = np.zeros((len(s.names), len(COMPONENT_KEYS)))
    for c in range(len(COMPONENT_KEYS)):
        near = s.last30d[:, c]
        end = (s.hour + s.y.rul_h[:, c])[near].round().astype(np.int64)
        for robot, _ in {(r, e) for r, e in zip(s.index[near], end, strict=True)}:
            out[robot, c] += 1
    return out


def values(s: A.Scored, weight: np.ndarray, metric: str) -> np.ndarray:
    if metric == "risk_pr_auc":
        parts = np.array_split(weight, max(len(weight) // 1000, 1))
        return np.concatenate([A.bootstrap_pr_auc(s, w, 1000) for w in parts])
    return A.ratio(s.tables[metric], weight, False)


@cache
def draws(fleet: str, robots: int) -> tuple[np.ndarray, np.ndarray]:
    """`FLEETS` fleets, and the resamples with which the gate would judge each of them."""
    n = len(version_2(fleet).names)
    rng = np.random.default_rng([robots, list(DEVELOPMENT).index(fleet)])
    drawn = rng.multinomial(robots, np.full(n, 1 / n), FLEETS)
    again = np.concatenate([rng.multinomial(robots, d / robots, INNER) for d in drawn])
    return drawn.astype(np.float64), again.astype(np.float64)


@cache
def champion(fleet: str, robots: int, metric: str) -> tuple[np.ndarray, np.ndarray]:
    return tuple(values(version_2(fleet), w, metric) for w in draws(fleet, robots))


def findings(s: A.Scored, fleet: str, robots: int) -> list[dict]:
    """What the gate would see of `FLEETS` fleets with this many robots."""
    drawn, again = draws(fleet, robots)
    one = {k: A.ratio(t, drawn, False) for k, t in s.tables.items()}
    parts = {k: A.ratio(s.tables[k], drawn, True) for k in ("coverage_last30d", "bias_final72h_h")}
    one["risk_pr_auc"], failures = values(s, drawn, "risk_pr_auc"), drawn @ lives(s)
    gaps = {}
    for k in COMPARED:
        was, spread = champion(fleet, robots, k)
        spread = (values(s, again, k) - spread).reshape(FLEETS, INNER).std(1)
        gaps[k] = one[k] - was, 1.96 * spread
    return [
        {k: float(v[i]) for k, v in one.items()}
        | {
            "label": fleet,
            "failures": dict(zip(COMPONENT_KEYS, failures[i], strict=True)),
            "per_component": {
                k: dict(zip(COMPONENT_KEYS, v[i].tolist(), strict=True)) for k, v in parts.items()
            },
            "against_champion": {
                k: {"difference": p[i], "interval": [p[i] - w[i], p[i] + w[i]]}
                for k, (p, w) in gaps.items()
            },
        }
        for i in range(FLEETS)
    ]


def main() -> None:
    gates, out = limits()["prognosis"], {}
    models = {"version 2 as shipped": version_2}
    models |= {n: as_product(average_of(n)) for n in sys.argv[1:]}
    for name, on in models.items():
        scored, out[name] = {k: on(k) for k in DEVELOPMENT}, {}
        for robots, shifted in SIZES:
            drawn = {
                k.removeprefix("dev_"): findings(s, k, robots if k == "dev_new_robots" else shifted)
                for k, s in scored.items()
            }
            passed, reasons = 0, Counter()
            for i in range(FLEETS):
                found = {k: v[i] for k, v in drawn.items()}
                checks = judge_prognosis({"fleets": found, "resources": FREE}, gates)
                failed = {c.gate for c in checks if not c.passed}
                passed += not failed
                reasons.update(failed)
            row = {"robots": robots, "shifted_robots": shifted, "passes": passed / FLEETS,
                   "stopped_by": {k: v / FLEETS for k, v in reasons.most_common()}}  # fmt: skip
            out[name][f"{robots} and {shifted}"] = row
            print(f"{name:22} {robots:4} robots, {shifted:3} in each shifted fleet: passes "
                  f"{100 * row['passes']:5.1f}%  " +
                  ", ".join(f"{k} {100 * v:.0f}%" for k, v in row["stopped_by"].items()),
                  flush=True)  # fmt: skip
    save("development/gate-power", {
        "environment": environment(), "simulated": True, "fleets_per_size": FLEETS,
        "gates": gates, "models": rounded(out),
    })  # fmt: skip


if __name__ == "__main__":
    main()
