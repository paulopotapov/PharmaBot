"""What repeated promotions against one fixed fleet do (PPI-1100, task A).

    python benchmarks/validation/holdout_reuse.py

The version 2 trainer judges every model on the same 40 robots (seed 777). Here somebody tries
again and again: every attempt is another random mixture of the seven version 2 models. The best
attempt so far is measured on those 40 robots, as the trainer would, and on 400 other robots,
which tell how good it really is. The same is repeated with new robots for every attempt.
"""

from __future__ import annotations

import numpy as np
from common import environment, save
from fleets import DEVELOPMENT, MEMBERS, Fleet, fleet
from pharmabot_sim.spec import RUL_CAP_H

ATTEMPTS = (1, 3, 10, 30, 100, 300, 1000)
REPEATS = 200


def per_robot(f: Fleet, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Absolute error summed per robot, and its windows, for every mixture (mixture, robot)."""
    parts = np.stack([f.raw(m)[0] for m in MEMBERS], -1) * RUL_CAP_H
    near = f.y.known & (f.y.rul_h < RUL_CAP_H)
    x, y, robot = parts[near], f.y.rul_h[near], np.nonzero(near)[0]
    who = np.unique(f.split.robot, return_inverse=True)[1][robot]
    total = np.stack([np.bincount(who, np.abs(x @ w - y)) for w in weights])
    return total, np.bincount(who)


def main() -> None:
    rng = np.random.default_rng(0)
    mixtures = rng.dirichlet(np.full(len(MEMBERS), 0.5), 1000)
    everything = np.vstack([np.full(len(MEMBERS), 1 / len(MEMBERS)), mixtures])  # 0: the champion
    gate = Fleet(fleet("gate_777", 40, 4000, 777))
    many = Fleet(DEVELOPMENT["dev_new_robots"])
    e, n = per_robot(gate, everything)
    seen = e.sum(1) / n.sum()
    total, count = per_robot(many, everything)
    real = total.sum(1) / count.sum()
    seen, real = seen[1:] - seen[0], real[1:] - real[0]  # difference to the champion, in hours

    rows = []
    for k in ATTEMPTS:
        fixed, true, honest, honest_true = [], [], [], []
        for _ in range(REPEATS):
            tried = rng.choice(len(mixtures), k, replace=False)
            best = tried[seen[tried].argmin()]
            fixed.append(seen[best])
            true.append(real[best])
            # new robots every time: 40 other ones out of the 400 for every attempt, and the
            # winner is measured once more on robots that nobody has used to pick it
            who = np.array([rng.choice(len(count), 80, replace=False) for _ in tried])
            a, b = who[:, :40], who[:, 40:]

            def gap(robots: np.ndarray, m: np.ndarray) -> np.ndarray:
                w = count[robots].sum(1)
                mine = np.take_along_axis(total[m + 1], robots, 1).sum(1)
                return (mine - total[0][robots].sum(1)) / w

            first = gap(a, tried).argmin()
            honest.append(gap(b, tried)[first])
            honest_true.append(real[tried[first]])
        rows.append({
            "attempts": k,
            "fixed_fleet_shows_h": float(np.mean(fixed)),
            "really_h": float(np.mean(true)),
            "new_robots_show_h": float(np.mean(honest)),
            "new_robots_really_h": float(np.mean(honest_true)),
        })  # fmt: skip
        print({a: round(v, 2) for a, v in rows[-1].items()})
    worse = real > 1.0
    old_gate = seen <= 0.02 * (e[0].sum() / n.sum())  # version 2: at most 2% more error
    save("v2/holdout-reuse", {
        "environment": environment(), "simulated": True,
        "gate_fleet": {"robots": 40, "hours": 4000, "seed": 777, "sha256": gate.sha256},
        "unit": "hours of mean absolute error in the last 30 days, minus that of the champion",
        "rows": rows,
        "mixtures_really_worse_by_1_h": int(worse.sum()),
        "of_these_pass_the_version_2_error_limit": int((worse & old_gate).sum()),
        "correlation_between_the_40_and_the_400_robots": float(np.corrcoef(seen, real)[0, 1]),
    })  # fmt: skip
    print("really worse by 1 h:", worse.sum(), "of which pass:", (worse & old_gate).sum(),
          "correlation", round(float(np.corrcoef(seen, real)[0, 1]), 3))  # fmt: skip


if __name__ == "__main__":
    main()
