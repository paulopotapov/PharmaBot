"""The final evaluation. It runs once.

    python benchmarks/validation/final.py

The robots of every fleet follow from the SHA-256 of protocol.json, which must be committed. The
script refuses to run when a file differs from the frozen one or when results exist, and it
writes down whatever comes out. Anybody can repeat it: delete the results and run it again.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
from common import RESULTS, environment, git, save, sha256
from develop import rounded
from freeze import PROTOCOL
from pharmabot_ml import assessment as A
from pharmabot_ml import dataset as ds
from pharmabot_ml.registry import identity
from pharmabot_mlops.evaluation import resources, sample, storable
from pharmabot_mlops.gate import judge_prognosis, limits, verdict
from served import served

# sums per robot and component, from which every published mean and interval can be repeated
KEPT = ("mae_last30d_h", "bias_final72h_h", "overestimate_rate", "coverage_last30d",
        "width_last30d_h", "interval_score_last30d_h", "interval_score_all_h",
        *[f"coverage_{r}" for r in A.RANGES])  # fmt: skip


def seed_of(protocol: str, fleet: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{protocol}:{fleet}".encode()).digest()[:8])


def spec_of(name: str, plan: dict, protocol: str) -> ds.DatasetSpec:
    keep = {k: v for k, v in plan.items() if k not in ("label", "gated", "config")}
    config = {k: tuple(v) if isinstance(v, list) else v for k, v in plan["config"].items()}
    return ds.DatasetSpec(
        name=f"final_{name}", seed=seed_of(protocol, name), config=ds.FleetConfig(**config), **keep
    )


def ready() -> tuple[str, dict]:
    if (RESULTS / "final/results.json").exists():
        raise SystemExit("the final evaluation has already run")
    if git("status", "--porcelain", "--", str(PROTOCOL)):
        raise SystemExit("commit protocol.json first")
    plan = json.loads(PROTOCOL.read_text())
    for name, frozen in plan["models"].items():
        if identity(*served(name)) != frozen:
            raise SystemExit(f"{name} is not the frozen model")
    if limits()["prognosis"] != plan["gates"]:
        raise SystemExit("gates.json is not what was frozen")
    return sha256(PROTOCOL), plan


def main() -> None:
    protocol, plan = ready()
    models = {n: served(n) for n in plan["models"]}
    out = {n: {"fleets": {}} for n in models}
    fleets = {}
    for i, (name, about) in enumerate(plan["fleets"].items()):
        spec = spec_of(name, about, protocol)
        h = ds.simulate(spec)
        fleets[name] = {"label": about["label"], "gated": about["gated"], "seed": str(spec.seed),
                        "robots": spec.robots, "sha256": ds.fingerprint(h)}  # fmt: skip
        draws = A.resamples(spec.robots, plan["resamples"], i)
        scores = {n: A.score(*m, h, plan["stride_h"]) for n, m in models.items()}
        spread = {n: A.distributions(s, draws) for n, s in scores.items()}
        for n, s in scores.items():
            out[n]["fleets"][name] = {"label": about["label"]} | rounded(
                A.summary(s)
                | {
                    "confidence_95": A.confidence(spread[n]),
                    "against_champion": A.paired(spread[n], spread[plan["reference"]]),
                    "against_candidate": A.paired(spread[n], spread[plan["candidate"]]),
                }
            )
            tables = {f"{k}/{part}": v.astype(np.float32) for k in KEPT
                      for part, v in zip(("sum", "windows"), s.tables[k], strict=True)}  # fmt: skip
            (RESULTS / "final").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(RESULTS / f"final/{n}-{name}.npz", **tables)
            if name == "new_robots":
                out[n]["resources"] = resources(models[n][0], sample(s, h, models[n][1]))
            row = out[n]["fleets"][name]
            print(f"{name:16} {n:18} bias {row['bias_final72h_h']:+6.1f} h  "
                  f"range holds {row['coverage_last30d']:.1%}", flush=True)  # fmt: skip
    for n, row in out.items():
        gated = {k: v for k, v in row["fleets"].items() if fleets[k]["gated"]}
        found = {"fleets": gated, "resources": row["resources"]}
        row["gate"] = verdict(judge_prognosis(found, plan["gates"]))
        row["frozen"] = plan["models"][n]
        print(n, "passes" if row["gate"]["passed"] else "fails", "|", row["gate"]["reason"])
    save("final/results", storable({
        "environment": environment(), "simulated": True, "protocol_sha256": protocol,
        "candidate": plan["candidate"], "reference": plan["reference"], "fleets": fleets,
        "models": out,
    }))  # fmt: skip


if __name__ == "__main__":
    main()
