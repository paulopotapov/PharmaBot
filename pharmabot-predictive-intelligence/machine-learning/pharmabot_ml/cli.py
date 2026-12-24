"""Reproduces the shipped models.

    python -m pharmabot_ml.cli train lstm --seed 0   one model or baseline -> build/
    python -m pharmabot_ml.cli bundle                picks champions, writes artifacts/

`make train` runs every step. Steps are separate processes so they can run in parallel.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import dataset as ds
from .combine import average
from .models import PROGNOSIS_MODELS
from .reference import with_drift_limits
from .registry import anomaly_record, baseline_record, graph_record, load, prognosis_record, save
from .train import (
    BASELINES,
    Data,
    TrainConfig,
    score_graph,
    train_anomaly,
    train_gbm,
    train_prognosis,
)

ROOT = Path(__file__).resolve().parent.parent
NETWORKS = list(PROGNOSIS_MODELS)
# averages are built from finished members, so they are trained last
AVERAGES = {"ensemble": NETWORKS, "hybrid": [*NETWORKS, "gbm"]}
BUILD, ARTIFACTS = ROOT / "build", ROOT / "artifacts"
SEEDED = ("mae_h", "mae_last30d_h", "risk_pr_auc", "brier", "interval_coverage_last30d")


def train(name: str, robots: int, epochs: int, threads: int, seed: int) -> None:
    torch.set_num_threads(threads)
    cfg = TrainConfig(robots=robots, epochs=epochs, seed=seed)
    data = Data(cfg.robots, cfg.hours, cfg.stride)
    BUILD.mkdir(exist_ok=True)
    (BUILD / "dataset.json").write_text(json.dumps(data.dataset, indent=1))

    def progress(point: dict) -> None:
        print(name, json.dumps(point), flush=True)

    t0 = time.time()
    if name == "autoencoder":
        result = train_anomaly(data, progress=progress)
        records = [anomaly_record(result, data)] + [
            baseline_record("anomaly", k, {"test": v})
            for k, v in result["report"].items()
            if k != "autoencoder"
        ]
    elif name in BASELINES:
        r = BASELINES[name](data)
        meta = {"params": r["params"]} if "params" in r else {}
        metrics = {"val": r["val"], "test": r["test"]}
        records = [baseline_record("prognosis", name, metrics, meta)]
    elif name == "gbm":
        records = [graph_record("gbm", train_gbm(data), data)]
    elif name in AVERAGES:
        blob = average([load(BUILD, f"prognosis-{m}")["onnx"] for m in AVERAGES[name]])
        records = [graph_record(name, {"onnx": blob, **score_graph(blob, data)}, data)]
        records[0]["meta"]["members"] = AVERAGES[name]
    else:
        cfg.model = name
        result = train_prognosis(cfg, data, progress)
        records = [prognosis_record(result, data)]
        if seed == 0:
            torch.save(result["model"].state_dict(), BUILD / f"{name}.pt")
    for r in records:
        # seed 0 is the shipped one, the others show how much luck is involved
        save(BUILD, r, "" if seed == 0 else f"-seed{seed}")
    print(f"{name} done in {time.time() - t0:.0f} s")


def seed_spread(name: str) -> dict | None:
    """Mean and standard deviation of the test metrics over training seeds."""
    files = sorted(BUILD.glob(f"prognosis-{name}-seed*.json"))
    if not files:
        return None
    runs = [
        json.loads(f.read_text())["metrics"]["test"]
        for f in [BUILD / f"prognosis-{name}.json", *files]
    ]
    return {"runs": len(runs)} | {
        k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs], ddof=1))]
        for k in SEEDED
    }


def bundle() -> None:
    """The champion is chosen on validation robots; test numbers are only reported."""
    stems = [
        f.stem
        for f in sorted(BUILD.glob("*.json"))
        if f.stem != "dataset" and "-seed" not in f.stem
    ]
    records = [load(BUILD, s) for s in stems]
    deployable = [r for r in records if r["task"] == "prognosis" and r["onnx"]]
    best = min(deployable, key=lambda r: r["metrics"]["val"]["mae_last30d_h"])
    ARTIFACTS.mkdir(exist_ok=True)
    for old in ARTIFACTS.glob("*.onnx"):
        old.unlink()
    out = []
    for r in records:
        if r["task"] == "prognosis" and (spread := seed_spread(r["name"])):
            r["metrics"]["seeds"] = spread
        blob = r.pop("onnx")
        if "reference" in r["meta"]:
            r["meta"]["reference"] = with_drift_limits(r["meta"]["reference"])
        if blob:
            r["file"] = f"{r['name']}.onnx"
            (ARTIFACTS / r["file"]).write_bytes(blob)
            r["stage"] = "champion" if r is best or r["task"] == "anomaly" else "archived"
        else:
            r["stage"] = "baseline"
        out.append(r)
    (ARTIFACTS / "registry.json").write_text(json.dumps({"models": out}, indent=1))
    dataset = json.loads((BUILD / "dataset.json").read_text())
    (ARTIFACTS / "dataset.json").write_text(json.dumps(dataset, indent=1))
    print("champion:", best["name"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("name", choices=[*PROGNOSIS_MODELS, *BASELINES, "gbm", "autoencoder", *AVERAGES])
    t.add_argument("--robots", type=int, default=ds.TRAINING.robots)
    t.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--seed", type=int, default=0)
    sub.add_parser("bundle")
    a = p.parse_args()
    if a.cmd == "train":
        train(a.name, a.robots, a.epochs, a.threads, a.seed)
    else:
        bundle()


if __name__ == "__main__":
    main()
