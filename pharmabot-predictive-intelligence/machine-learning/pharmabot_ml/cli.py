"""Reproduces the shipped models.

    python -m pharmabot_ml.cli train lstm        one model or baseline -> build/<name>.pkl
    python -m pharmabot_ml.cli bundle            picks champions, writes artifacts/

`make train` runs every step. Steps are separate processes so they can run in parallel.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import torch

from .combine import average
from .models import PROGNOSIS_MODELS
from .registry import anomaly_record, baseline_record, graph_record, prognosis_record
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
NETWORKS = ["lstm", "lstm_physics", "transformer"]
# averages are built from finished members, so they are trained last
AVERAGES = {"ensemble": NETWORKS, "hybrid": [*NETWORKS, "gbm"]}
BUILD, ARTIFACTS = ROOT / "build", ROOT / "artifacts"


def train(name: str, robots: int, epochs: int, threads: int) -> None:
    torch.set_num_threads(threads)
    cfg = TrainConfig(robots=robots, epochs=epochs)
    data = Data(cfg.robots, cfg.hours, cfg.stride)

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
        records = [baseline_record("prognosis", name, BASELINES[name](data))]
    elif name == "gbm":
        records = [graph_record("gbm", train_gbm(data), data)]
    elif name in AVERAGES:
        blobs = [pickle.loads((BUILD / f"{m}.pkl").read_bytes())[0]["onnx"] for m in AVERAGES[name]]
        blob = average(blobs)
        records = [graph_record(name, {"onnx": blob, **score_graph(blob, data)}, data)]
        records[0]["meta"]["members"] = AVERAGES[name]
    else:
        cfg.model = name
        records = [prognosis_record(train_prognosis(cfg, data, progress), data)]
    BUILD.mkdir(exist_ok=True)
    (BUILD / f"{name}.pkl").write_bytes(pickle.dumps(records))
    print(f"{name} done in {time.time() - t0:.0f} s")


def bundle() -> None:
    """The champion is chosen on validation robots; test numbers are only reported."""
    records = [r for f in sorted(BUILD.glob("*.pkl")) for r in pickle.loads(f.read_bytes())]
    deployable = [r for r in records if r["task"] == "prognosis" and r["onnx"]]
    best = min(deployable, key=lambda r: r["metrics"]["val"]["mae_last30d_h"])
    ARTIFACTS.mkdir(exist_ok=True)
    out = []
    for r in records:
        blob = r.pop("onnx")
        if blob:
            r["file"] = f"{r['name']}.onnx"
            (ARTIFACTS / r["file"]).write_bytes(blob)
            r["stage"] = "champion" if r is best or r["task"] == "anomaly" else "archived"
        else:
            r["stage"] = "baseline"
        out.append(r)
    (ARTIFACTS / "registry.json").write_text(json.dumps({"models": out}, indent=1))
    print("champion:", best["name"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("name", choices=[*PROGNOSIS_MODELS, *BASELINES, "gbm", "autoencoder", *AVERAGES])
    t.add_argument("--robots", type=int, default=TrainConfig.robots)
    t.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    t.add_argument("--threads", type=int, default=1)
    sub.add_parser("bundle")
    a = p.parse_args()
    if a.cmd == "train":
        train(a.name, a.robots, a.epochs, a.threads)
    else:
        bundle()


if __name__ == "__main__":
    main()
