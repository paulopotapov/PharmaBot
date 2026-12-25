"""Trains models and puts them into the shipped registry.

    python -m pharmabot_ml.cli train gru --seed 0   one model or baseline -> build/
    python -m pharmabot_ml.cli ship gru             build/ -> artifacts/, as the new champion

`make train` gives the shipped champion again, weight for weight. Steps are separate processes so
they can run in parallel. The other models of the registry are those of version 2.0.0, and the
code of that release gives them again (see docs/validation/verification-report.md).

Which model to ship is not decided here. docs/validation/model-decision.md records how the
champion was chosen, and benchmarks/validation/ holds the scripts and raw results behind it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from pharmabot_sim.spec import COMPONENT_KEYS

from . import dataset as ds
from .combine import average
from .models import PROGNOSIS_MODELS
from .registry import (
    anomaly_record,
    baseline_record,
    graph_record,
    identity,
    load,
    prognosis_record,
    save,
)
from .train import (
    BASELINES,
    Data,
    TrainConfig,
    fit_weights,
    score_graph,
    train_anomaly,
    train_gbm,
    train_prognosis,
)

ROOT = Path(__file__).resolve().parent.parent
NETWORKS = list(PROGNOSIS_MODELS)
# built from finished members, so they are trained last. In the mixture every component has its
# own weights, in the others all members count the same
AVERAGES = {
    "mixture": ["gru", "gbm"],
    "pair": ["gru", "gbm"],
    "ensemble": NETWORKS,
    "hybrid": [*NETWORKS, "gbm"],
}
BUILD, ARTIFACTS = ROOT / "build", ROOT / "artifacts"
FINAL = ROOT.parent / "benchmarks/results/validation/final/results.json"


def train(name: str, robots: int | None, epochs: int, threads: int, seed: int) -> None:
    torch.set_num_threads(threads)
    # the autoencoder learns how robots behave under usual conditions, the others also need to
    # know how fast parts wear in unusual ones
    varied = name != "autoencoder"
    cfg = TrainConfig(epochs=epochs, seed=seed)
    cfg.robots = robots or (cfg.robots if varied else ds.TRAINING.robots)
    data = Data(cfg.robots, cfg.hours, cfg.stride, varied)
    BUILD.mkdir(exist_ok=True)
    if varied:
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
        members = AVERAGES[name]
        blobs = [load(BUILD, f"prognosis-{m}")["onnx"] for m in members]
        weights = fit_weights(blobs, data.norm) if name == "mixture" else None
        blob = average(blobs, weights)
        records = [graph_record(name, {"onnx": blob, **score_graph(blob, data)}, data)]
        records[0]["meta"]["members"] = members
        if weights is not None:
            records[0]["meta"]["weights"] = {
                c: dict(zip(members, w.round(3).tolist(), strict=True))
                for c, w in zip(COMPONENT_KEYS, weights.T, strict=True)
            }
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


def ship(name: str) -> None:
    """Adds a model to the registry as the new champion, if exactly this model passed the final
    evaluation. Every other file stays byte for byte; the one that served until now is archived,
    so that it can come back."""
    record = load(BUILD, f"prognosis-{name}")
    label = f"{name}_varied"  # version 2 has a model of the same kind
    judged = json.loads(FINAL.read_text())["models"].get(label)
    if not judged or judged["frozen"] != identity(record["onnx"], record["meta"]):
        raise SystemExit(f"{label} was not part of the final evaluation")
    if not judged["gate"]["passed"]:
        raise SystemExit(f"{label} failed the final evaluation: {judged['gate']['reason']}")
    record["meta"]["final_evaluation"] = judged["gate"]
    (ARTIFACTS / f"{label}.onnx").write_bytes(record.pop("onnx"))
    file = ARTIFACTS / "registry.json"
    models = [m for m in json.loads(file.read_text())["models"] if m["name"] != label]
    for m in models:
        if m["task"] == "prognosis" and m["stage"] == "champion":
            m["stage"] = "archived"
    models.append(record | {"name": label, "file": f"{label}.onnx", "stage": "champion"})
    file.write_text(json.dumps({"models": models}, indent=1))
    (ARTIFACTS / "dataset.json").write_text((BUILD / "dataset.json").read_text())
    print("champion:", label)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("name", choices=[*PROGNOSIS_MODELS, *BASELINES, "gbm", "autoencoder", *AVERAGES])
    t.add_argument("--robots", type=int)
    t.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--seed", type=int, default=0)
    sub.add_parser("ship").add_argument("name")
    a = p.parse_args()
    if a.cmd == "train":
        train(a.name, a.robots, a.epochs, a.threads, a.seed)
    else:
        ship(a.name)


if __name__ == "__main__":
    main()
