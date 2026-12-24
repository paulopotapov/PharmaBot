"""Measures a candidate and the champion on robots that did not exist before.

A fixed test fleet wears out: whoever tries often enough ends up with a model that suits exactly
those robots. Here every model gets its own fleets, and their seed is the hash of the finished
model. Nobody can aim a training at robots that only exist once it is over, any other model meets
other robots, and the same model meets the same ones again, so asking twice does not help and
anyone can repeat the measurement.

Both models see the same robots. Differences are judged by resampling whole robots.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
from pharmabot_ml import assessment
from pharmabot_ml import dataset as ds
from pharmabot_ml.registry import identity
from pharmabot_ml.train import score_anomaly_history

Served = tuple[bytes, dict]  # an ONNX file and its serving metadata
COMPARED = ("mae_last30d_h", "risk_pr_auc", "warned_a_day_ahead", "interval_score_all_h")


def seed_of(model: Served) -> int:
    text = json.dumps(identity(*model), sort_keys=True)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8])


def fleets(seed: int, size: dict) -> Iterator[tuple[str, str, ds.DatasetSpec]]:
    """New robots under normal conditions first, then the four changed ones."""
    for i, (name, (label, spec)) in enumerate(ds.SHIFTED.items()):
        robots = size["robots"] if name == "new_robots" else size["shifted_robots"]
        # the late fleet keeps its own hours, because it leaves out the first months
        hours = spec.hours if spec.skip_hours else size["hours"]
        yield name, label, replace(spec, robots=robots, hours=hours, seed=[seed, i])


def compare(
    new: Served, champion: Served | None, size: dict, progress: Callable[[str], None] = print
) -> dict:
    """Everything the gate looks at, as plain numbers."""
    out: dict = {"seed": seed_of(new), "fleets": {}}
    for name, label, spec in fleets(out["seed"], size):
        progress(f"Testing on robots made for this model: {label}")
        h = ds.simulate(spec)
        mine = assessment.score(*new, h, size["stride_h"])
        row = assessment.summary(mine) | {"label": label, "sha256": ds.fingerprint(h)}
        if champion:
            theirs = assessment.score(*champion, h, size["stride_h"])
            draws = assessment.resamples(len(mine.names), size["resamples"], 0)
            gaps = assessment.paired(*(assessment.distributions(s, draws) for s in (mine, theirs)))
            row["against_champion"] = {k: gaps[k] for k in COMPARED}
        out["fleets"][name] = row
        if name == "new_robots":
            out["resources"] = resources(new[0], sample(mine, h, new[1]))
    return out


def compare_anomaly(new: Served, champion: Served | None, size: dict) -> dict:
    """Both detectors on one new fleet with three times as many faults as usual."""
    seed = seed_of(new)
    config = ds.FleetConfig(fault_rate_per_h=1 / 300)
    spec = replace(ds.BASE, robots=size["shifted_robots"], hours=size["hours"], seed=[seed, 0],
                   config=config)  # fmt: skip
    h = ds.simulate(spec)
    return {
        "seed": seed,
        "sha256": ds.fingerprint(h),
        "new": score_anomaly_history(*new, h),
        "champion": score_anomaly_history(*champion, h) if champion else None,
    }


def storable(value: object) -> object:
    """JSON knows no NaN, the mean of nothing: a part that never failed in a small fleet."""
    if isinstance(value, dict):
        return {k: storable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [storable(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def sample(s: assessment.Scored, h: ds.History, meta: dict, n: int = 64) -> np.ndarray:
    """Real windows for the stopwatch: trees take other branches on random numbers."""
    pick = np.linspace(0, len(s.robot) - 1, n).astype(int)
    x = ds.Normaliser.from_json(meta["normaliser"]).features(ds.cleaned(h), h.age_h)
    return ds.gather(x, ds.Split(s.robot[pick], s.hour[pick]))


def resources(blob: bytes, windows: np.ndarray) -> dict:
    """What one thread needs, measured in a process of its own so that its memory is not shared."""
    with tempfile.TemporaryDirectory() as folder:
        file, data = Path(folder) / "model.onnx", Path(folder) / "windows.npy"
        file.write_bytes(blob)
        np.save(data, windows)
        command = [sys.executable, "-m", "pharmabot_mlops.stopwatch", str(file), str(data)]
        line = subprocess.run(command, capture_output=True, text=True, check=True).stdout  # noqa: S603
    return json.loads(line)
