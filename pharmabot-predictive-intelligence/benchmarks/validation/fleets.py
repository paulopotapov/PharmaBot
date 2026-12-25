"""The fleets of the validation study, and what each one may be used for. All are simulated.

    role         seeds                       used to
    training     1234, the version 2 fleet   fit weights; its validation robots stop training early
    calibration  3001, 3010, 3011            fit corrections of the point forecast and ranges
    trials       3002 to 3006, 3014, 3015    find out whether other robots should join them
    development  3101 to 3105                compare methods and choose the champion
    final        hash of the frozen protocol judge once, after every choice is made

The version 2 test robots and its shifted fleets (seeds 555 to 559) have already been reported,
so they are no longer independent. They are scored only after the freeze, for comparison.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARTIFACTS, ROOT
from pharmabot_features.pipeline import Normaliser
from pharmabot_ml import dataset as ds
from pharmabot_ml.combine import run
from pharmabot_sim.physics import FleetConfig

CACHE = ROOT / "machine-learning/build/validation"
STRIDE = 24
MEMBERS = ("lstm", "lstm_physics", "gru", "tcn", "transformer", "survival", "gbm")
TROUBLE = {"sensor_fault_rate_per_h": 1 / 500, "missing_rate": 0.02, "gap_rate_per_h": 1 / 240}


def fleet(name: str, robots: int, hours: int, seed: int, skip: int = 0, **config) -> ds.DatasetSpec:
    return ds.DatasetSpec(name, robots, hours, seed, skip, FleetConfig(**config))


# the product is calibrated on these
CALIBRATION = {f"cal_{f.seed}": replace(f, name=f"cal_{f.seed}") for f in ds.CALIBRATION}
# half as many again that had worked for 5,000 hours: would they help the forecasts of old parts?
OLDER = {
    f.name: f for f in (fleet(f"cal_{seed}", 240, 10_000, seed, skip=5000) for seed in (3014, 3015))
}
# these leave it a little, to find out whether that prepares the ranges for stronger changes
CHANGED = {
    f.name: f
    for f in (
        fleet("cal_light_use", 96, 5000, 3002, workload_scale=0.85),
        fleet("cal_busy", 96, 5000, 3003, workload_scale=1.15),
        fleet("cal_warm", 96, 5000, 3004, site_temp_c=26),
        fleet("cal_later", 96, 7000, 3005, skip=4000),
        fleet("cal_sensors", 96, 5000, 3006, sensor_fault_rate_per_h=1 / 1000, missing_rate=0.01),
    )
}


def conditions(prefix: str, robots: int, shifted: int, seeds: list[int]) -> dict:
    """The five conditions of version 2, with other robots."""
    base = fleet(f"{prefix}_new_robots", robots, 5000, seeds[0])
    return {
        f.name: f
        for f in (
            base,
            fleet(f"{prefix}_later", shifted, 9000, seeds[1], skip=6000),
            fleet(f"{prefix}_heavy_use", shifted, 5000, seeds[2], workload_scale=1.35),
            fleet(f"{prefix}_hot_site", shifted, 5000, seeds[3], site_temp_c=30),
            fleet(f"{prefix}_bad_sensors", shifted, 5000, seeds[4], **TROUBLE),
        )
    }


DEVELOPMENT = conditions("dev", 400, 150, [3101, 3102, 3103, 3104, 3105])
ALL = CALIBRATION | OLDER | CHANGED | DEVELOPMENT
VERSION_2 = {f"v2_{k}": replace(s, name=f"v2_{k}") for k, (_, s) in ds.SHIFTED.items()}


def registry() -> dict[str, dict]:
    models = json.loads((ARTIFACTS / "registry.json").read_text())["models"]
    return {m["name"]: m for m in models if m["task"] == "prognosis"}


def model_file(name: str) -> Path:
    """`gru` is the shipped file of version 2, `gru_varied` the one trained on varied robots."""
    if name.endswith("_varied"):
        return ROOT / f"machine-learning/build/prognosis-{name.removesuffix('_varied')}.onnx"
    return ARTIFACTS / f"{name}.onnx"


class Fleet:
    """One simulated fleet: windows, labels and the raw answers of every model, kept on disk."""

    def __init__(self, spec: ds.DatasetSpec):
        self.spec, self.folder = spec, CACHE / spec.name
        self.folder.mkdir(parents=True, exist_ok=True)
        self._x = None
        file = self.folder / "labels.npz"
        if not file.exists():
            h = ds.simulate(spec)
            s = ds.windows(h, np.arange(spec.robots), STRIDE)
            y = ds.labels(h, s)
            np.savez(
                file, robot=s.robot, hour=s.hour, rul_h=y.rul_h, fails=y.fails, known=y.known,
                known_risk=y.known_risk, sha256=ds.fingerprint(h),
            )  # fmt: skip
            self._features(h)
        z = np.load(file)
        self.split = ds.Split(z["robot"], z["hour"])
        self.y = ds.Labels(z["rul_h"], z["fails"], z["known"], z["known_risk"])
        self.sha256 = str(z["sha256"])

    def _features(self, h: ds.History) -> None:
        # every model has the same normaliser, that of the usual training robots
        norm = Normaliser.from_json(registry()["hybrid"]["meta"]["normaliser"])
        self._x = norm.features(ds.cleaned(h), h.age_h)

    @property
    def x(self) -> np.ndarray:
        if self._x is None:
            self._features(ds.simulate(self.spec))
        return self._x

    def windows(self, i: int, n: int = 8192) -> np.ndarray:
        return ds.gather(self.x, ds.Split(self.split.robot[i : i + n], self.split.hour[i : i + n]))

    def keep(self, name: str, compute) -> np.ndarray:
        """`compute(windows)` for every window, computed once and then read from disk."""
        file = self.folder / f"{name}.npy"
        if not file.exists():
            parts = [compute(self.windows(i)) for i in range(0, len(self.split.hour), 8192)]
            np.save(file, np.concatenate(parts).astype(np.float32))
        return np.load(file)

    @property
    def age(self) -> np.ndarray:
        """Hours that every part had worked at the end of its window."""
        file = self.folder / "age.npy"
        if not file.exists():
            np.save(file, ds.simulate(self.spec).age_h[self.split.robot, self.split.hour])
        return np.load(file)

    def raw(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Remaining life as a share of the cap, clipped as when averaged, and raw risk. Kept under
        the hash of the file, so that a model trained again never meets old answers."""
        blob = model_file(name).read_bytes()
        tag = hashlib.sha256(blob).hexdigest()[:8]
        both = self.keep(f"{name}-{tag}", lambda w: np.stack(run(blob, w), -1))
        return np.clip(both[..., 0], 0, 1), both[..., 1]

    def mean(self, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        """What the graph that averages these models answers."""
        parts = [self.raw(n) for n in names]
        return np.mean([p[0] for p in parts], 0), np.mean([p[1] for p in parts], 0)


if __name__ == "__main__":
    # simulates and scores every development fleet, so that the studies only read files
    for spec in (ALL[name] for name in sys.argv[1:] or ALL):
        one = Fleet(spec)
        for member in MEMBERS:
            one.raw(member)
        print(spec.name, spec.robots, "robots,", len(one.split.hour), "windows", flush=True)
