"""Builds windows and labels from simulated run-to-failure histories.

Robots, not windows, are split into train / validation / test, so no test robot ever
contributes a sample to training. Normalisation statistics come from training robots only.
A `DatasetSpec` names a dataset completely: the same spec gives the same bytes, and
`fingerprint` proves it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, replace

import numpy as np
from pharmabot_features.pipeline import N_FEATURES, Normaliser, clean, summary
from pharmabot_sim.physics import FleetConfig, FleetSimulator
from pharmabot_sim.spec import N_CHANNELS, N_COMPONENTS, RISK_HORIZON_H, RUL_CAP_H, WINDOW

__all__ = ["N_FEATURES", "Normaliser", "summary"]
PAIR_GAP = 24  # hours between the two windows of a physics-consistency pair


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    robots: int
    hours: int
    seed: int | list[int]
    skip_hours: int = 0  # leave out the first hours, to test on a later period
    config: FleetConfig = field(default_factory=FleetConfig)


# part of every training fleet is maintained preventively, so censored lives are learned too
TRAINING = DatasetSpec("training", 240, 6000, 1234, config=FleetConfig(preventive_share=0.25))
# since PPI-1200 as many robots again are unlike the usual ones. They work less or more, at colder
# or warmer sites, because a model that has only seen one kind of fleet has to guess how fast parts
# wear in another one. Half of them have worked for 6,000 hours before the recording starts: when
# every robot begins with new parts, the only old parts a model ever sees are those that last
OPERATION = (
    # share of the usual work, site temperature in °C, hours worked before
    (1.0, 22, 6000), (0.7, 26, 0), (0.8, 18, 6000), (0.9, 30, 0), (1.1, 16, 6000),
    (1.2, 28, 0), (1.3, 20, 6000), (1.4, 24, 0), (1.5, 32, 6000), (1.45, 18, 0),
)  # fmt: skip
# robots that no weight is trained on: they turn raw answers into lives, ranges and risks. Some
# parts fail less than once per robot, and with 480 robots their ranges were up to 4 points off.
# Several fleets instead of one, because they can be simulated one after the other to save memory
CALIBRATION = tuple(
    DatasetSpec(f"calibration_{seed}", robots, 5000, seed)
    for robots, seed in ((480, 3001), (240, 3010), (240, 3011))
)
CALIBRATION_STRIDE = 24  # hours between two windows of a robot
BASE = DatasetSpec("new_robots", 40, 5000, 555)
SHIFTED: dict[str, tuple[str, DatasetSpec]] = {
    "new_robots": ("New robots, same conditions", BASE),
    "later": (
        "New robots, months later",
        replace(BASE, name="later", seed=556, skip_hours=6000, hours=9000),
    ),
    "heavy_use": (
        "35% more work",
        replace(BASE, name="heavy_use", seed=557, config=FleetConfig(workload_scale=1.35)),
    ),
    "hot_site": (
        "Site 8 °C warmer",
        replace(BASE, name="hot_site", seed=558, config=FleetConfig(site_temp_c=30)),
    ),
    "bad_sensors": (
        "Five times more sensor trouble",
        replace(
            BASE,
            name="bad_sensors",
            seed=559,
            config=FleetConfig(
                sensor_fault_rate_per_h=1 / 500, missing_rate=0.02, gap_rate_per_h=1 / 240
            ),
        ),
    ),
}


@dataclass
class History:
    channels: np.ndarray  # (robot, hour, channel) as received, NaN where missing
    age_h: np.ndarray  # (robot, hour, component)
    rul_h: np.ndarray  # (robot, hour, component), capped; a lower bound where censored
    censored: np.ndarray  # (robot, hour, component) the part was replaced before it failed
    damage: np.ndarray
    fault: np.ndarray  # (robot, hour)
    sensor_fault: np.ndarray  # (robot, hour)
    in_service: np.ndarray
    online: np.ndarray

    def replaced_near(self, robot: int, hours: slice) -> bool:
        return bool((np.diff(self.age_h[robot, hours], axis=0) < 0).any())


@dataclass
class Split:
    """Window end positions as (robot, hour) pairs into a History."""

    robot: np.ndarray
    hour: np.ndarray


def varied(robots: int, hours: int) -> list[DatasetSpec]:
    """Small fleets under the conditions of OPERATION, `robots` in total, `hours` recorded."""
    share = [len(part) for part in np.array_split(np.arange(robots), len(OPERATION))]
    return [
        replace(
            TRAINING,
            name=f"varied_{i}",
            robots=n,
            hours=hours + worked,
            skip_hours=worked,
            seed=1300 + i,
            config=replace(TRAINING.config, workload_scale=workload, site_temp_c=temperature),
        )
        for i, (n, (workload, temperature, worked)) in enumerate(zip(share, OPERATION, strict=True))
        if n
    ]


def simulate(spec: DatasetSpec) -> History:
    n = spec.robots
    sim = FleetSimulator(n, spec.seed, spec.config)
    # simulate past the end so that every kept sample has a known capped label
    total = spec.hours + int(RUL_CAP_H)
    ch = np.empty((n, total, N_CHANNELS), np.float32)
    age = np.empty((n, total, N_COMPONENTS), np.float32)
    dmg = np.empty_like(age)
    failed, replaced = np.zeros(age.shape, bool), np.zeros(age.shape, bool)
    fault, sensor = np.empty((n, total), np.int8), np.empty((n, total), np.int8)
    service, online = np.empty((n, total), bool), np.empty((n, total), bool)
    for t in range(total):
        s = sim.step()
        ch[:, t], age[:, t], dmg[:, t] = s.channels, s.age_h, s.damage
        failed[:, t], replaced[:, t] = s.failed, s.replaced
        fault[:, t], sensor[:, t] = s.fault, s.sensor_fault
        service[:, t], online[:, t] = s.in_service, s.online
    rul, cens = np.empty_like(age), np.zeros(age.shape, bool)
    nxt = np.full((n, N_COMPONENTS), RUL_CAP_H, np.float32)
    unknown = np.zeros((n, N_COMPONENTS), bool)
    for t in range(total - 1, -1, -1):
        nxt = np.where(failed[:, t], 0, np.minimum(nxt + 1, RUL_CAP_H))
        unknown &= ~failed[:, t] & (nxt < RUL_CAP_H)
        rul[:, t], cens[:, t] = nxt, unknown
        # a preventive replacement happens before the hour starts, so earlier hours saw only this
        nxt = np.where(replaced[:, t], 0, nxt)
        unknown |= replaced[:, t]
    k = slice(spec.skip_hours, spec.hours)
    arrays = (ch, age, rul, cens, dmg, fault, sensor, service, online)
    return History(*(a[:, k] for a in arrays))


def together(histories: list[History]) -> History:
    """Several fleets as one, robot after robot."""
    return History(
        *(np.concatenate([getattr(h, f.name) for h in histories]) for f in fields(History))
    )


def fingerprint(h: History) -> str:
    digest = hashlib.sha256()
    for a in (h.channels, h.age_h, h.rul_h):
        digest.update(np.nan_to_num(a, nan=-1).tobytes())
    return digest.hexdigest()


def describe(specs: list[DatasetSpec], h: History) -> dict:
    """What a dataset card needs."""
    return {
        "robots": len(h.channels),
        "fleets": [json.loads(json.dumps(asdict(spec))) for spec in specs],
        "sha256": fingerprint(h),
        "robot_hours": int(h.channels.shape[0] * h.channels.shape[1]),
        "missing_share": float(np.isnan(h.channels).mean()),
        "faulty_hours": float((h.fault >= 0).mean()),
        "broken_sensor_hours": float((h.sensor_fault >= 0).mean()),
        "repair_hours": float((~h.in_service).mean()),
        "failures": int((h.rul_h == 0).sum()),
        "censored_share": float(h.censored.mean()),
        "windows_under_30_days": float((h.rul_h < RUL_CAP_H).mean()),
    }


def split_robots(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    a, b = int(0.7 * n), int(0.85 * n)
    return order[:a], order[a:b], order[b:]


def windows(h: History, robots: np.ndarray, stride: int) -> Split:
    hours = np.arange(WINDOW + PAIR_GAP, h.channels.shape[1], stride)
    r, t = np.meshgrid(robots, hours, indexing="ij")
    # no prediction is made while a robot is being repaired or offline
    keep = h.in_service[r, t] & h.online[r, t]
    return Split(r[keep], t[keep])


def gather(features: np.ndarray, s: Split, shift: int = 0) -> np.ndarray:
    """(batch, WINDOW, features) windows ending at each split position."""
    offsets = np.arange(-WINDOW + 1, 1) - shift
    return features[s.robot[:, None], s.hour[:, None] + offsets]


@dataclass
class Labels:
    rul_h: np.ndarray
    fails: np.ndarray  # 1 when the part fails within the risk horizon
    known: np.ndarray  # the exact life is known (or known to exceed the cap)
    known_risk: np.ndarray  # it is known whether the part fails within the horizon


def labels(h: History, s: Split) -> Labels:
    rul, cens = h.rul_h[s.robot, s.hour], h.censored[s.robot, s.hour]
    fails = ((rul <= RISK_HORIZON_H) & ~cens).astype(np.float32)
    return Labels(rul, fails, ~cens, ~cens | (rul > RISK_HORIZON_H))


def join(parts: list[Labels]) -> Labels:
    """The labels of several fleets, one after the other."""
    return Labels(*(np.concatenate([getattr(y, f.name) for y in parts]) for f in fields(Labels)))


def cleaned(h: History):
    return clean(h.channels, axis=1)


def features(h: History, norm: Normaliser, robots: int = 40) -> np.ndarray:
    """What the models read of a fleet, (robot, hour, feature). A few robots at a time, because
    the steps in between need several times the memory of the result."""
    out = np.empty((*h.age_h.shape[:2], N_FEATURES), np.float32)
    for i in range(0, len(out), robots):
        k = slice(i, i + robots)
        out[k] = norm.features(clean(h.channels[k], axis=1), h.age_h[k])
    return out
