"""Builds windows and labels from simulated run-to-failure histories.

Robots, not windows, are split into train / validation / test, so no test robot ever
contributes a sample to training. Normalisation statistics come from training robots only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pharmabot_sim.physics import FleetSimulator
from pharmabot_sim.spec import N_CHANNELS, N_COMPONENTS, RISK_HORIZON_H, RUL_CAP_H, WINDOW

AGE_SCALE_H = 5000.0
N_FEATURES = N_CHANNELS + N_COMPONENTS
PAIR_GAP = 24  # hours between the two windows of a physics-consistency pair


@dataclass
class History:
    channels: np.ndarray  # (robot, hour, channel)
    age_h: np.ndarray  # (robot, hour, component)
    rul_h: np.ndarray  # (robot, hour, component), capped
    damage: np.ndarray
    fault: np.ndarray  # (robot, hour)
    in_service: np.ndarray


@dataclass
class Split:
    """Window end positions as (robot, hour) pairs into a History."""

    robot: np.ndarray
    hour: np.ndarray


def simulate(n_robots: int, hours: int, seed: int) -> History:
    sim = FleetSimulator(n_robots, seed=seed)
    # simulate past the end so that every kept sample has a known capped label
    tail = int(RUL_CAP_H)
    total = hours + tail
    ch = np.empty((n_robots, total, N_CHANNELS), np.float32)
    age = np.empty((n_robots, total, N_COMPONENTS), np.float32)
    dmg = np.empty_like(age)
    failed = np.zeros(age.shape, bool)
    fault = np.empty((n_robots, total), np.int8)
    service = np.empty((n_robots, total), bool)
    for t in range(total):
        s = sim.step()
        ch[:, t], age[:, t], dmg[:, t] = s.channels, s.age_h, s.damage
        failed[:, t], fault[:, t], service[:, t] = s.failed, s.fault, s.in_service
    rul = np.empty_like(age)
    nxt = np.full((n_robots, N_COMPONENTS), RUL_CAP_H, np.float32)
    for t in range(total - 1, -1, -1):
        nxt = np.where(failed[:, t], 0, np.minimum(nxt + 1, RUL_CAP_H))
        rul[:, t] = nxt
    k = slice(0, hours)
    return History(ch[:, k], age[:, k], rul[:, k], dmg[:, k], fault[:, k], service[:, k])


def split_robots(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    a, b = int(0.7 * n), int(0.85 * n)
    return order[:a], order[a:b], order[b:]


def windows(h: History, robots: np.ndarray, stride: int) -> Split:
    hours = np.arange(WINDOW + PAIR_GAP, h.channels.shape[1], stride)
    r, t = np.meshgrid(robots, hours, indexing="ij")
    keep = h.in_service[r, t]  # no prediction is made while a robot is being repaired
    return Split(r[keep], t[keep])


@dataclass
class Normaliser:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, h: History, robots: np.ndarray) -> Normaliser:
        x = h.channels[robots].reshape(-1, N_CHANNELS)
        return cls(x.mean(0), x.std(0) + 1e-6)

    def features(self, channels: np.ndarray, age_h: np.ndarray) -> np.ndarray:
        """Concatenate normalised channels and component ages along the last axis."""
        return np.concatenate([(channels - self.mean) / self.std, age_h / AGE_SCALE_H], -1).astype(
            np.float32
        )

    def to_json(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "age_scale_h": AGE_SCALE_H}


def gather(features: np.ndarray, s: Split, shift: int = 0) -> np.ndarray:
    """(batch, WINDOW, features) windows ending at each split position."""
    offsets = np.arange(-WINDOW + 1, 1) - shift
    return features[s.robot[:, None], s.hour[:, None] + offsets]


def labels(h: History, s: Split) -> tuple[np.ndarray, np.ndarray]:
    rul = h.rul_h[s.robot, s.hour]
    return rul, (rul <= RISK_HORIZON_H).astype(np.float32)


def summary_features(x: np.ndarray) -> np.ndarray:
    """Hand-made window statistics for the classical baselines."""
    ch, age = x[..., :N_CHANNELS], x[:, -1, N_CHANNELS:]
    half = x.shape[1] // 2
    return np.concatenate(
        [ch.mean(1), ch.std(1), ch.max(1), ch[:, half:].mean(1) - ch[:, :half].mean(1), age], 1
    )
