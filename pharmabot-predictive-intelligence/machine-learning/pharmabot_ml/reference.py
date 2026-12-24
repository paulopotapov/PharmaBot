"""Drift limits: how far a small fleet strays from the training histogram when nothing changed."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from pharmabot_features.drift import psi
from pharmabot_sim.physics import FleetConfig, FleetSimulator
from pharmabot_sim.spec import N_CHANNELS

FLEETS, ROBOTS, HOURS = 150, 8, 900  # the size of the demo fleet and of the live drift window
QUANTILE = 0.99


@lru_cache(maxsize=1)
def _healthy_fleets() -> np.ndarray:
    sim = FleetSimulator(FLEETS * ROBOTS, 4321, FleetConfig(random_start=True))
    out = np.empty((HOURS, FLEETS * ROBOTS, N_CHANNELS), np.float32)
    for t in range(HOURS):
        s = sim.step()
        out[t] = np.where(s.in_service[:, None], s.channels, np.nan)
    return out.reshape(HOURS, FLEETS, ROBOTS, N_CHANNELS).transpose(1, 0, 2, 3)


def with_drift_limits(reference: dict) -> dict:
    if "psi_limit" in reference:
        return reference
    index = [psi(f.reshape(-1, N_CHANNELS), reference) for f in _healthy_fleets()]
    return reference | {"psi_limit": np.quantile(index, QUANTILE, 0).round(3).tolist()}
