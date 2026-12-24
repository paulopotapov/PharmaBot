"""Population stability index: how different two histograms are, per channel."""

from __future__ import annotations

import numpy as np
from pharmabot_sim.spec import N_CHANNELS

FLOOR = 1e-3


def psi(values: np.ndarray, reference: dict) -> np.ndarray:
    """`values` is (samples, channels) with NaN for missing readings."""
    out = np.zeros(N_CHANNELS)
    for c in range(N_CHANNELS):
        x = values[:, c][~np.isnan(values[:, c])]
        if len(x) == 0:
            continue
        seen = np.bincount(np.digitize(x, reference["edges"][c]), minlength=10) / len(x)
        a, b = np.maximum(seen, FLOOR), np.maximum(reference["share"][c], FLOOR)
        out[c] = ((a - b) * np.log(a / b)).sum()
    return out
