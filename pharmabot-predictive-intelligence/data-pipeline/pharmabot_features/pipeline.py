"""Cleaning, resampling and features, vectorised over any number of robots.

Raw samples -> `to_grid` (one row per hour, gaps become NaN rows) -> `clean` (impossible and
stuck readings become NaN, short holes are filled forward) -> `Normaliser.features`.

Every step only looks backwards. The value at one hour depends on at most `WARMUP` earlier
hours, so serving gets the same features as training by reading that many extra rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pharmabot_sim.spec import CHANNEL_KEYS, CHANNELS, N_CHANNELS, N_COMPONENTS, WINDOW

FILL_LIMIT = 12  # hours a last good reading may stand in for a missing one
STUCK_AFTER = 4  # identical readings in a row before a sensor counts as stuck
WARMUP = FILL_LIMIT + STUCK_AFTER
AGE_SCALE_H = 5000.0
N_FEATURES = N_CHANNELS + N_COMPONENTS + 1  # channels, component ages, share of missing channels

LOW = np.array([c.low for c in CHANNELS])
HIGH = np.array([c.high for c in CHANNELS])
MAY_REPEAT = np.isin(CHANNEL_KEYS, ["ctrl_faults_ph"])  # a counter can honestly repeat


def impossible(channels: np.ndarray) -> np.ndarray:
    """Readings outside the physical range of their channel."""
    with np.errstate(invalid="ignore"):
        return (channels < LOW) | (channels > HIGH)


def stuck(channels: np.ndarray, axis: int) -> np.ndarray:
    """True from the `STUCK_AFTER`-th identical reading on.

    Zero is a robot at rest and 100% a full battery, so those may repeat.
    """
    x = np.moveaxis(channels, axis, 0)
    out = np.zeros(x.shape, bool)
    if len(x) >= STUCK_AFTER:
        same = x[1:] == x[:-1]
        run = np.lib.stride_tricks.sliding_window_view(same, STUCK_AFTER - 1, axis=0).all(-1)
        out[STUCK_AFTER - 1 :] = run & (x[STUCK_AFTER - 1 :] != 0) & (x[STUCK_AFTER - 1 :] < HIGH)
    out &= ~MAY_REPEAT
    return np.moveaxis(out, 0, axis)


def fill_forward(x: np.ndarray, axis: int, limit: int = FILL_LIMIT) -> np.ndarray:
    """Repeat the last valid value for at most `limit` steps."""
    x = np.moveaxis(x, axis, 0)
    valid = ~np.isnan(x)
    step = np.arange(len(x)).reshape(-1, *[1] * (x.ndim - 1))
    last = np.maximum.accumulate(np.where(valid, step, -1), axis=0)
    filled = np.take_along_axis(x, np.maximum(last, 0), axis=0)
    filled = np.where((last >= 0) & (step - last <= limit), filled, np.nan)
    return np.moveaxis(filled, 0, axis)


@dataclass
class Cleaned:
    channels: np.ndarray  # gaps filled where allowed, NaN elsewhere
    missing: np.ndarray  # share of channels without a trustworthy reading, per hour


def clean(channels: np.ndarray, axis: int = -2) -> Cleaned:
    """`channels` has the channel dimension last and time along `axis`."""
    axis %= channels.ndim
    x = np.where(impossible(channels) | stuck(channels, axis), np.nan, channels)
    return Cleaned(fill_forward(x, axis), np.isnan(x).mean(-1))


def to_grid(
    hours: np.ndarray, channels: np.ndarray, age_h: np.ndarray, in_service: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One row per operating hour between the first and last sample of one robot.

    Returns (hour, channels, age_h, in_service). Missing hours get NaN channels; ages keep
    counting and the service state is carried over.
    """
    keep = np.concatenate([[True], np.diff(hours) > 0])  # hours are sorted; drop repeats
    hours, channels, age_h, in_service = (a[keep] for a in (hours, channels, age_h, in_service))
    grid = np.arange(hours[0], hours[-1] + 1)
    source = np.searchsorted(hours, grid, side="right") - 1
    late = grid - hours[source]
    ch = channels[source].astype(np.float32, copy=True)
    ch[late > 0] = np.nan
    return grid, ch, age_h[source] + late[:, None], in_service[source]


@dataclass
class Normaliser:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, cleaned: np.ndarray) -> Normaliser:
        x = cleaned.reshape(-1, N_CHANNELS)
        return cls(np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6)

    @classmethod
    def from_json(cls, d: dict) -> Normaliser:
        return cls(np.array(d["mean"]), np.array(d["std"]))

    def to_json(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    def features(self, c: Cleaned, age_h: np.ndarray) -> np.ndarray:
        """Channels in standard deviations (unknown ones at the average), ages, missing share."""
        z = np.nan_to_num((c.channels - self.mean) / self.std, nan=0.0)
        return np.concatenate([z, age_h / AGE_SCALE_H, c.missing[..., None]], -1).astype(np.float32)

    def signals(self, c: Cleaned) -> np.ndarray:
        """Channels only, NaN where unknown, for the anomaly detector."""
        return ((c.channels - self.mean) / self.std).astype(np.float32)


def fill_window(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Anomaly windows (batch, WINDOW, channels): an unknown reading becomes the window average.

    Also returns which channels were complete. An incomplete one must not raise an alarm,
    because the detector would be judging our guess instead of the robot.
    """
    unknown = np.isnan(x)
    known = (~unknown).sum(1)
    mean = np.where(unknown, 0, x).sum(1) / np.maximum(known, 1)
    return np.where(unknown, mean[:, None], x).astype(np.float32), ~unknown.any(1)


def windows(features: np.ndarray) -> np.ndarray:
    """(time, features) -> (time - WINDOW + 1, WINDOW, features)"""
    return np.lib.stride_tricks.sliding_window_view(features, WINDOW, axis=0).transpose(0, 2, 1)


def summary(x: np.ndarray) -> np.ndarray:
    """Window statistics for the classical models: level, spread, peak, trend, ages, missing."""
    ch, age = x[..., :N_CHANNELS], x[:, -1, N_CHANNELS : N_CHANNELS + N_COMPONENTS]
    half = x.shape[1] // 2
    trend = ch[:, half:].mean(1) - ch[:, :half].mean(1)
    return np.concatenate([ch.mean(1), ch.std(1), ch.max(1), trend, age, x[..., -1:].mean(1)], 1)
