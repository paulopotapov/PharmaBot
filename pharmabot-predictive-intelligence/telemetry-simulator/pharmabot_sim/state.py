"""Saves a running fleet as plain arrays plus JSON, so that loading it can never run code."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .physics import FleetConfig, FleetSimulator

VERSION = 2


def save(sim: FleetSimulator, path: Path) -> None:
    arrays = {k: v for k, v in vars(sim).items() if isinstance(v, np.ndarray)}
    header = {
        "version": VERSION,
        "n": sim.n,
        "hour": sim.hour,
        "config": asdict(sim.config),
        "random": sim.rng.bit_generator.state,
    }
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, header=np.array(json.dumps(header)), **arrays)
    tmp.replace(path)


def load(path: Path) -> FleetSimulator | None:
    """None when there is no usable file; the caller then starts a new fleet."""
    try:
        with np.load(path, allow_pickle=False) as data:
            header = json.loads(str(data["header"]))
            if header["version"] != VERSION:
                return None
            config = header["config"]
            config["profiles"] = tuple(config["profiles"])
            sim = FleetSimulator(header["n"], config=FleetConfig(**config))
            for k in data.files:
                if k != "header":
                    if data[k].shape != getattr(sim, k).shape:
                        return None
                    setattr(sim, k, data[k])
            sim.hour = header["hour"]
            sim.rng.bit_generator.state = header["random"]
            return sim
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
