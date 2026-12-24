"""Shared pieces of the validation scripts: paths, provenance and comparisons."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "machine-learning/artifacts"
RESULTS = ROOT / "benchmarks/results/validation"
BASELINE = "00735b752eb3b0d20a62e02ae22865453b1a3de4"  # version 2.0.0, as accepted

PACKAGES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "torch",
    "onnx",
    "onnxruntime",
    "skl2onnx",
    "onnxscript",
)


def git(*args: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def environment() -> dict:
    """Where and with what a result was measured."""
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu_name(),
        "cores": os.cpu_count(),
        "packages": {p: importlib.metadata.version(p) for p in PACKAGES},
    }


def save(name: str, data: dict) -> Path:
    file = RESULTS / f"{name}.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {file.relative_to(ROOT)}")
    return file


def leaves(value: object, prefix: str = "") -> dict[str, float]:
    """Every number of a nested structure under a dotted name; lists are skipped."""
    if isinstance(value, dict):
        out: dict[str, float] = {}
        for k, v in value.items():
            out |= leaves(v, f"{prefix}.{k}" if prefix else str(k))
        return out
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating | np.integer):
        return {}
    return {prefix: float(value)}


def compare(published: object, measured: object) -> dict:
    """Largest difference between two sets of numbers, and which number it is."""
    a, b = leaves(published), leaves(measured)
    shared = sorted(a.keys() & b.keys())
    gaps = {k: abs(a[k] - b[k]) for k in shared}
    worst = max(gaps, key=gaps.get) if gaps else None
    return {
        "numbers_compared": len(shared),
        "missing": sorted(a.keys() - b.keys()),
        "largest_difference": gaps[worst] if worst else None,
        "at": worst,
        "identical": bool(gaps) and max(gaps.values()) == 0,
    }
