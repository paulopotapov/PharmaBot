"""Shared pieces of the validation scripts: paths, provenance and comparisons."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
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
        ["git", *args],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bare(file: Path) -> tuple[bytes, dict[str, np.ndarray]]:
    """An ONNX graph without the debug notes of the exporter, which name folders of the machine
    that trained it, and its weights."""
    import onnx

    model = onnx.load(file)
    g = model.graph
    parts = [g.node, g.value_info, g.input, g.output, g.initializer, model.functions,
             *(f.node for f in model.functions)]  # fmt: skip
    for noted in [model, model.graph, *(item for part in parts for item in part)]:
        del noted.metadata_props[:]
    weights = {i.name: onnx.numpy_helper.to_array(i) for i in model.graph.initializer}
    return model.SerializeToString(deterministic=True), weights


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


PAIR = re.compile(r"\[\s+([^][{}]{1,60}?)\s+\]")


def save(name: str, data: dict) -> Path:
    file = RESULTS / f"{name}.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    # an interval stays on one line
    text = PAIR.sub(lambda m: f"[{' '.join(m[1].split())}]", json.dumps(data, indent=1))
    file.write_text(text + "\n")
    print(f"wrote {file.relative_to(ROOT)}")
    return file


ROUNDED = ("scatter", "reliability")  # drawn points, already rounded when they were stored


def leaves(value: object, prefix: str = "") -> dict[str, float]:
    """Every number of a nested structure under a dotted name."""
    if isinstance(value, dict | list):
        pairs = value.items() if isinstance(value, dict) else enumerate(value)
        out: dict[str, float] = {}
        for k, v in pairs:
            if k not in ROUNDED:
                out |= leaves(v, f"{prefix}.{k}" if prefix else str(k))
        return out
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating | np.integer):
        return {}
    return {prefix: float(value)}


def in_hours(name: str) -> bool:
    return any(part.endswith("_h") or part in ("low", "high") for part in name.split("."))


def compare(published: object, measured: object) -> dict:
    """Largest difference between two sets of numbers, apart for hours and for everything else,
    and which number it is."""
    a, b = leaves(published), leaves(measured)
    shared = sorted(a.keys() & b.keys())
    gaps = {k: abs(a[k] - b[k]) for k in shared}
    out: dict = {
        "numbers_compared": len(shared),
        "missing": sorted(a.keys() - b.keys()),
        "identical": bool(gaps) and max(gaps.values()) == 0,
    }
    for unit, wanted in (("hours", True), ("shares", False)):
        part = {k: v for k, v in gaps.items() if in_hours(k) == wanted}
        worst = max(part, key=part.get) if part else None
        out[unit] = {"largest_difference": part[worst] if worst else 0.0, "at": worst}
    return out
