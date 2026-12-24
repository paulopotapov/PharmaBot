"""Turns training results into deployable records: ONNX bytes, serving metadata and metrics.

Records are stored as JSON plus an ONNX file. Nothing here is unpickled, so loading a model can
never run code.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from . import dataset as ds
from .export import to_onnx
from .reference import with_drift_limits
from .train import Data

# what turns the numbers of an ONNX file into answers
SHAPING = ("normaliser", "life_table", "intervals", "calibration", "threshold", "channel_scale")


def identity(blob: bytes, meta: dict) -> dict[str, str]:
    """Two models with the same identity give the same answers."""
    rest = json.dumps({k: meta[k] for k in SHAPING if k in meta}, sort_keys=True)
    return {
        "onnx_sha256": sha256(blob).hexdigest(),
        "serving_sha256": sha256(rest.encode()).hexdigest(),
    }


def serving_meta(result: dict, data: Data) -> dict:
    """Everything inference needs besides the network itself."""
    return {
        "normaliser": data.norm.to_json(),
        "life_table": result["life_table"],
        "calibration": result["calibration"],
        "calibrated_on": [asdict(spec) for spec in ds.CALIBRATION],
        "reference": with_drift_limits(data.reference),
        "dataset": data.dataset["sha256"],
    }


def prognosis_record(result: dict, data: Data) -> dict:
    return {
        "task": "prognosis",
        "name": result["config"]["model"],
        "onnx": to_onnx(result["model"]),
        "meta": serving_meta(result, data)
        | {
            "config": result["config"],
            "parameters": result["parameters"],
            "train_seconds": round(result["train_seconds"]),
        },
        "metrics": {"val": result["val"], "test": result["test"]},
        "curve": result["curve"],
    }


def graph_record(name: str, result: dict, data: Data) -> dict:
    """For models that exist only as ONNX: gradient boosting and averages."""
    return {
        "task": "prognosis",
        "name": name,
        "onnx": result["onnx"],
        "meta": serving_meta(result, data),
        "metrics": {"val": result["val"], "test": result["test"]},
        "curve": [],
    }


def anomaly_record(result: dict, data: Data) -> dict:
    return {
        "task": "anomaly",
        "name": "autoencoder",
        "onnx": to_onnx(result["model"]),
        "meta": {
            "normaliser": data.norm.to_json(),
            "dataset": data.dataset["sha256"],
            "channel_scale": result["channel_scale"],
            "threshold": result["threshold"],
            "parameters": result["parameters"],
            "train_seconds": round(result["train_seconds"]),
            "test_windows": result["test_windows"],
            "test_fault_windows": result["test_fault_windows"],
        },
        "metrics": {"test": result["report"]["autoencoder"]},
        "curve": result["curve"],
    }


def baseline_record(task: str, name: str, metrics: dict, meta: dict | None = None) -> dict:
    return {
        "task": task,
        "name": name,
        "onnx": None,
        "meta": meta or {},
        "metrics": metrics,
        "curve": [],
    }


def save(folder: Path, record: dict, tag: str = "") -> None:
    folder.mkdir(exist_ok=True)
    stem = f"{record['task']}-{record['name']}{tag}"
    plain = {k: v for k, v in record.items() if k != "onnx"}
    if record["onnx"]:
        (folder / f"{stem}.onnx").write_bytes(record["onnx"])
    (folder / f"{stem}.json").write_text(json.dumps(plain, indent=1))


def load(folder: Path, stem: str) -> dict:
    record = json.loads((folder / f"{stem}.json").read_text())
    blob = folder / f"{stem}.onnx"
    return record | {"onnx": blob.read_bytes() if blob.exists() else None}
