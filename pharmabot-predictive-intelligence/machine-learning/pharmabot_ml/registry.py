"""Turns training results into deployable records: ONNX bytes, serving metadata and metrics."""

from __future__ import annotations

from .export import to_onnx
from .train import Data


def prognosis_record(result: dict, data: Data) -> dict:
    return {
        "task": "prognosis",
        "name": result["config"]["model"],
        "onnx": to_onnx(result["model"]),
        "meta": {
            "normaliser": data.norm.to_json(),
            "intervals": result["intervals"],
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
        "meta": {"normaliser": data.norm.to_json(), "intervals": result["intervals"]},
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


def baseline_record(task: str, name: str, metrics: dict) -> dict:
    return {"task": task, "name": name, "onnx": None, "meta": {}, "metrics": metrics, "curve": []}
