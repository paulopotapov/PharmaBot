"""MLflow logging. Training still works when no tracking server is configured or reachable."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

log = logging.getLogger("tracking")
EXPERIMENT = "pharmabot"


def _flat(prefix: str, value: object) -> dict[str, float]:
    if isinstance(value, dict):
        out: dict[str, float] = {}
        for k, v in value.items():
            out |= _flat(f"{prefix}.{k}" if prefix else k, v)
        return out
    return {prefix: float(value)} if isinstance(value, int | float) else {}


def log_run(record: dict, params: dict) -> str | None:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return None
    try:
        import mlflow
        import onnx

        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=f"{record['task']}-{record['name']}") as run:
            mlflow.log_params(params | {"parameters": record["meta"].get("parameters")})
            mlflow.log_metrics(_flat("", record["metrics"]))
            for point in record["curve"]:
                step = point["epoch"]
                mlflow.log_metrics({k: v for k, v in point.items() if k != "epoch"}, step=step)
            if record["onnx"]:
                mlflow.onnx.log_model(
                    onnx.load_from_string(record["onnx"]),
                    name="model",
                    registered_model_name=f"pharmabot-{record['task']}",
                )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "serving_meta.json"
                import json

                path.write_text(json.dumps(record["meta"], indent=1))
                mlflow.log_artifact(str(path))
            return run.info.run_id
    except Exception:
        log.exception("MLflow logging failed, the model is still stored in the registry table")
        return None
