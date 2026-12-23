"""Takes training jobs from the database, trains, logs to MLflow and stores the candidate.

The new model and the champion are always scored on the same robots, unseen by both.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time

import numpy as np
import onnxruntime as ort
import psycopg
import torch
from pharmabot_api.heartbeat import Heartbeat
from pharmabot_api.settings import settings
from pharmabot_ml import dataset as ds
from pharmabot_ml.combine import run
from pharmabot_ml.evaluate import anomaly_metrics, prognosis_metrics
from pharmabot_ml.registry import anomaly_record, prognosis_record
from pharmabot_ml.train import (
    Data,
    TrainConfig,
    anomaly_windows,
    predict,
    train_anomaly,
    train_prognosis,
)
from psycopg.types.json import Jsonb

from .gate import passes
from .tracking import log_run

ort.disable_telemetry_events()
log = logging.getLogger("trainer")
STALE = "3 minutes"
EVAL_ROBOTS, EVAL_HOURS, EVAL_SEED = 40, 4000, 777


class EvalFleet:
    """Robots that no training job ever sees, because their simulator seed is different."""

    def __init__(self) -> None:
        self.h = ds.simulate(EVAL_ROBOTS, EVAL_HOURS, EVAL_SEED)
        self.split = ds.windows(self.h, np.arange(EVAL_ROBOTS), 12)

    def score(self, model: torch.nn.Module, norm: ds.Normaliser) -> dict:
        view = Data.__new__(Data)
        view.h, view.x = self.h, norm.features(self.h.channels, self.h.age_h)
        rul, risk = predict(model, view, self.split)
        return prognosis_metrics(rul, risk, *ds.labels(self.h, self.split))


def score_onnx(fleet: EvalFleet, blob: bytes, meta: dict) -> dict:
    """Score the champion as it is deployed."""
    n = meta["normaliser"]
    norm = ds.Normaliser(np.array(n["mean"]), np.array(n["std"]))
    x = norm.features(fleet.h.channels, fleet.h.age_h)
    rul, risk = run(blob, ds.gather(x, fleet.split))
    return prognosis_metrics(
        np.clip(rul * ds.RUL_CAP_H, 0, ds.RUL_CAP_H), risk, *ds.labels(fleet.h, fleet.split)
    )


def score_anomaly_champion(data: Data, blob: bytes, meta: dict) -> dict:
    """Champion on the new model's own test robots, so both are judged on the same windows."""
    n = meta["normaliser"]
    windows, fault = anomaly_windows(data, data.test_r, 5)
    raw = windows * data.norm.std + data.norm.mean
    x = ((raw - np.array(n["mean"])) / np.array(n["std"])).astype(np.float32)
    session = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    (residual,) = session.run(None, {"window": x})
    score = (residual / np.array(meta["channel_scale"])).max(1)
    return anomaly_metrics(score, fault >= 0, meta["threshold"])


class Trainer:
    def __init__(self) -> None:
        self.url = settings().database_url
        self.stop = threading.Event()
        self.beat = Heartbeat(self.url, "trainer")

    def claim(self, conn: psycopg.Connection) -> tuple[int, dict] | None:
        # a job whose worker died is picked up again
        return conn.execute(
            "UPDATE training_jobs SET status = 'running', started_at = now(), "
            "heartbeat_at = now(), progress = '[]', message = NULL WHERE id = ("
            "  SELECT id FROM training_jobs WHERE status = 'queued' OR (status = 'running' "
            "    AND heartbeat_at < now() - %s::interval) "
            "  ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING id, config",
            (STALE,),
        ).fetchone()

    def execute(self, conn: psycopg.Connection, job: int, config: dict) -> None:
        def progress(point: dict) -> None:
            conn.execute(
                "UPDATE training_jobs SET progress = progress || %s, heartbeat_at = now() "
                "WHERE id = %s",
                (Jsonb([point]), job),
            )

        def say(text: str) -> None:
            conn.execute(
                "UPDATE training_jobs SET message = %s, heartbeat_at = now() WHERE id = %s",
                (text, job),
            )

        say("Simulating the training fleet")
        data = Data(config["robots"], 5000, 12)
        say("Training")
        if config["model"] == "autoencoder":
            task = "anomaly"
            record = anomaly_record(
                train_anomaly(data, config["epochs"], progress, config["seed"]), data
            )
        else:
            task = "prognosis"
            cfg = TrainConfig(
                model=config["model"],
                robots=config["robots"],
                hours=5000,
                stride=12,
                epochs=config["epochs"],
                learning_rate=config["learning_rate"],
                seed=config["seed"],
            )
            result = train_prognosis(cfg, data, progress)
            record = prognosis_record(result, data)
        say("Comparing with the champion")
        champion = conn.execute(
            "SELECT onnx, meta FROM model_versions WHERE task = %s AND stage = 'champion'", (task,)
        ).fetchone()
        if task == "prognosis":
            fleet = EvalFleet()
            new = record["metrics"]["shared_eval"] = fleet.score(result["model"], data.norm)
            old = score_onnx(fleet, *champion) if champion else None
        else:
            new = record["metrics"]["test"]
            old = score_anomaly_champion(data, *champion) if champion else None
        ok, reason = passes(task, new, old)
        record["meta"]["gate"] = {"passed": ok, "reason": reason, "champion": old}
        run_id = log_run(record, config)
        (mid,) = conn.execute(
            "INSERT INTO model_versions (task, name, stage, onnx, meta, metrics, curve, "
            "mlflow_run_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (
                task,
                record["name"],
                "candidate" if ok else "archived",
                record["onnx"],
                Jsonb(record["meta"]),
                Jsonb(record["metrics"]),
                Jsonb(record["curve"]),
                run_id,
            ),
        ).fetchone()
        verdict = "Ready to promote" if ok else "Kept out of production"
        conn.execute(
            "UPDATE training_jobs SET status = 'succeeded', finished_at = now(), "
            "model_id = %s, message = %s WHERE id = %s",
            (mid, f"{verdict}: {reason}", job),
        )

    def run(self) -> None:
        self.beat.start()
        while not self.stop.is_set():
            try:
                with psycopg.connect(self.url, autocommit=True) as conn:
                    claimed = self.claim(conn)
                    if claimed is None:
                        self.stop.wait(2)
                        continue
                    job, config = claimed
                    log.info("job %d started: %s", job, config)
                    t0 = time.monotonic()
                    try:
                        self.execute(conn, job, config)
                        log.info("job %d finished in %.0f s", job, time.monotonic() - t0)
                    except psycopg.OperationalError:
                        raise
                    except Exception as e:
                        log.exception("job %d failed", job)
                        conn.execute(
                            "UPDATE training_jobs SET status = 'failed', message = %s, "
                            "finished_at = now() WHERE id = %s",
                            (str(e)[:500], job),
                        )
                    self.beat.processed += 1
            except psycopg.OperationalError as e:
                log.warning("database unavailable, retrying: %s", e)
                self.stop.wait(3)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    torch.set_num_threads(int(os.environ.get("TRAIN_THREADS", "2")))
    svc = Trainer()
    for sig in (signal.SIGTERM, signal.SIGINT):
        # training cannot be interrupted midway; the stale-job rule hands it to the next worker
        signal.signal(sig, lambda *_: os._exit(0))
    svc.run()


if __name__ == "__main__":
    main()
