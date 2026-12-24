"""Takes training jobs from the database, trains, logs to MLflow and stores the candidate.

The new model and the champion are always scored on the same robots, unseen by both.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from dataclasses import replace

import onnxruntime as ort
import psycopg
import torch
from pharmabot_api.heartbeat import Heartbeat
from pharmabot_api.settings import settings
from pharmabot_ml import dataset as ds
from pharmabot_ml.registry import anomaly_record, prognosis_record
from pharmabot_ml.train import (
    Data,
    TrainConfig,
    score_anomaly_history,
    score_history,
    train_anomaly,
    train_prognosis,
)
from psycopg.types.json import Jsonb

from .gate import passes
from .tracking import log_run

ort.disable_telemetry_events()
log = logging.getLogger("trainer")
STALE = "3 minutes"


EVAL = replace(ds.BASE, name="gate", robots=40, hours=4000, seed=777)
FAULTY = replace(EVAL, name="gate_faults", config=ds.FleetConfig(fault_rate_per_h=1 / 300))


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
            record = prognosis_record(train_prognosis(cfg, data, progress), data)
        say("Comparing with the champion")
        champion = conn.execute(
            "SELECT onnx, meta FROM model_versions WHERE task = %s AND stage = 'champion'", (task,)
        ).fetchone()
        # robots that no training job ever sees, because their simulator seed is different
        fleet = ds.simulate(EVAL if task == "prognosis" else FAULTY)
        score = score_history if task == "prognosis" else score_anomaly_history
        new = record["metrics"]["shared_eval"] = score(record["onnx"], record["meta"], fleet)
        old = score(*champion, fleet) if champion else None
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
