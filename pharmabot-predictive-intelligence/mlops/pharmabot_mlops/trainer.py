"""Takes training jobs from the database, trains, logs to MLflow and stores the candidate.

The new model and the champion are scored on the same robots, and every model gets its own ones
(see evaluation.py). The gate decides whether it may be offered for promotion.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import threading
import time
from collections.abc import Callable, Iterator

import onnxruntime as ort
import psycopg
import torch
from pharmabot_api.heartbeat import Heartbeat
from pharmabot_api.settings import settings
from pharmabot_ml.registry import anomaly_record, graph_record, prognosis_record
from pharmabot_ml.train import Data, TrainConfig, train_anomaly, train_gbm, train_prognosis
from psycopg.types.json import Jsonb

from .evaluation import Served, compare, compare_anomaly, storable
from .gate import judge_anomaly, judge_prognosis, limits, verdict
from .tracking import log_run

ort.disable_telemetry_events()
log = logging.getLogger("trainer")
STALE = "3 minutes"


def judge(record: dict, champion: Served | None, progress: Callable[[str], None] = print) -> None:
    """Adds the measurements on new robots and the verdict of the gate to a trained model."""
    gates, new = limits(), (record["onnx"], record["meta"])
    if record["task"] == "prognosis":
        found = compare(new, champion, gates["evaluation"], progress)
        record["metrics"]["shared_eval"] = storable(found["fleets"])
        checks = judge_prognosis(found, gates["prognosis"])
        evidence = {"resources": found["resources"]}
    else:
        found = compare_anomaly(new, champion, gates["evaluation"])
        record["metrics"]["shared_eval"] = found["new"]
        checks = judge_anomaly(found["new"], found["champion"], gates["anomaly"])
        evidence = {"champion": found["champion"]}
    record["meta"]["gate"] = verdict(checks) | evidence | {"seed": str(found["seed"])}


class Trainer:
    def __init__(self) -> None:
        self.url = settings().database_url
        self.stop = threading.Event()
        self.beat = Heartbeat(self.url, "trainer")

    def claim(self, conn: psycopg.Connection) -> tuple[int, dict] | None:
        # a job whose worker died is picked up again, see `alive`
        return conn.execute(
            "UPDATE training_jobs SET status = 'running', started_at = now(), "
            "heartbeat_at = now(), progress = '[]', message = NULL WHERE id = ("
            "  SELECT id FROM training_jobs WHERE status = 'queued' OR (status = 'running' "
            "    AND heartbeat_at < now() - %s::interval) "
            "  ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING id, config",
            (STALE,),
        ).fetchone()

    @contextlib.contextmanager
    def alive(self, job: int) -> Iterator[None]:
        """Tells the database that this process still works on the job. Growing trees or testing
        on many robots can take longer than STALE without anything to report."""
        done = threading.Event()

        def beat() -> None:
            while not done.wait(30):
                with contextlib.suppress(psycopg.OperationalError), psycopg.connect(self.url) as c:
                    c.execute("UPDATE training_jobs SET heartbeat_at = now() WHERE id = %s", (job,))

        threading.Thread(target=beat, daemon=True).start()
        try:
            yield
        finally:
            done.set()

    def execute(self, conn: psycopg.Connection, job: int, config: dict) -> None:
        def progress(point: dict) -> None:
            conn.execute(
                "UPDATE training_jobs SET progress = progress || %s WHERE id = %s",
                (Jsonb([point]), job),
            )

        def say(text: str) -> None:
            conn.execute("UPDATE training_jobs SET message = %s WHERE id = %s", (text, job))

        say("Simulating the training fleet")
        task = "anomaly" if config["model"] == "autoencoder" else "prognosis"
        data = Data(config["robots"], 5000, 12, varied=task == "prognosis")
        say("Training")
        if task == "anomaly":
            record = anomaly_record(
                train_anomaly(data, config["epochs"], progress, config["seed"]), data
            )
        elif config["model"] == "gbm":
            record = graph_record("gbm", train_gbm(data), data)
        else:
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
        del data  # the robots of the gate need the memory
        say("Comparing with the champion")
        champion = conn.execute(
            "SELECT onnx, meta FROM model_versions WHERE task = %s AND stage = 'champion'", (task,)
        ).fetchone()
        judge(record, champion, say)
        gate = record["meta"]["gate"]
        run_id = log_run(record, config)
        (mid,) = conn.execute(
            "INSERT INTO model_versions (task, name, stage, onnx, meta, metrics, curve, "
            "mlflow_run_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (
                task,
                record["name"],
                "candidate" if gate["passed"] else "archived",
                record["onnx"],
                Jsonb(record["meta"]),
                Jsonb(record["metrics"]),
                Jsonb(record["curve"]),
                run_id,
            ),
        ).fetchone()
        result = "Ready to promote" if gate["passed"] else "Kept out of production"
        conn.execute(
            "UPDATE training_jobs SET status = 'succeeded', finished_at = now(), "
            "model_id = %s, message = %s WHERE id = %s",
            (mid, f"{result}: {gate['reason']}", job),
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
                        with self.alive(job):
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
