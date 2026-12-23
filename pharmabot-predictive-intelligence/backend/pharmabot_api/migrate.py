"""Creates the schema and loads the seed models. Safe to run repeatedly and concurrently.

python -m pharmabot_api.migrate          migrate, then exit
python -m pharmabot_api.migrate --wait   only wait until somebody else has migrated
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import psycopg
from pharmabot_sim.spec import CHANNEL_KEYS
from psycopg.types.json import Jsonb

from .settings import settings

log = logging.getLogger("migrate")

CHANNEL_COLUMNS = ",\n  ".join(f"{k} real" for k in CHANNEL_KEYS)

TABLES = f"""
CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS robots (
  id text PRIMARY KEY,
  is_load boolean NOT NULL DEFAULT false,
  first_seen timestamptz NOT NULL DEFAULT now(),
  last_telemetry timestamptz NOT NULL
);
-- Separate from robots so that inference locks never block ingestion.
CREATE TABLE IF NOT EXISTS prediction_cursor (
  robot_id text PRIMARY KEY REFERENCES robots(id) ON DELETE CASCADE,
  predicted_until timestamptz NOT NULL DEFAULT 'epoch'
);
CREATE TABLE IF NOT EXISTS telemetry (
  time timestamptz NOT NULL,
  robot_id text NOT NULL,
  hour integer NOT NULL,
  in_service boolean NOT NULL,
  age_h real[] NOT NULL,
  {CHANNEL_COLUMNS},
  PRIMARY KEY (robot_id, time)
);
CREATE TABLE IF NOT EXISTS predictions (
  time timestamptz NOT NULL,
  robot_id text NOT NULL,
  component text NOT NULL,
  rul_h real NOT NULL,
  rul_low_h real NOT NULL,
  rul_high_h real NOT NULL,
  risk real NOT NULL,
  model_id integer NOT NULL,
  PRIMARY KEY (robot_id, component, time)
);
CREATE TABLE IF NOT EXISTS anomalies (
  time timestamptz NOT NULL,
  robot_id text NOT NULL,
  score real NOT NULL,  -- 1.0 is the alarm threshold
  channel text NOT NULL,
  model_id integer NOT NULL,
  PRIMARY KEY (robot_id, time)
);
-- Hidden simulator state. Used to score predictions, never read by inference.
CREATE TABLE IF NOT EXISTS sim_truth (
  time timestamptz NOT NULL,
  robot_id text NOT NULL,
  damage real[] NOT NULL,
  fault text,
  PRIMARY KEY (robot_id, time)
);
CREATE TABLE IF NOT EXISTS component_state (
  robot_id text NOT NULL REFERENCES robots(id) ON DELETE CASCADE,
  component text NOT NULL,
  time timestamptz NOT NULL,
  rul_h real NOT NULL,
  rul_low_h real NOT NULL,
  rul_high_h real NOT NULL,
  risk real NOT NULL,
  age_h real NOT NULL,
  PRIMARY KEY (robot_id, component)
);
CREATE TABLE IF NOT EXISTS events (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  time timestamptz NOT NULL,
  robot_id text NOT NULL,
  kind text NOT NULL,
  component text,
  age_h real,
  UNIQUE (robot_id, time, kind, component)
);
CREATE TABLE IF NOT EXISTS alerts (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  robot_id text NOT NULL,
  component text NOT NULL,
  kind text NOT NULL CHECK (kind IN ('wear', 'anomaly', 'failure')),
  severity text NOT NULL CHECK (severity IN ('warning', 'critical')),
  message text NOT NULL,
  opened_at timestamptz NOT NULL,
  acked_at timestamptz,
  resolved_at timestamptz
);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_alert
  ON alerts (robot_id, component, kind) WHERE resolved_at IS NULL;
CREATE TABLE IF NOT EXISTS model_versions (
  id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  task text NOT NULL CHECK (task IN ('prognosis', 'anomaly')),
  name text NOT NULL,
  stage text NOT NULL CHECK (stage IN ('champion', 'candidate', 'archived', 'baseline')),
  onnx bytea,
  meta jsonb NOT NULL DEFAULT '{{}}',
  metrics jsonb NOT NULL,
  curve jsonb NOT NULL DEFAULT '[]',
  mlflow_run_id text,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS one_champion ON model_versions (task) WHERE stage = 'champion';
CREATE TABLE IF NOT EXISTS training_jobs (
  id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  status text NOT NULL DEFAULT 'queued'
    CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
  config jsonb NOT NULL,
  progress jsonb NOT NULL DEFAULT '[]',
  message text,
  model_id integer REFERENCES model_versions(id),
  created_at timestamptz NOT NULL DEFAULT now(),
  started_at timestamptz,
  heartbeat_at timestamptz,
  finished_at timestamptz
);
CREATE TABLE IF NOT EXISTS service_samples (
  time timestamptz NOT NULL DEFAULT now(),
  service text NOT NULL,
  instance text NOT NULL,
  cpu_pct real NOT NULL,
  memory_mb real NOT NULL,
  rate real NOT NULL,
  lag real NOT NULL
);
CREATE INDEX IF NOT EXISTS service_samples_time ON service_samples (time DESC);
"""

HYPERTABLES = {
    "telemetry": "7 days",
    "predictions": "7 days",
    "anomalies": "7 days",
    "sim_truth": "7 days",
    "service_samples": "1 day",
}


def migrate(conn: psycopg.Connection, models_dir: Path) -> None:
    conn.execute("SELECT pg_advisory_lock(727274)")
    try:
        conn.execute(TABLES)
        for table, keep in HYPERTABLES.items():
            conn.execute(
                "SELECT create_hypertable(%s, by_range('time', INTERVAL '1 hour'), "
                "if_not_exists => true)",
                (table,),
            )
            conn.execute(
                "SELECT add_retention_policy(%s, %s::interval, if_not_exists => true)",
                (table, keep),
            )
        compressed = conn.execute(
            "SELECT compression_enabled FROM timescaledb_information.hypertables "
            "WHERE hypertable_name = 'telemetry'"
        ).fetchone()[0]
        if not compressed:
            conn.execute(
                "ALTER TABLE telemetry SET (timescaledb.compress, "
                "timescaledb.compress_segmentby = 'robot_id', "
                "timescaledb.compress_orderby = 'time')"
            )
            conn.execute("SELECT add_compression_policy('telemetry', INTERVAL '2 hours')")
        seed_models(conn, models_dir)
    finally:
        conn.execute("SELECT pg_advisory_unlock(727274)")


def seed_models(conn: psycopg.Connection, models_dir: Path) -> None:
    if conn.execute("SELECT 1 FROM model_versions LIMIT 1").fetchone():
        return
    registry = json.loads((models_dir / "registry.json").read_text())
    for m in registry["models"]:
        onnx = (models_dir / m["file"]).read_bytes() if m.get("file") else None
        conn.execute(
            "INSERT INTO model_versions (task, name, stage, onnx, meta, metrics, curve) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (
                m["task"],
                m["name"],
                m["stage"],
                onnx,
                Jsonb(m["meta"]),
                Jsonb(m["metrics"]),
                Jsonb(m["curve"]),
            ),
        )
    log.info("seeded %d model versions", len(registry["models"]))


def ready(conn: psycopg.Connection) -> bool:
    """The seed models are written last, so their presence means the schema is complete."""
    found = conn.execute("SELECT to_regclass('model_versions') IS NOT NULL").fetchone()[0]
    return found and bool(conn.execute("SELECT 1 FROM model_versions LIMIT 1").fetchone())


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    only_wait = "--wait" in sys.argv[1:]
    cfg = settings()
    for attempt in range(60):
        try:
            with psycopg.connect(cfg.database_url, autocommit=True) as conn:
                if not only_wait:
                    migrate(conn, Path(cfg.seed_models_dir))
                if ready(conn):
                    log.info("database ready")
                    return
        except psycopg.OperationalError as e:
            log.info("waiting for database (%d): %s", attempt, str(e).splitlines()[0])
        time.sleep(2)
    raise SystemExit("database never became available")


if __name__ == "__main__":
    main()
