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
from pharmabot_sim.spec import CHANNEL_KEYS, COMPONENT_KEYS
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
  rejected text[] NOT NULL DEFAULT '{{}}',  -- readings refused as physically impossible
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
  data_share real NOT NULL DEFAULT 1,  -- of the part's readings in the window that were real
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
  kind text NOT NULL CHECK (kind IN ('wear', 'anomaly', 'failure', 'sensor')),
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
  created_at timestamptz NOT NULL DEFAULT now(),
  promoted_at timestamptz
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
-- Why a part has the estimate it has. Only the latest answer per part is kept.
CREATE TABLE IF NOT EXISTS explanations (
  robot_id text NOT NULL REFERENCES robots(id) ON DELETE CASCADE,
  component text NOT NULL,
  time timestamptz NOT NULL,
  healthy_h real NOT NULL,
  rul_h real NOT NULL,
  parts jsonb NOT NULL,
  model_id integer NOT NULL,
  PRIMARY KEY (robot_id, component)
);
CREATE TABLE IF NOT EXISTS work_orders (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  robot_id text NOT NULL,
  component text NOT NULL,
  kind text NOT NULL CHECK (kind IN ('predictive', 'preventive', 'corrective')),
  priority integer NOT NULL CHECK (priority BETWEEN 1 AND 3),
  status text NOT NULL DEFAULT 'open'
    CHECK (status IN ('open', 'started', 'done', 'cancelled')),
  reason text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  started_at timestamptz,
  done_at timestamptz,
  outcome text
);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_order ON work_orders (robot_id, component)
  WHERE status IN ('open', 'started');
CREATE TABLE IF NOT EXISTS spare_parts (
  component text PRIMARY KEY,
  stock integer NOT NULL CHECK (stock >= 0),
  reorder_at integer NOT NULL CHECK (reorder_at >= 0)
);
CREATE TABLE IF NOT EXISTS audit_log (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  time timestamptz NOT NULL DEFAULT now(),
  action text NOT NULL,
  target text,
  detail jsonb NOT NULL DEFAULT '{{}}'
);
CREATE TABLE IF NOT EXISTS drift (
  channel text PRIMARY KEY,
  time timestamptz NOT NULL,
  psi real NOT NULL,
  psi_limit real NOT NULL,
  samples integer NOT NULL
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


SPARES = 2  # sets of each part in the store room of a new installation


def refuse_old_database(conn: psycopg.Connection) -> None:
    """Version 1 stored other channels and its models read other inputs, so nothing carries over.
    Deleting data is left to a person."""
    (old,) = conn.execute(
        "SELECT to_regclass('telemetry') IS NOT NULL AND NOT EXISTS (SELECT 1 FROM "
        "information_schema.columns WHERE table_name = 'telemetry' AND column_name = %s)",
        ("battery_res_mohm",),
    ).fetchone()
    if old:
        raise SystemExit(
            "This database belongs to version 1. Its simulated data does not fit version 2. "
            "Run `make reset` to delete it and start again."
        )


def migrate(conn: psycopg.Connection, models_dir: Path) -> None:
    conn.execute("SELECT pg_advisory_lock(727274)")
    try:
        refuse_old_database(conn)
        conn.execute(TABLES)
        conn.cursor().executemany(
            "INSERT INTO spare_parts (component, stock, reorder_at) VALUES (%s, %s, 1) "
            "ON CONFLICT DO NOTHING",
            [(c, SPARES) for c in COMPONENT_KEYS],
        )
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
    """A new database gets every shipped model. One that already has models keeps its champion:
    models that came with a newer release are added, and a person decides about the new champion."""
    registry = json.loads((models_dir / "registry.json").read_text())
    rows = conn.execute(
        "SELECT name, task, stage, meta->'gate' IS NULL AS shipped FROM model_versions"
    ).fetchall()
    known = {name for name, _, _, shipped in rows if shipped}
    serving = {task for _, task, stage, _ in rows if stage == "champion"}
    missing = [m for m in registry["models"] if m["name"] not in known]
    for m in missing:
        if m["stage"] == "champion" and m["task"] in serving:
            m["stage"] = "candidate"
        onnx = (models_dir / m["file"]).read_bytes() if m.get("file") else None
        conn.execute(
            "INSERT INTO model_versions (task, name, stage, onnx, meta, metrics, curve, "
            "promoted_at) VALUES (%s, %s, %s, %s, %s, %s, %s, CASE WHEN %s THEN now() END)",
            (
                m["task"],
                m["name"],
                m["stage"],
                onnx,
                Jsonb(m["meta"]),
                Jsonb(m["metrics"]),
                Jsonb(m["curve"]),
                m["stage"] == "champion",
            ),
        )
    log.info("added %d shipped models", len(missing))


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
