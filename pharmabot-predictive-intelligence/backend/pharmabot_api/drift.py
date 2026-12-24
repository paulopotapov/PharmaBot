"""Has the telemetry moved away from what the champion was trained on?

Population stability index per channel against the training histogram. A small fleet never looks
exactly like the training fleet, so the usual fixed limit of 0.25 would always be exceeded. The
limits are the 99th percentile of the index over many simulated fleets of the same size that have
no drift; they are computed when the models are bundled.
"""

from __future__ import annotations

import logging

import numpy as np
import psycopg
from pharmabot_features.drift import psi
from pharmabot_sim.spec import CHANNEL_KEYS

log = logging.getLogger("drift")
MIN_SAMPLES = 500
MINUTES = 30
LOCK = 727275


def check(conn: psycopg.Connection, reference: dict) -> None:
    """Runs in whichever inference replica gets the lock; the others skip it."""
    with conn.transaction():
        if not conn.execute("SELECT pg_try_advisory_xact_lock(%s)", (LOCK,)).fetchone()[0]:
            return
        rows = conn.execute(
            f"SELECT {', '.join(CHANNEL_KEYS)} FROM telemetry t JOIN robots r ON r.id = t.robot_id "
            "WHERE NOT r.is_load AND t.in_service AND t.time > now() - make_interval(mins => %s) "
            "LIMIT 50000",
            (MINUTES,),
        ).fetchall()
        if len(rows) < MIN_SAMPLES:
            return
        index = psi(np.array(rows, np.float32), reference)
        conn.cursor().executemany(
            "INSERT INTO drift (channel, time, psi, psi_limit, samples) "
            "VALUES (%s, now(), %s, %s, %s) ON CONFLICT (channel) DO UPDATE SET "
            "time = excluded.time, psi = excluded.psi, psi_limit = excluded.psi_limit, "
            "samples = excluded.samples",
            [
                (k, float(v), limit, len(rows))
                for k, v, limit in zip(CHANNEL_KEYS, index, reference["psi_limit"], strict=True)
            ],
        )
