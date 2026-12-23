"""Online inference.

Work is claimed per robot with `FOR UPDATE SKIP LOCKED`, so any number of replicas can run
side by side without a coordinator. Champion models are read from the database and swapped in
within seconds of a promotion.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby

import numpy as np
import onnxruntime as ort
import psycopg
from pharmabot_sim.spec import (
    CHANNEL_KEYS,
    CHANNELS,
    COMPONENT_KEYS,
    COMPONENTS,
    RUL_CAP_H,
    WINDOW,
)

from .heartbeat import Heartbeat
from .levels import wear_level
from .settings import settings

ort.disable_telemetry_events()
log = logging.getLogger("inference")
CATCH_UP = 400  # most samples predicted per robot in one go
CLAIM = 64  # robots per transaction
STREAK = 3  # consecutive samples needed before an alert opens

COMPONENT_OF_CHANNEL = {ch: c.key for c in COMPONENTS for ch in c.channels}
CHANNEL_LABEL = {c.key: c.label for c in CHANNELS}
LABEL = {c.key: c.label for c in COMPONENTS}


@dataclass
class Model:
    id: int
    session: ort.InferenceSession
    meta: dict

    @classmethod
    def load(cls, model_id: int, blob: bytes, meta: dict) -> Model:
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        return cls(
            model_id, ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"]), meta
        )

    def normalise(self, channels: np.ndarray) -> np.ndarray:
        n = self.meta["normaliser"]
        return ((channels - np.array(n["mean"])) / np.array(n["std"])).astype(np.float32)


@dataclass
class Prognosis:
    rul: np.ndarray
    low: np.ndarray
    high: np.ndarray
    risk: np.ndarray


def make_windows(a: np.ndarray) -> np.ndarray:
    """(time, features) -> (time - WINDOW + 1, WINDOW, features)"""
    return np.lib.stride_tricks.sliding_window_view(a, WINDOW, axis=0).transpose(0, 2, 1)


def prognose(model: Model, channels: np.ndarray, age_h: np.ndarray) -> Prognosis:
    age = age_h / model.meta["normaliser"]["age_scale_h"]
    x = np.concatenate([model.normalise(channels), age], -1).astype(np.float32)
    rul, risk = model.session.run(None, {"window": x})
    rul = np.clip(rul * RUL_CAP_H, 0, RUL_CAP_H)
    iv = model.meta["intervals"]
    b = np.clip(np.digitize(rul, iv["edges"]) - 1, 0, len(iv["low"]) - 1)
    low = np.clip(rul + np.array(iv["low"])[b], 0, RUL_CAP_H)
    high = np.clip(rul + np.array(iv["high"])[b], 0, RUL_CAP_H)
    return Prognosis(rul, np.minimum(low, rul), np.maximum(high, rul), risk)


def anomaly_scores(model: Model, channels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score per window (1.0 = alarm threshold) and the index of the channel that drives it."""
    (residual,) = model.session.run(None, {"window": model.normalise(channels)})
    relative = residual / np.array(model.meta["channel_scale"]) / model.meta["threshold"]
    return relative.max(1), relative.argmax(1)


@dataclass
class Job:
    robot: str
    rows: list[tuple]  # robot, time, in_service, age_h, then the channels
    ends: np.ndarray  # index of the last row of every window to predict

    def windows(self, pick: Callable[[tuple], tuple]) -> np.ndarray:
        values = np.array([pick(r) for r in self.rows], np.float32)
        return make_windows(values)[self.ends - (WINDOW - 1)]


HISTORY = f"""
SELECT c.robot, h.* FROM
  unnest(%s::text[], %s::timestamptz[], %s::timestamptz[], %s::boolean[])
    AS c(robot, since, until, is_load)
  CROSS JOIN LATERAL (
    SELECT time, in_service, age_h, {", ".join(CHANNEL_KEYS)} FROM telemetry t
    WHERE t.robot_id = c.robot AND t.time <= c.until ORDER BY t.time DESC
    LIMIT CASE WHEN c.is_load THEN 1 ELSE least(%s, (
      SELECT count(*) FROM telemetry n
      WHERE n.robot_id = c.robot AND n.time > c.since AND n.time <= c.until)) END + %s - 1
  ) h
ORDER BY c.robot, h.time
"""


class Inference:
    def __init__(self) -> None:
        self.cfg = settings()
        self.stop = threading.Event()
        self.beat = Heartbeat(self.cfg.database_url, "inference")
        self.models: dict[str, Model] = {}
        self.checked = self.measured = 0.0

    def refresh_models(self, conn: psycopg.Connection) -> None:
        if time.monotonic() - self.checked < 5 and self.models:
            return
        self.checked = time.monotonic()
        for task, mid in conn.execute(
            "SELECT task, id FROM model_versions WHERE stage = 'champion'"
        ).fetchall():
            if task in self.models and self.models[task].id == mid:
                continue
            blob, meta = conn.execute(
                "SELECT onnx, meta FROM model_versions WHERE id = %s", (mid,)
            ).fetchone()
            self.models[task] = Model.load(mid, blob, meta)
            log.info("serving %s model %d", task, mid)

    def measure_lag(self, conn: psycopg.Connection) -> None:
        """Age of the oldest prediction among robots that are waiting for a new one."""
        if time.monotonic() - self.measured < 2:
            return
        self.measured = time.monotonic()
        (lag,) = conn.execute(
            "SELECT extract(epoch FROM max(now() - c.predicted_until)) FROM prediction_cursor c "
            "JOIN robots r ON r.id = c.robot_id WHERE r.last_telemetry > c.predicted_until "
            "AND r.last_telemetry > now() - INTERVAL '30 seconds' AND c.predicted_until > 'epoch'"
        ).fetchone()
        self.beat.lag = float(lag or 0)

    def cycle(self, conn: psycopg.Connection) -> int:
        """Claim and process one batch of robots; returns how many samples were predicted."""
        self.refresh_models(conn)
        if len(self.models) < 2:
            return 0
        with conn.transaction():
            claimed = conn.execute(
                "SELECT c.robot_id, c.predicted_until, r.last_telemetry, r.is_load "
                "FROM prediction_cursor c JOIN robots r ON r.id = c.robot_id "
                "WHERE r.last_telemetry > c.predicted_until "
                "ORDER BY r.is_load, c.predicted_until LIMIT %s FOR UPDATE OF c SKIP LOCKED",
                (CLAIM,),
            ).fetchall()
            if not claimed:
                return 0
            done = self.predict(conn, claimed)
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE prediction_cursor SET predicted_until = %s WHERE robot_id = %s",
                    [(until, robot) for robot, _, until, _ in claimed],
                )
            if not all(c[3] for c in claimed):
                conn.execute("NOTIFY fleet")
        return done

    def predict(self, conn: psycopg.Connection, claimed: list[tuple]) -> int:
        """Predict every new sample of the claimed robots with one call per model."""
        robots, since, until, is_load = zip(*claimed, strict=True)
        # the window before the first new sample, plus the new samples; load-test robots skip
        # straight to their newest sample
        rows = conn.execute(
            HISTORY, (list(robots), list(since), list(until), list(is_load), CATCH_UP, WINDOW)
        ).fetchall()
        jobs: list[Job] = []
        start = 0
        for robot, group in groupby(rows, key=lambda r: r[0]):
            n = len(list(group))
            chunk, start = rows[start : start + n], start + n
            seen = dict(zip(robots, since, strict=True))[robot]
            ends = [i for i in range(WINDOW - 1, n) if chunk[i][1] > seen and chunk[i][2]]
            if ends:
                jobs.append(Job(robot, chunk, np.array(ends)))
        if not jobs:
            return 0

        channels = np.concatenate([j.windows(lambda r: r[4:]) for j in jobs])
        age = np.concatenate([j.windows(lambda r: r[3]) for j in jobs])
        # a repair inside the window shifts the robot's own baseline, so no anomaly score then
        steady = np.concatenate([j.windows(lambda r: (r[2],))[:, :, 0].all(1) for j in jobs])
        p = prognose(self.models["prognosis"], channels, age)
        score, channel = np.zeros(len(age)), np.zeros(len(age), int)
        if steady.any():
            score[steady], channel[steady] = anomaly_scores(
                self.models["anomaly"], channels[steady]
            )
        owner = [(j, j.rows[i]) for j in jobs for i in j.ends]
        self.write(conn, owner, p, score, channel, steady)

        load = dict(zip(robots, is_load, strict=True))
        for j in jobs:
            if not load[j.robot]:
                last = max(k for k, (o, _) in enumerate(owner) if o is j)
                self.update_alerts(conn, j.robot, owner[last][1][1], channel[last])
        return len(owner)

    def write(
        self,
        conn: psycopg.Connection,
        owner: list[tuple[Job, tuple]],
        p: Prognosis,
        score: np.ndarray,
        channel: np.ndarray,
        steady: np.ndarray,
    ) -> None:
        # Plain COPY is safe: the cursor row is locked and moves in the same transaction, so a
        # sample is never written twice.
        prognosis_id, anomaly_id = self.models["prognosis"].id, self.models["anomaly"].id
        latest: dict[str, int] = {}
        with conn.cursor() as cur:
            with cur.copy(
                "COPY predictions (time, robot_id, component, rul_h, rul_low_h, "
                "rul_high_h, risk, model_id) FROM STDIN"
            ) as copy:
                for k, (job, row) in enumerate(owner):
                    latest[job.robot] = k
                    for c, comp in enumerate(COMPONENT_KEYS):
                        copy.write_row(
                            (
                                row[1],
                                job.robot,
                                comp,
                                float(p.rul[k, c]),
                                float(p.low[k, c]),
                                float(p.high[k, c]),
                                float(p.risk[k, c]),
                                prognosis_id,
                            )
                        )
            with cur.copy(
                "COPY anomalies (time, robot_id, score, channel, model_id) FROM STDIN"
            ) as copy:
                for k, (job, row) in enumerate(owner):
                    if steady[k]:
                        copy.write_row(
                            (
                                row[1],
                                job.robot,
                                float(score[k]),
                                CHANNEL_KEYS[channel[k]],
                                anomaly_id,
                            )
                        )
            cur.executemany(
                "INSERT INTO component_state (robot_id, component, time, rul_h, rul_low_h, "
                "rul_high_h, risk, age_h) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (robot_id, component) DO UPDATE SET time = excluded.time, "
                "rul_h = excluded.rul_h, rul_low_h = excluded.rul_low_h, "
                "rul_high_h = excluded.rul_high_h, risk = excluded.risk, age_h = excluded.age_h",
                [
                    (
                        robot,
                        comp,
                        owner[k][1][1],
                        float(p.rul[k, c]),
                        float(p.low[k, c]),
                        float(p.high[k, c]),
                        float(p.risk[k, c]),
                        float(owner[k][1][3][c]),
                    )
                    for robot, k in latest.items()
                    if not robot.startswith("LOAD-")
                    for c, comp in enumerate(COMPONENT_KEYS)
                ],
            )

    def update_alerts(
        self, conn: psycopg.Connection, robot: str, now: datetime, channel: int
    ) -> None:
        recent = conn.execute(
            "SELECT component, array_agg(rul_h ORDER BY time DESC), "
            "array_agg(risk ORDER BY time DESC)"
            " FROM (SELECT *, row_number() OVER (PARTITION BY component ORDER BY time DESC) n "
            "FROM predictions WHERE robot_id = %s "
            "AND time > %s::timestamptz - INTERVAL '10 minutes'"
            ") p WHERE n <= %s GROUP BY component",
            (robot, now, STREAK),
        ).fetchall()
        for comp, ruls, risks in recent:
            levels = [wear_level(r, k) for r, k in zip(ruls, risks, strict=True)]
            if len(levels) == STREAK and all(levels):
                severity = "critical" if all(v == "critical" for v in levels) else "warning"
                self.open_alert(
                    conn,
                    robot,
                    comp,
                    "wear",
                    severity,
                    now,
                    f"{LABEL[comp]}: about {ruls[0]:.0f} h of life left, "
                    f"{100 * risks[0]:.0f}% risk of failure within 7 days",
                )
            elif not any(levels):
                self.resolve(conn, robot, comp, "wear", now)
        scores = [
            r[0]
            for r in conn.execute(
                "SELECT score FROM anomalies WHERE robot_id = %s ORDER BY time DESC LIMIT %s",
                (robot, STREAK),
            ).fetchall()
        ]
        if len(scores) == STREAK and min(scores) > 1:
            key = CHANNEL_KEYS[channel]
            self.open_alert(
                conn,
                robot,
                COMPONENT_OF_CHANNEL.get(key, "battery"),
                "anomaly",
                "critical" if min(scores) > 5 else "warning",
                now,
                f"Unusual behaviour, mostly in {CHANNEL_LABEL[key].lower()}",
            )
        elif scores and max(scores) < 1:
            self.resolve(conn, robot, None, "anomaly", now)

    @staticmethod
    def open_alert(
        conn: psycopg.Connection,
        robot: str,
        comp: str,
        kind: str,
        severity: str,
        now: datetime,
        message: str,
    ) -> None:
        # an open alert keeps its worst severity until it is resolved
        conn.execute(
            "INSERT INTO alerts (robot_id, component, kind, severity, message, opened_at) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (robot_id, component, kind) "
            "WHERE resolved_at IS NULL DO UPDATE SET message = excluded.message, "
            "severity = least(alerts.severity, excluded.severity)",  # 'critical' < 'warning'
            (robot, comp, kind, severity, message, now),
        )

    @staticmethod
    def resolve(
        conn: psycopg.Connection, robot: str, comp: str | None, kind: str, now: datetime
    ) -> None:
        conn.execute(
            "UPDATE alerts SET resolved_at = %s WHERE robot_id = %s AND kind = %s "
            "AND resolved_at IS NULL AND (%s::text IS NULL OR component = %s)",
            (now, robot, kind, comp, comp),
        )

    def run(self) -> None:
        self.beat.start()
        conn = None
        while not self.stop.is_set():
            try:
                if conn is None or conn.closed:
                    conn = psycopg.connect(self.cfg.database_url, autocommit=True)
                    # predictions can be recomputed from telemetry, so skip waiting for the disk
                    conn.execute("SET synchronous_commit = off")
                self.measure_lag(conn)
                done = self.cycle(conn)
            except psycopg.OperationalError as e:
                log.warning("database unavailable, retrying: %s", e)
                conn = None
                self.stop.wait(1)
                continue
            self.beat.processed += done
            if done == 0:
                self.stop.wait(0.25)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    svc = Inference()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: svc.stop.set())
    svc.run()


if __name__ == "__main__":
    main()
