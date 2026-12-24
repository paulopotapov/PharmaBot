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
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby

import numpy as np
import onnxruntime as ort
import psycopg
from pharmabot_features.outputs import (
    Prognosis,
    interpret,
    relative_residual,
    remaining_life,
)
from pharmabot_features.pipeline import (
    WARMUP,
    Normaliser,
    clean,
    fill_window,
    impossible,
    to_grid,
)
from pharmabot_sim.spec import CHANNEL_KEYS, CHANNELS, COMPONENT_KEYS, COMPONENTS, WINDOW
from prometheus_client import Counter, Gauge, Histogram
from psycopg.types.json import Jsonb

from . import drift
from .explain import shapley
from .heartbeat import Heartbeat
from .levels import wear_level
from .observability import serve_metrics, start_tracing
from .settings import settings

ort.disable_telemetry_events()
log = logging.getLogger("inference")
CATCH_UP = 400  # most samples predicted per robot in one go
CLAIM = 64  # robots per transaction
EXPLAIN_EVERY = 60.0  # seconds between two explanations of the same part
DRIFT_EVERY = 60.0
LOW_DATA = 0.8  # below this share of real readings the sensor needs a look
STREAK = 3  # consecutive samples needed before an alert opens

COMPONENT_OF_CHANNEL = {ch: c.key for c in COMPONENTS for ch in c.channels}
OWN_CHANNELS = [[CHANNEL_KEYS.index(ch) for ch in c.channels] for c in COMPONENTS]
CHANNEL_LABEL = {c.key: c.label for c in CHANNELS}
LABEL = {c.key: c.label for c in COMPONENTS}
SCORED = Counter("pharmabot_inference_samples_total", "Samples scored")
SECONDS = Histogram("pharmabot_inference_batch_seconds", "Time to score and store one batch")
LAG = Gauge("pharmabot_inference_lag_seconds", "Age of the oldest sample without a prediction")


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

    @property
    def normaliser(self) -> Normaliser:
        return Normaliser.from_json(self.meta["normaliser"])

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return tuple(self.session.run(None, {"window": x}))

    def life(self, x: np.ndarray) -> np.ndarray:
        """Remaining life in hours as the interface shows it, so explanations add up to it."""
        return remaining_life(self.predict(x)[0], self.meta)


@dataclass
class Windows:
    """Everything the models need for the windows of one robot, one entry per window."""

    prognosis: np.ndarray  # (n, WINDOW, features)
    signals: np.ndarray  # (n, WINDOW, channels), NaN where unknown
    steady: np.ndarray  # (n,) no repair inside the window
    data_share: np.ndarray  # (n, components) share of real readings of the part's own channels


def history_windows(
    hours: np.ndarray,
    channels: np.ndarray,
    age_h: np.ndarray,
    in_service: np.ndarray,
    ends: np.ndarray,
    prognosis: Normaliser,
    anomaly: Normaliser,
) -> tuple[Windows, np.ndarray]:
    """Windows ending at the rows `ends` of one robot's history, sorted by time.

    Returns the windows and which of `ends` they belong to; an end without enough hours before
    it has none. The features come from the same code as in training.
    """
    jump = np.diff(hours)
    # a counter that went back or a very long silence starts a new history
    breaks = np.nonzero((jump < 0) | (jump > WINDOW + WARMUP))[0] + 1
    first = breaks[-1] if len(breaks) else 0
    use = np.nonzero(ends >= first)[0]
    part = slice(first, None)
    grid, ch, age, service = to_grid(hours[part], channels[part], age_h[part], in_service[part])
    at = hours[ends[use]] - grid[0]
    enough = at >= WINDOW - 1
    use, at = use[enough], at[enough]
    index = at[:, None] + np.arange(-WINDOW + 1, 1)
    c = clean(ch, axis=0)
    real = ~np.isnan(ch) & ~impossible(ch)
    share = np.stack([real[:, k].mean(1) for k in OWN_CHANNELS], 1)
    return Windows(
        prognosis.features(c, age)[index],
        anomaly.signals(c)[index],
        service[index].all(1),
        share[index].mean(1),
    ), use


def anomaly_scores(model: Model, signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score per window (1.0 = alarm threshold) and the index of the channel that drives it."""
    x, complete = fill_window(signals)
    (residual,) = model.session.run(None, {"window": x})
    relative = relative_residual(residual, complete, model.meta)
    return relative.max(1), relative.argmax(1)


@dataclass
class Prediction:
    """Results for every new sample of the claimed robots."""

    robot: list[str]
    time: list[datetime]
    age_h: np.ndarray
    p: Prognosis
    data_share: np.ndarray
    steady: np.ndarray
    score: np.ndarray
    channel: np.ndarray
    window: np.ndarray


HISTORY = f"""
SELECT c.robot, h.* FROM
  unnest(%s::text[], %s::timestamptz[], %s::timestamptz[], %s::boolean[])
    AS c(robot, since, until, is_load)
  CROSS JOIN LATERAL (
    SELECT time, in_service, hour, age_h, {", ".join(CHANNEL_KEYS)} FROM telemetry t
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
        self.checked = self.measured = self.drift_checked = 0.0
        self.explained: dict[tuple[str, str], float] = {}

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
        LAG.set(self.beat.lag)
        if "prognosis" in self.models and time.monotonic() - self.drift_checked > DRIFT_EVERY:
            self.drift_checked = time.monotonic()
            drift.check(conn, self.models["prognosis"].meta["reference"])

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
            with SECONDS.time():
                done = self.predict(conn, claimed)
            SCORED.inc(done)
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
            HISTORY,
            (list(robots), list(since), list(until), list(is_load), CATCH_UP, WINDOW + WARMUP),
        ).fetchall()
        prognosis, anomaly = self.models["prognosis"], self.models["anomaly"]
        norms = prognosis.normaliser, anomaly.normaliser
        seen = dict(zip(robots, since, strict=True))
        found: list[Windows] = []
        names, times, ages = [], [], []
        start = 0
        for robot, group in groupby(rows, key=lambda r: r[0]):
            n = len(list(group))
            chunk, start = rows[start : start + n], start + n
            ends = np.array([i for i in range(n) if chunk[i][1] > seen[robot] and chunk[i][2]], int)
            if not len(ends):
                continue
            hours = np.array([r[3] for r in chunk])
            channels = np.array([r[5:] for r in chunk], np.float32)
            age = np.array([r[4] for r in chunk], np.float32)
            service = np.array([r[2] for r in chunk])
            w, used = history_windows(hours, channels, age, service, ends, *norms)
            if len(used):
                found.append(w)
                names += [robot] * len(used)
                times += [chunk[i][1] for i in ends[used]]
                ages.append(age[ends[used]])
        if not found:
            return 0
        window = np.concatenate([w.prognosis for w in found])
        steady = np.concatenate([w.steady for w in found])
        p = interpret(*prognosis.predict(window), prognosis.meta)
        score, channel = np.zeros(len(names)), np.zeros(len(names), int)
        if steady.any():
            # a repair inside the window shifts the robot's own baseline, so no score then
            signals = np.concatenate([w.signals for w in found])[steady]
            score[steady], channel[steady] = anomaly_scores(anomaly, signals)
        share = np.concatenate([w.data_share for w in found])
        out = Prediction(
            names, times, np.concatenate(ages), p, share, steady, score, channel, window
        )
        latest = {robot: k for k, robot in enumerate(names)}
        load = dict(zip(robots, is_load, strict=True))
        shown = {robot: k for robot, k in latest.items() if not load[robot]}
        self.write(conn, out, shown)
        for robot, k in shown.items():
            self.update_alerts(conn, robot, times[k], channel[k], share[k])
            self.explain(conn, out, robot, k)
        return len(names)

    def explain(self, conn: psycopg.Connection, out: Prediction, robot: str, k: int) -> None:
        """Explanations cost a few hundred model calls, so only parts at risk get one, and each
        at most once in a while."""
        model = self.models["prognosis"]
        for c, comp in enumerate(COMPONENT_KEYS):
            rul, risk = float(out.p.rul[k, c]), float(out.p.risk[k, c])
            last = self.explained.get((robot, comp), 0.0)
            if not wear_level(rul, risk) or time.monotonic() - last < EXPLAIN_EVERY:
                continue
            self.explained[robot, comp] = time.monotonic()
            healthy = np.array(model.meta["reference"]["healthy"], np.float32)
            e = shapley(model.life, out.window[k], healthy, comp)
            conn.execute(
                "INSERT INTO explanations (robot_id, component, time, healthy_h, rul_h, parts, "
                "model_id) VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (robot_id, component) "
                "DO UPDATE SET time = excluded.time, healthy_h = excluded.healthy_h, "
                "rul_h = excluded.rul_h, parts = excluded.parts, model_id = excluded.model_id",
                (robot, comp, out.time[k], e.healthy_h, e.rul_h, Jsonb(e.hours), model.id),
            )

    def write(self, conn: psycopg.Connection, out: Prediction, shown: dict[str, int]) -> None:
        # Plain COPY is safe: the cursor row is locked and moves in the same transaction, so a
        # sample is never written twice.
        prognosis_id, anomaly_id = self.models["prognosis"].id, self.models["anomaly"].id
        values = np.stack([out.p.rul, out.p.low, out.p.high, out.p.risk], -1).tolist()
        with conn.cursor() as cur:
            with cur.copy(
                "COPY predictions (time, robot_id, component, rul_h, rul_low_h, "
                "rul_high_h, risk, model_id) FROM STDIN"
            ) as copy:
                for k, robot in enumerate(out.robot):
                    for c, comp in enumerate(COMPONENT_KEYS):
                        copy.write_row((out.time[k], robot, comp, *values[k][c], prognosis_id))
            with cur.copy(
                "COPY anomalies (time, robot_id, score, channel, model_id) FROM STDIN"
            ) as copy:
                for k in np.nonzero(out.steady)[0]:
                    name = CHANNEL_KEYS[out.channel[k]]
                    copy.write_row(
                        (out.time[k], out.robot[k], float(out.score[k]), name, anomaly_id)
                    )
            cur.executemany(
                "INSERT INTO component_state (robot_id, component, time, rul_h, rul_low_h, "
                "rul_high_h, risk, age_h, data_share) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (robot_id, component) DO UPDATE SET time = excluded.time, "
                "rul_h = excluded.rul_h, rul_low_h = excluded.rul_low_h, "
                "rul_high_h = excluded.rul_high_h, risk = excluded.risk, age_h = excluded.age_h, "
                "data_share = excluded.data_share",
                [
                    (
                        robot,
                        comp,
                        out.time[k],
                        *values[k][c],
                        float(out.age_h[k, c]),
                        float(out.data_share[k, c]),
                    )
                    for robot, k in shown.items()
                    for c, comp in enumerate(COMPONENT_KEYS)
                ],
            )

    def update_alerts(
        self,
        conn: psycopg.Connection,
        robot: str,
        now: datetime,
        channel: int,
        data_share: np.ndarray,
    ) -> None:
        for comp, share in zip(COMPONENT_KEYS, data_share, strict=True):
            if share < LOW_DATA:
                text = f"{LABEL[comp]}: {100 * (1 - share):.0f}% of the readings are missing"
                self.open_alert(conn, robot, comp, "sensor", "warning", now, text)
            elif share > 0.95:
                self.resolve(conn, robot, comp, "sensor", now)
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
        serve_metrics()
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
    start_tracing("inference")
    svc = Inference()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: svc.stop.set())
    svc.run()


if __name__ == "__main__":
    main()
