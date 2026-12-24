"""MQTT to TimescaleDB.

Replicas share one subscription (`$share/ingest/...`), so the broker spreads messages over
however many are running. A message is acknowledged only after its batch is committed: a crash
means redelivery, and the primary keys make redelivery harmless.
"""

from __future__ import annotations

import json
import logging
import queue
import signal
import threading
import time
from datetime import UTC, datetime, timedelta

import numpy as np
import paho.mqtt.client as mqtt
import psycopg
from pharmabot_adapters.contract import Event, Finite, RobotId, Telemetry
from pharmabot_features.pipeline import impossible
from pharmabot_sim.spec import CHANNEL_KEYS, COMPONENT_KEYS, COMPONENTS
from prometheus_client import Counter
from pydantic import AwareDatetime, BaseModel, ValidationError

from .heartbeat import INSTANCE, Heartbeat
from .observability import serve_metrics, start_tracing
from .settings import settings

log = logging.getLogger("ingest")
LABEL = {c.key: c.label for c in COMPONENTS}
MAX_CLOCK_SKEW = timedelta(seconds=60)  # a sample from the future would hide newer ones
ACCEPTED = Counter("pharmabot_ingest_messages_total", "Messages stored", ["kind"])
REFUSED = Counter("pharmabot_ingest_refused_total", "Messages dropped", ["reason"])
NULLED = Counter("pharmabot_ingest_impossible_values_total", "Readings out of range", ["channel"])


class Row(Telemetry):
    """A validated telemetry message on its way into the database."""

    def row(self) -> tuple:
        """Impossible readings are stored as missing and their names are kept."""
        values = np.array([np.nan if v is None else v for v in self.channels.values()])
        bad = impossible(values)
        for k in np.nonzero(bad)[0]:
            NULLED.labels(CHANNEL_KEYS[k]).inc()
        return (
            self.ts,
            self.robot,
            self.hour,
            self.in_service,
            [self.age_h[k] for k in COMPONENT_KEYS],
            [CHANNEL_KEYS[k] for k in np.nonzero(bad)[0]],
            *(None if b or np.isnan(v) else float(v) for v, b in zip(values, bad, strict=True)),
        )


class Truth(BaseModel):
    robot: RobotId
    ts: AwareDatetime
    damage: dict[str, Finite]
    fault: str | None

    def row(self) -> tuple:
        return (self.ts, self.robot, [self.damage[k] for k in COMPONENT_KEYS], self.fault)


SCHEMAS = {"telemetry": Row, "truth": Truth, "event": Event}
_COLS = ("time", "robot_id", "hour", "in_service", "age_h", "rejected", *CHANNEL_KEYS)
INSERT_TELEMETRY = (
    f"INSERT INTO telemetry ({', '.join(_COLS)}) "
    f"VALUES ({', '.join(['%s'] * len(_COLS))}) ON CONFLICT DO NOTHING"
)


def parse(topic: str, payload: bytes) -> BaseModel | None:
    """None for anything malformed; a robot may only publish under its own name."""
    parts = topic.split("/")
    schema = SCHEMAS.get(parts[-1])
    if schema is None or len(payload) > 8192:
        REFUSED.labels("size or topic").inc()
        return None
    try:
        item = schema.model_validate(json.loads(payload))
        if isinstance(item, Truth):
            item.row()  # every component must be present
    except (ValueError, KeyError, ValidationError):
        REFUSED.labels("malformed").inc()
        return None
    if item.robot != parts[2]:
        REFUSED.labels("wrong robot").inc()
        return None
    if item.ts > datetime.now(UTC) + MAX_CLOCK_SKEW:
        REFUSED.labels("clock ahead").inc()
        return None
    ACCEPTED.labels(parts[-1]).inc()
    return item


def close_orders(cur: psycopg.Cursor, e: Event) -> None:
    """A swapped part finishes its work order and leaves the store room."""
    cur.execute(
        "UPDATE spare_parts SET stock = greatest(stock - 1, 0) WHERE component = %s",
        (e.component,),
    )
    cur.execute(
        "UPDATE work_orders SET status = 'done', done_at = %s, outcome = %s "
        "WHERE robot_id = %s AND component = %s AND status IN ('open', 'started')",
        (e.ts, "in time" if e.kind == "replaced" else "failed first", e.robot, e.component),
    )
    if e.kind == "failed" and cur.rowcount == 0:
        cur.execute(
            "INSERT INTO work_orders (robot_id, component, kind, priority, status, reason, "
            "created_at, done_at, outcome) VALUES (%s, %s, 'corrective', 1, 'done', "
            "'Failed without a work order', %s, %s, 'failed first')",
            (e.robot, e.component, e.ts, e.ts),
        )


def store(conn: psycopg.Connection, items: list[BaseModel]) -> None:
    telemetry = [i for i in items if isinstance(i, Row)]
    truth = [i for i in items if isinstance(i, Truth)]
    events = [i for i in items if isinstance(i, Event)]
    with conn.transaction(), conn.cursor() as cur:
        if telemetry:
            newest: dict[str, datetime] = {}
            for t in telemetry:
                newest[t.robot] = max(t.ts, newest.get(t.robot, t.ts))
            names = sorted(newest)  # fixed lock order, so replicas cannot deadlock
            cur.executemany(
                "INSERT INTO robots (id, is_load, last_telemetry) VALUES (%s, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET last_telemetry = "
                "greatest(robots.last_telemetry, excluded.last_telemetry)",
                [(r, r.startswith("LOAD-"), newest[r]) for r in names],
            )
            cur.executemany(
                "INSERT INTO prediction_cursor (robot_id) VALUES (%s) ON CONFLICT DO NOTHING",
                [(r,) for r in names],
            )
            cur.executemany(INSERT_TELEMETRY, [t.row() for t in telemetry])
        if truth:
            cur.executemany(
                "INSERT INTO sim_truth (time, robot_id, damage, fault) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                [t.row() for t in truth],
            )
        for e in events:
            cur.execute(
                "INSERT INTO events (time, robot_id, kind, component, age_h) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING id",
                (e.ts, e.robot, e.kind, e.component, e.age_h),
            )
            if cur.fetchone() is None:
                continue
            cur.execute(
                "UPDATE alerts SET resolved_at = %s WHERE robot_id = %s AND component = %s "
                "AND resolved_at IS NULL",
                (e.ts, e.robot, e.component),
            )
            close_orders(cur, e)
            if e.kind == "failed":
                # logged as already resolved: the robot swaps the part during its repair stop
                cur.execute(
                    "INSERT INTO alerts (robot_id, component, kind, severity, message, opened_at, "
                    "resolved_at) VALUES (%s, %s, 'failure', 'critical', %s, %s, %s)",
                    (
                        e.robot,
                        e.component,
                        f"{LABEL[e.component]} failed after {e.age_h:.0f} h and was replaced",
                        e.ts,
                        e.ts,
                    ),
                )


class Ingest:
    MAX_BATCH = 500

    def __init__(self) -> None:
        self.cfg = settings()
        self.queue: queue.Queue[mqtt.MQTTMessage] = queue.Queue(maxsize=20000)
        self.stop = threading.Event()
        self.beat = Heartbeat(self.cfg.database_url, "ingest")
        self.rejected = 0
        c = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2, client_id=f"ingest-{INSTANCE}", manual_ack=True
        )
        if self.cfg.mqtt_username:
            c.username_pw_set(self.cfg.mqtt_username, self.cfg.mqtt_password)
        c.max_inflight_messages_set(self.MAX_BATCH)
        c.on_connect = self._on_connect
        c.on_message = lambda _c, _u, m: self.queue.put(m)
        self.client = c

    def _on_connect(self, client, _userdata, _flags, reason, _props) -> None:
        log.info("connected to broker: %s", reason)
        client.subscribe([(f"$share/ingest/pharmabot/v1/+/{k}", 1) for k in SCHEMAS])

    def _batch(self) -> list[mqtt.MQTTMessage]:
        try:
            out = [self.queue.get(timeout=0.5)]
        except queue.Empty:
            return []
        deadline = time.monotonic() + 0.1
        while len(out) < self.MAX_BATCH:
            try:
                out.append(self.queue.get(timeout=max(0.0, deadline - time.monotonic())))
            except queue.Empty:
                break
        return out

    def run(self) -> None:
        self.beat.start()
        serve_metrics()
        self.client.connect_async(self.cfg.mqtt_host, self.cfg.mqtt_port)
        self.client.loop_start()
        conn = None
        while not self.stop.is_set():
            messages = self._batch()
            if not messages:
                continue
            items = [parse(m.topic, m.payload) for m in messages]
            good = [i for i in items if i is not None]
            if len(good) < len(items):
                self.rejected += len(items) - len(good)
                log.warning("rejected %d unusable messages so far", self.rejected)
            while not self.stop.is_set():
                try:
                    if conn is None or conn.closed:
                        conn = psycopg.connect(self.cfg.database_url, autocommit=True)
                    store(conn, good)
                    break
                except psycopg.OperationalError as e:
                    log.warning("database unavailable, retrying: %s", e)
                    if conn:
                        conn.close()
                    self.stop.wait(1)
            else:
                break
            for m in messages:
                self.client.ack(m.mid, m.qos)
            self.beat.processed += len(messages)
            self.beat.lag = self.queue.qsize()
        self.client.disconnect()
        self.client.loop_stop()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    start_tracing("ingest")
    svc = Ingest()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: svc.stop.set())
    svc.run()


if __name__ == "__main__":
    main()
