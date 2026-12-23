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
from datetime import datetime
from typing import Annotated, Literal

import paho.mqtt.client as mqtt
import psycopg
from pharmabot_sim.spec import CHANNEL_KEYS, COMPONENT_KEYS, COMPONENTS
from pydantic import AwareDatetime, BaseModel, Field, ValidationError

from .heartbeat import INSTANCE, Heartbeat
from .settings import settings

log = logging.getLogger("ingest")
RobotId = Annotated[str, Field(pattern=r"^[A-Z]{2,8}-\d{2,6}$")]
Finite = Annotated[float, Field(allow_inf_nan=False, ge=-1e6, le=1e6)]
LABEL = {c.key: c.label for c in COMPONENTS}


class Telemetry(BaseModel):
    robot: RobotId
    ts: AwareDatetime
    hour: int = Field(ge=0)
    in_service: bool
    channels: dict[str, Finite]
    age_h: dict[str, Finite]

    def row(self) -> tuple:
        return (
            self.ts,
            self.robot,
            self.hour,
            self.in_service,
            [self.age_h[k] for k in COMPONENT_KEYS],
            *(self.channels[k] for k in CHANNEL_KEYS),
        )


class Truth(BaseModel):
    robot: RobotId
    ts: AwareDatetime
    damage: dict[str, Finite]
    fault: str | None

    def row(self) -> tuple:
        return (self.ts, self.robot, [self.damage[k] for k in COMPONENT_KEYS], self.fault)


class Event(BaseModel):
    robot: RobotId
    ts: AwareDatetime
    kind: Literal["failed", "replaced"]
    component: Literal[COMPONENT_KEYS]  # type: ignore[valid-type]
    age_h: Finite


SCHEMAS = {"telemetry": Telemetry, "truth": Truth, "event": Event}
_COLS = ("time", "robot_id", "hour", "in_service", "age_h", *CHANNEL_KEYS)
INSERT_TELEMETRY = (
    f"INSERT INTO telemetry ({', '.join(_COLS)}) "
    f"VALUES ({', '.join(['%s'] * len(_COLS))}) ON CONFLICT DO NOTHING"
)


def parse(topic: str, payload: bytes) -> BaseModel | None:
    """None for anything malformed; a robot may only publish under its own name."""
    parts = topic.split("/")
    schema = SCHEMAS.get(parts[-1])
    if schema is None or len(payload) > 8192:
        return None
    try:
        item = schema.model_validate(json.loads(payload))
        if item.robot != parts[2]:
            return None
        if not isinstance(item, Event):
            item.row()  # every expected channel must be present
        return item
    except (ValueError, KeyError, ValidationError):
        return None


def store(conn: psycopg.Connection, items: list[BaseModel]) -> None:
    telemetry = [i for i in items if isinstance(i, Telemetry)]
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
                log.warning("rejected %d malformed messages so far", self.rejected)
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
    svc = Ingest()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: svc.stop.set())
    svc.run()


if __name__ == "__main__":
    main()
