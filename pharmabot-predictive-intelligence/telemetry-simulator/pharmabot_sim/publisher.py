"""Live publisher: runs the simulated fleet and speaks MQTT exactly like real robots would.

Topics (all JSON):
  pharmabot/v1/<robot>/telemetry   sensor sample, the only input of the prediction pipeline
  pharmabot/v1/<robot>/truth       hidden damage, stored separately and only used for scoring
  pharmabot/v1/<robot>/event       failure and replacement log
  pharmabot/v1/<robot>/cmd         operator commands, subscribed by the robot
  pharmabot/v1/fleet/cmd           fleet commands (load test)
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import signal
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt

from . import state
from .physics import FleetConfig, FleetSimulator, Sample
from .spec import CHANNEL_KEYS, COMPONENT_KEYS, CONTRACT_VERSION, FAULT_KEYS

log = logging.getLogger("simulator")
PREFIX = "pharmabot/v1"


def telemetry_message(robot: str, i: int, s: Sample, ts: datetime) -> dict:
    return {
        "v": CONTRACT_VERSION,
        "robot": robot,
        "ts": ts.isoformat(),
        "hour": s.hour,
        "in_service": bool(s.in_service[i]),
        "channels": {
            k: round(float(v), 4)
            for k, v in zip(CHANNEL_KEYS, s.channels[i], strict=True)
            if not math.isnan(v)  # a missing reading is left out
        },
        "age_h": {k: float(v) for k, v in zip(COMPONENT_KEYS, s.age_h[i], strict=True)},
    }


def truth_message(robot: str, i: int, s: Sample, ts: datetime) -> dict:
    return {
        "robot": robot,
        "ts": ts.isoformat(),
        "damage": {k: round(float(v), 5) for k, v in zip(COMPONENT_KEYS, s.damage[i], strict=True)},
        "fault": FAULT_KEYS[s.fault[i]] if s.fault[i] >= 0 else None,
    }


NO_SUBSCRIBERS = 0x10  # MQTT 5 reason code


class Publisher:
    def __init__(self) -> None:
        env = os.environ.get
        self.step_seconds = float(env("SIM_STEP_SECONDS", "2"))
        self.n = int(env("SIM_ROBOTS", "8"))
        self.history = int(env("SIM_HISTORY_STEPS", "400"))
        self.state_file = Path(env("SIM_STATE_FILE", "/tmp/pharmabot-sim.npz"))  # noqa: S108
        self.names = [f"PB-{i + 1:02d}" for i in range(self.n)]
        self.commands: queue.Queue[tuple[str, dict]] = queue.Queue(maxsize=1000)
        self.stop = threading.Event()
        self.load_thread: threading.Thread | None = None
        self.fresh = True
        self.sim = self._load_state() or FleetSimulator(
            self.n,
            int(env("SIM_SEED", "7")),
            FleetConfig(fault_rate_per_h=1 / 600, random_start=True),
        )
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"pharmabot-simulator-{os.getpid()}",
            protocol=mqtt.MQTTv5,  # its acknowledgement says whether anybody is subscribed
        )
        if env("MQTT_USERNAME"):
            self.client.username_pw_set(env("MQTT_USERNAME"), env("MQTT_PASSWORD"))
        self.client.max_queued_messages_set(20000)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_publish = self._on_publish
        self.received = threading.Event()

    def _load_state(self) -> FleetSimulator | None:
        sim = state.load(self.state_file)
        if sim is None or sim.n != self.n:
            return None
        self.fresh = False
        log.info("resumed fleet at operating hour %d", sim.hour)
        return sim

    def _save_state(self) -> None:
        state.save(self.sim, self.state_file)

    def _on_connect(self, client, _userdata, _flags, reason, _props) -> None:
        log.info("connected to broker: %s", reason)
        client.subscribe(f"{PREFIX}/+/cmd", qos=1)

    def _on_message(self, _client, _userdata, msg) -> None:
        try:
            self.commands.put_nowait((msg.topic.split("/")[2], json.loads(msg.payload)))
        except (ValueError, queue.Full):
            log.warning("ignored command on %s", msg.topic)

    def _on_publish(self, _client, _userdata, _mid, reason, _props) -> None:
        if not reason.is_failure and reason.value != NO_SUBSCRIBERS:
            self.received.set()

    def _send(self, robot: str, kind: str, payload: dict) -> None:
        self.client.publish(f"{PREFIX}/{robot}/{kind}", json.dumps(payload), qos=1)

    def _event(self, robot: str, ts: datetime, kind: str, component: str, age_h: float) -> None:
        self._send(
            robot,
            "event",
            {
                "robot": robot,
                "ts": ts.isoformat(),
                "kind": kind,
                "component": component,
                "age_h": age_h,
            },
        )

    def _apply(self, target: str, cmd: dict, ts: datetime) -> None:
        kind = cmd.get("type")
        if target == "fleet":
            if kind == "load":
                self.start_load(int(cmd["robots"]), int(cmd["seconds"]))
            return
        if target not in self.names:
            return
        i = self.names.index(target)
        if kind == "replace" and cmd.get("component") in COMPONENT_KEYS:
            comp = cmd["component"]
            age = float(self.sim.age_h[i, COMPONENT_KEYS.index(comp)])
            self.sim.replace(i, comp)
            self._event(target, ts, "replaced", comp, age)
        elif kind == "fault" and cmd.get("fault") in FAULT_KEYS:
            self.sim.inject_fault(i, cmd["fault"], int(cmd.get("hours", 24)))
        elif kind == "workload":
            self.sim.set_workload(i, float(cmd["value"]))

    def publish_step(self, ts: datetime) -> None:
        while True:
            try:
                target, cmd = self.commands.get_nowait()
            except queue.Empty:
                break
            try:
                self._apply(target, cmd, ts)
            except (KeyError, TypeError, ValueError):
                log.warning("invalid command for %s", target)
        s = self.sim.step()
        for i, robot in enumerate(self.names):
            if s.online[i]:
                self._send(robot, "telemetry", telemetry_message(robot, i, s, ts))
            self._send(robot, "truth", truth_message(robot, i, s, ts))
            for c, comp in enumerate(COMPONENT_KEYS):
                if s.failed[i, c]:
                    self._event(robot, ts, "failed", comp, float(s.age_h[i, c]))

    def _wait_for_platform(self, ts: datetime) -> None:
        """The broker drops messages nobody is subscribed to, so the first hour is repeated until
        ingest has it. Otherwise the history would be lost whenever ingest starts second."""
        s = self.sim.step()
        s.online[:] = True
        while not self.received.is_set() and not self.stop.is_set():
            for i, robot in enumerate(self.names):
                self._send(robot, "telemetry", telemetry_message(robot, i, s, ts))
            self.received.wait(1)

    def start_load(self, robots: int, seconds: int) -> None:
        if self.load_thread and self.load_thread.is_alive():
            log.info("load test already running")
            return
        robots, seconds = min(max(robots, 1), 2000), min(max(seconds, 5), 900)

        def run() -> None:
            sim = FleetSimulator(robots, 99, FleetConfig(random_start=True))
            end = time.monotonic() + seconds
            log.info("load test: %d virtual robots for %d s", robots, seconds)
            while time.monotonic() < end and not self.stop.is_set():
                t0 = time.monotonic()
                s, ts = sim.step(), datetime.now(UTC)
                for i in np.nonzero(s.online)[0]:
                    name = f"LOAD-{i:04d}"
                    self._send(name, "telemetry", telemetry_message(name, i, s, ts))
                self.stop.wait(max(0.0, 1.0 - (time.monotonic() - t0)))
            log.info("load test finished")

        self.load_thread = threading.Thread(target=run, daemon=True)
        self.load_thread.start()

    def run(self) -> None:
        host = os.environ.get("MQTT_HOST", "localhost")
        self.client.connect_async(host, int(os.environ.get("MQTT_PORT", "1883")))
        self.client.loop_start()
        while not self.client.is_connected() and not self.stop.wait(0.2):
            pass
        if self.fresh and self.history:
            # Back-dated history so models and charts have context from the first minute.
            t0 = datetime.now(UTC) - timedelta(seconds=self.history * self.step_seconds)
            self._wait_for_platform(t0)
            for k in range(1, self.history):
                if self.stop.is_set():
                    break
                self.publish_step(t0 + timedelta(seconds=k * self.step_seconds))
                time.sleep(0.01)
        next_step = time.monotonic()
        while not self.stop.is_set():
            self.publish_step(datetime.now(UTC))
            if self.sim.hour % 10 == 0:
                self._save_state()
            next_step = max(next_step + self.step_seconds, time.monotonic())
            self.stop.wait(next_step - time.monotonic())
        self._save_state()
        self.client.disconnect()
        self.client.loop_stop()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    pub = Publisher()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: pub.stop.set())
    pub.run()


if __name__ == "__main__":
    main()
