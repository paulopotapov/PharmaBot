"""Robots and fleet managers that speak VDA 5050, the open interface for mobile robots.

    python -m pharmabot_adapters.vda5050 --source factory-broker --robot PB-21 \\
        --manufacturer ACME --serial 0042

This is the route for robots that run behind Bosch Rexroth ctrlX or ROKIT: Bosch documents a
VDA 5050 connection for them. Only the `state` topic is read. Nothing is published to the
robot's broker, so no order or instant action can ever leave this program.

The standard describes logistics, not wear. It carries charge, battery health and current, speed,
load and errors; vibration and temperatures are not part of it and stay missing.

Tested against the published schemas of versions 2.1 and 3.0, not against a real robot.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import paho.mqtt.client as mqtt

from .base import HourlyAggregator, PartLog, payload, topic

log = logging.getLogger("vda5050")


class Translator:
    def __init__(self, out: HourlyAggregator):
        self.out = out
        self._last: float | None = None
        self._active: set[str] = set()

    def state(self, m: dict) -> None:
        now = datetime.fromisoformat(m["timestamp"]).timestamp()
        # version 2 calls it batteryState, version 3 powerSupply
        power = m.get("powerSupply") or m.get("batteryState") or {}
        self.out.reading("battery_soc", power.get("stateOfCharge", power.get("batteryCharge")))
        self.out.reading("battery_soh_pct", power.get("batteryHealth"))
        current = power.get("batteryCurrent")
        self.out.reading("battery_current_a", None if current is None else abs(current))
        self.out.in_service = m.get("operatingMode") != "SERVICE"
        if "loads" in m:  # left out when the robot cannot tell
            weights = [load.get("weight") for load in m["loads"]]
            if None not in weights:
                self.out.reading("payload_kg", sum(weights))
        if (v := m.get("velocity")) and m.get("driving"):
            speed = (v.get("vx", 0) ** 2 + v.get("vy", 0) ** 2) ** 0.5
            self.out.reading("speed_mps", speed)
            if self._last is not None and 0 < now - self._last < 60:
                self.out.reading("distance_km", speed * (now - self._last) / 1000)
        self._last = now
        active = {e["errorType"] for e in m.get("errors", [])}
        self.out.reading("ctrl_faults_ph", len(active - self._active))  # count each error once
        self._active = active


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="VDA 5050 to PharmaBot telemetry")
    p.add_argument("--source", required=True, help="broker of the robot or its fleet manager")
    p.add_argument("--interface", default="uagv", help="first level of the VDA 5050 topic")
    p.add_argument("--major", default="v2", help="major version in the topic: v2 or v3")
    p.add_argument("--manufacturer", required=True)
    p.add_argument("--serial", required=True)
    p.add_argument("--robot", required=True, help="name on this platform, for example PB-21")
    p.add_argument("--parts", type=Path, default=Path("parts.json"))
    a = p.parse_args()

    out = HourlyAggregator(a.robot, PartLog.open(a.parts))
    translate = Translator(out)
    env = os.environ.get
    platform = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    platform.username_pw_set(env("MQTT_USERNAME"), env("MQTT_PASSWORD"))
    platform.connect_async(env("MQTT_HOST", "localhost"))
    platform.loop_start()

    source = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if env("SOURCE_USERNAME"):
        source.username_pw_set(env("SOURCE_USERNAME"), env("SOURCE_PASSWORD"))
    path = f"{a.interface}/{a.major}/{a.manufacturer}/{a.serial}/state"
    source.on_connect = lambda c, *_: c.subscribe(path)

    def receive(_client: mqtt.Client, _data: object, m: mqtt.MQTTMessage) -> None:
        try:
            translate.state(json.loads(m.payload))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            log.warning("ignored a state message: %s", e)
        if message := out.flush():
            platform.publish(topic(a.robot), payload(message), qos=1)

    source.on_message = receive
    source.connect_async(a.source)
    source.loop_start()
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
