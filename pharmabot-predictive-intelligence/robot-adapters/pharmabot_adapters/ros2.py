"""ROS 2 robots, through standard messages only.

    python -m pharmabot_adapters.ros2 --robot PB-21

| Topic                  | Message                          | Channels                             |
| /battery_state         | sensor_msgs/BatteryState         | charge, health, current, temperature |
| /odom                  | nav_msgs/Odometry                | speed, distance                      |
| /motor_left/temperature, /motor_right/temperature, /computer/temperature, /ambient/temperature
|                        | sensor_msgs/Temperature          | temperatures                         |

Topic names differ between robots; remap them with ROS (`--ros-args -r odom:=/base/odom`).
Vibration has no standard message for an hourly level, so it stays missing until a robot offers it.

The translation is separate from rclpy, which only exists inside a ROS installation, so that it is
tested everywhere. It has been tested with messages of the published definitions, not on a robot.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from .base import HourlyAggregator, PartLog, payload, topic

TEMPERATURES = {
    "motor_left/temperature": "motor_left_temp_c",
    "motor_right/temperature": "motor_right_temp_c",
    "computer/temperature": "cpu_temp_c",
    "ambient/temperature": "ambient_c",
}


class Translator:
    def __init__(self, out: HourlyAggregator):
        self.out = out
        self._last_odom: float | None = None

    def battery(self, m: Any) -> None:
        self.out.reading("battery_soc", 100 * m.percentage)
        self.out.reading("battery_current_a", abs(m.current))
        self.out.reading("battery_temp_c", m.temperature)
        if m.design_capacity > 0:  # NaN when unknown, which is not greater than zero
            self.out.reading("battery_soh_pct", 100 * m.capacity / m.design_capacity)

    def odometry(self, m: Any) -> None:
        v = m.twist.twist.linear
        speed = (v.x**2 + v.y**2) ** 0.5
        now = m.header.stamp.sec + m.header.stamp.nanosec / 1e9
        if speed > 0.02:  # the contract asks for the mean speed while moving
            self.out.reading("speed_mps", speed)
        if self._last_odom is not None and 0 < now - self._last_odom < 5:
            self.out.reading("distance_km", speed * (now - self._last_odom) / 1000)
        self._last_odom = now

    def temperature(self, channel: str, m: Any) -> None:
        self.out.reading(channel, m.temperature)


def main() -> None:
    import paho.mqtt.client as mqtt
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data as qos
    from sensor_msgs.msg import BatteryState, Temperature

    p = argparse.ArgumentParser(description="ROS 2 to PharmaBot telemetry")
    p.add_argument("--robot", required=True)
    p.add_argument("--parts", type=Path, default=Path("parts.json"))
    args, ros_args = p.parse_known_args()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.username_pw_set(os.environ.get("MQTT_USERNAME"), os.environ.get("MQTT_PASSWORD"))
    client.connect_async(os.environ.get("MQTT_HOST", "localhost"))
    client.loop_start()
    out = HourlyAggregator(args.robot, PartLog.open(args.parts))
    translate = Translator(out)

    def tick() -> None:
        if message := out.flush():
            client.publish(topic(args.robot), payload(message), qos=1)

    rclpy.init(args=ros_args)
    node = Node("pharmabot_telemetry")
    node.create_subscription(BatteryState, "battery_state", translate.battery, qos)
    node.create_subscription(Odometry, "odom", translate.odometry, qos)
    for name, channel in TEMPERATURES.items():
        node.create_subscription(
            Temperature, name, lambda m, c=channel: translate.temperature(c, m), qos
        )
    node.create_timer(10.0, tick)
    rclpy.spin(node)


if __name__ == "__main__":
    main()
