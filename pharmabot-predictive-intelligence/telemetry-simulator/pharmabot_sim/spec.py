"""Single source of truth for channels, components and faults.

Every service imports this module, so the database columns, the model inputs and the
3D component map cannot drift apart. `digital-twin/component-map.json` mirrors it for the
frontend and a test checks that both agree.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Channel:
    key: str
    label: str
    unit: str
    group: str


@dataclass(frozen=True)
class Component:
    key: str
    label: str
    mean_life_h: float
    channels: tuple[str, ...]
    service_action: str


CHANNELS: tuple[Channel, ...] = (
    Channel("payload_kg", "Payload", "kg", "operation"),
    Channel("speed_mps", "Mean speed", "m/s", "operation"),
    Channel("distance_km", "Distance per hour", "km", "operation"),
    Channel("ambient_c", "Ambient temperature", "°C", "operation"),
    Channel("battery_soc", "State of charge", "%", "battery"),
    Channel("battery_sag_v", "Voltage sag under load", "V", "battery"),
    Channel("battery_current_a", "Pack current", "A", "battery"),
    Channel("battery_temp_c", "Pack temperature", "°C", "battery"),
    Channel("motor_left_current_a", "Left motor current", "A", "motors"),
    Channel("motor_left_temp_c", "Left motor temperature", "°C", "motors"),
    Channel("motor_left_vib_mms", "Left motor vibration", "mm/s", "motors"),
    Channel("motor_right_current_a", "Right motor current", "A", "motors"),
    Channel("motor_right_temp_c", "Right motor temperature", "°C", "motors"),
    Channel("motor_right_vib_mms", "Right motor vibration", "mm/s", "motors"),
    Channel("caster_vib_mms", "Caster vibration", "mm/s", "motors"),
    Channel("lidar_jitter_pct", "LiDAR spindle jitter", "%", "electronics"),
    Channel("lidar_temp_c", "LiDAR temperature", "°C", "electronics"),
    Channel("fan_rpm", "Fan speed", "rpm", "electronics"),
    Channel("cpu_temp_c", "Computer temperature", "°C", "electronics"),
)

COMPONENTS: tuple[Component, ...] = (
    Component(
        "battery",
        "Battery pack",
        3300,
        ("battery_soc", "battery_sag_v", "battery_current_a", "battery_temp_c"),
        "Replace battery pack",
    ),
    Component(
        "motor_left",
        "Left drive motor",
        2200,
        ("motor_left_vib_mms", "motor_left_temp_c", "motor_left_current_a"),
        "Replace left motor bearing",
    ),
    Component(
        "motor_right",
        "Right drive motor",
        2200,
        ("motor_right_vib_mms", "motor_right_temp_c", "motor_right_current_a"),
        "Replace right motor bearing",
    ),
    Component("casters", "Caster wheels", 1600, ("caster_vib_mms",), "Replace caster set"),
    Component(
        "lidar", "LiDAR spindle", 4300, ("lidar_jitter_pct", "lidar_temp_c"), "Replace LiDAR unit"
    ),
    Component("fan", "Cooling fan", 2000, ("fan_rpm", "cpu_temp_c"), "Replace cooling fan"),
)

# Transient faults. They are anomalies, not wear, although they accelerate wear while active.
FAULTS: dict[str, dict[str, str]] = {
    "motor_overload": {"label": "Left motor overload", "component": "motor_left"},
    "wheel_impact": {"label": "Caster impact", "component": "casters"},
    "battery_cell": {"label": "Weak battery cell", "component": "battery"},
    "lidar_heating": {"label": "LiDAR overheating", "component": "lidar"},
    "fan_obstruction": {"label": "Fan obstruction", "component": "fan"},
}

CHANNEL_KEYS = tuple(c.key for c in CHANNELS)
COMPONENT_KEYS = tuple(c.key for c in COMPONENTS)
FAULT_KEYS = tuple(FAULTS)
N_CHANNELS = len(CHANNELS)
N_COMPONENTS = len(COMPONENTS)

STEP_HOURS = 1.0  # one telemetry sample summarises one operating hour
WINDOW = 48  # samples the models look back on
RUL_CAP_H = 720.0  # beyond 30 days the estimate is reported as "30+ days"
RISK_HORIZON_H = 168.0  # failure risk is the probability of failing within 7 days
