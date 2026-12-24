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
    low: float  # readings outside [low, high] are physically impossible and count as missing
    high: float


@dataclass(frozen=True)
class Component:
    key: str
    label: str
    mean_life_h: float
    channels: tuple[str, ...]
    service_action: str
    inspect: str  # what a technician should look at first


@dataclass(frozen=True)
class Fault:
    label: str
    component: str
    held_out: bool = False  # never simulated for training, so it tests unseen failure modes


CHANNELS: tuple[Channel, ...] = (
    Channel("payload_kg", "Payload", "kg", "operation", 0, 120),
    Channel("speed_mps", "Mean speed", "m/s", "operation", 0, 3),
    Channel("distance_km", "Distance per hour", "km", "operation", 0, 10),
    Channel("ambient_c", "Ambient temperature", "°C", "operation", -20, 60),
    Channel("battery_soc", "State of charge", "%", "battery", 0, 100),
    Channel("battery_soh_pct", "State of health", "%", "battery", 30, 100),
    Channel("battery_sag_v", "Voltage sag under load", "V", "battery", 0, 20),
    Channel("battery_current_a", "Pack current", "A", "battery", 0, 150),
    Channel("battery_temp_c", "Pack temperature", "°C", "battery", -20, 90),
    Channel("battery_res_mohm", "Internal resistance", "mΩ", "battery", 5, 400),
    Channel("motor_left_current_a", "Left motor current", "A", "motors", 0, 80),
    Channel("motor_left_temp_c", "Left motor temperature", "°C", "motors", -20, 160),
    Channel("motor_left_vib_mms", "Left motor vibration", "mm/s", "motors", 0, 60),
    Channel("motor_right_current_a", "Right motor current", "A", "motors", 0, 80),
    Channel("motor_right_temp_c", "Right motor temperature", "°C", "motors", -20, 160),
    Channel("motor_right_vib_mms", "Right motor vibration", "mm/s", "motors", 0, 60),
    Channel("caster_vib_mms", "Caster vibration", "mm/s", "motors", 0, 60),
    Channel("caster_impact_g", "Peak wheel impact", "g", "motors", 0, 40),
    Channel("lidar_jitter_pct", "LiDAR spindle jitter", "%", "electronics", 0, 50),
    Channel("lidar_temp_c", "LiDAR temperature", "°C", "electronics", -20, 110),
    Channel("lidar_signal_pct", "LiDAR valid returns", "%", "electronics", 0, 100),
    Channel("fan_rpm", "Fan speed", "rpm", "electronics", 0, 9000),
    Channel("fan_duty_pct", "Fan drive", "%", "electronics", 0, 100),
    Channel("ctrl_temp_c", "Motor controller temperature", "°C", "electronics", -20, 140),
    Channel("ctrl_faults_ph", "Controller faults per hour", "1/h", "electronics", 0, 500),
    Channel("ctrl_comm_err_pct", "Controller bus errors", "%", "electronics", 0, 100),
    Channel("cpu_temp_c", "Computer temperature", "°C", "electronics", -20, 120),
    Channel("cpu_load_pct", "Computer load", "%", "electronics", 0, 100),
    Channel("mem_used_pct", "Memory in use", "%", "electronics", 0, 100),
)

COMPONENTS: tuple[Component, ...] = (
    Component(
        "battery",
        "Battery pack",
        3300,
        (
            "battery_soc",
            "battery_soh_pct",
            "battery_res_mohm",
            "battery_sag_v",
            "battery_current_a",
            "battery_temp_c",
        ),
        "Replace battery pack",
        "cell balance, terminals and pack temperature",
    ),
    Component(
        "motor_left",
        "Left drive motor",
        2200,
        ("motor_left_vib_mms", "motor_left_temp_c", "motor_left_current_a"),
        "Replace left motor bearing",
        "motor bearing, mechanical resistance and cooling",
    ),
    Component(
        "motor_right",
        "Right drive motor",
        2200,
        ("motor_right_vib_mms", "motor_right_temp_c", "motor_right_current_a"),
        "Replace right motor bearing",
        "motor bearing, mechanical resistance and cooling",
    ),
    Component(
        "casters",
        "Caster wheels",
        1600,
        ("caster_vib_mms", "caster_impact_g"),
        "Replace caster set",
        "tread wear, flat spots and swivel play",
    ),
    Component(
        "lidar",
        "LiDAR spindle",
        4300,
        ("lidar_jitter_pct", "lidar_temp_c", "lidar_signal_pct"),
        "Replace LiDAR unit",
        "window cleanliness, spindle noise and airflow",
    ),
    Component(
        "fan",
        "Cooling fan",
        2000,
        ("fan_rpm", "fan_duty_pct"),
        "Replace cooling fan",
        "dust on the grille, blade damage and bearing noise",
    ),
    Component(
        "controller",
        "Motor controller",
        3800,
        ("ctrl_temp_c", "ctrl_faults_ph", "ctrl_comm_err_pct"),
        "Replace motor controller",
        "connectors, cable shielding and heat sink",
    ),
    Component(
        "computer",
        "Onboard computer",
        5000,
        ("cpu_temp_c", "cpu_load_pct", "mem_used_pct"),
        "Replace onboard computer",
        "thermal paste, storage health and running processes",
    ),
)

# Transient faults. They are anomalies, not wear, although they accelerate wear while active.
FAULTS: dict[str, Fault] = {
    "motor_overload": Fault("Left motor overload", "motor_left"),
    "motor_misaligned": Fault("Right motor misaligned", "motor_right"),
    "wheel_impact": Fault("Caster impact", "casters"),
    "battery_cell": Fault("Weak battery cell", "battery"),
    "lidar_heating": Fault("LiDAR overheating", "lidar"),
    "fan_obstruction": Fault("Fan obstruction", "fan"),
    "bus_errors": Fault("Controller bus errors", "controller"),
    "runaway_process": Fault("Runaway process", "computer"),
    "brake_drag": Fault("Brake drag", "motor_right", held_out=True),
}
SENSOR_FAULTS = ("stuck", "drift", "dropout", "spikes")

CHANNEL_KEYS = tuple(c.key for c in CHANNELS)
COMPONENT_KEYS = tuple(c.key for c in COMPONENTS)
FAULT_KEYS = tuple(FAULTS)
N_CHANNELS = len(CHANNELS)
N_COMPONENTS = len(COMPONENTS)

STEP_HOURS = 1.0  # one telemetry sample summarises one operating hour
WINDOW = 48  # hours the models look back on
RUL_CAP_H = 720.0  # beyond 30 days the estimate is reported as "30+ days"
RISK_HORIZON_H = 168.0  # failure risk is the probability of failing within 7 days
CONTRACT_VERSION = 2  # of the telemetry message, see robot-adapters/contract
