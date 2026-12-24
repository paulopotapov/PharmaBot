# Connecting robots

The platform knows one message format, the telemetry contract, and nothing about robot brands. Everything specific to a robot stays in an adapter in front of it. The simulator is the first robot that speaks the contract, and a physical one replaces it without changes elsewhere.

```mermaid
flowchart LR
  A[ROS 2 topics] --> R[ros2 adapter]
  B[VDA 5050 state<br>ctrlX, ROKIT and others] --> V[vda5050 adapter]
  C[Vendor interface<br>Reeman and others] --> M[mapping file]
  S[Simulator] --> T
  R & V & M --> T[Telemetry contract<br>MQTT] --> P[Platform]
```

**Monitoring only.** No adapter contains code that moves, stops or configures a robot. The VDA 5050 adapter subscribes to `state` and never publishes to the robot's broker.

## What has been tested

| Adapter | Tested with | Not tested |
|---|---|---|
| ROS 2 | Messages built from the published `sensor_msgs` and `nav_msgs` definitions | A running ROS graph or a robot |
| VDA 5050 | Messages that follow the published schemas of versions 2.1 and 3.0 | A Bosch Rexroth system or another real robot |
| Vendor mapping | An invented message, to test the mechanism | Any vendor. Reeman does not publish its field names, so the mapping file is empty until somebody fills it in from the vendor's documentation. |

## The contract

One JSON message per robot and operating hour on `pharmabot/v1/<robot>/telemetry`:

```json
{
  "v": 2,
  "robot": "PB-21",
  "ts": "2026-12-24T14:00:00Z",
  "hour": 1532,
  "in_service": true,
  "channels": {"battery_soc": 71.5, "motor_left_vib_mms": 1.9},
  "age_h": {"battery": 1532, "motor_left": 410, "motor_right": 1532, "casters": 230,
            "lidar": 1532, "fan": 877, "controller": 1532, "computer": 1532}
}
```

- **Leave out what the robot does not measure.** Missing readings are normal. The interface shows how much of the data behind an estimate was real.
- **The age of every part is required.** The models depend on it, and robots rarely know it. The adapters keep it in a small file next to them.
- A replacement or failure goes to `pharmabot/v1/<robot>/event`.
- Values outside the physical range of a channel are stored as missing. Messages dated more than a minute in the future are refused.

JSON schemas for other languages: [telemetry](../robot-adapters/contract/telemetry.schema.json), [event](../robot-adapters/contract/event.schema.json).

### Channels

<!-- table:channels -->
| Channel | Meaning | Unit | Physical range | Component |
|---|---:|---:|---:|---:|
| `payload_kg` | Payload | kg | 0 to 120 | Operation |
| `speed_mps` | Mean speed | m/s | 0 to 3 | Operation |
| `distance_km` | Distance per hour | km | 0 to 10 | Operation |
| `ambient_c` | Ambient temperature | °C | -20 to 60 | Operation |
| `battery_soc` | State of charge | % | 0 to 100 | Battery pack |
| `battery_soh_pct` | State of health | % | 30 to 100 | Battery pack |
| `battery_sag_v` | Voltage sag under load | V | 0 to 20 | Battery pack |
| `battery_current_a` | Pack current | A | 0 to 150 | Battery pack |
| `battery_temp_c` | Pack temperature | °C | -20 to 90 | Battery pack |
| `battery_res_mohm` | Internal resistance | mΩ | 5 to 400 | Battery pack |
| `motor_left_current_a` | Left motor current | A | 0 to 80 | Left drive motor |
| `motor_left_temp_c` | Left motor temperature | °C | -20 to 160 | Left drive motor |
| `motor_left_vib_mms` | Left motor vibration | mm/s | 0 to 60 | Left drive motor |
| `motor_right_current_a` | Right motor current | A | 0 to 80 | Right drive motor |
| `motor_right_temp_c` | Right motor temperature | °C | -20 to 160 | Right drive motor |
| `motor_right_vib_mms` | Right motor vibration | mm/s | 0 to 60 | Right drive motor |
| `caster_vib_mms` | Caster vibration | mm/s | 0 to 60 | Caster wheels |
| `caster_impact_g` | Peak wheel impact | g | 0 to 40 | Caster wheels |
| `lidar_jitter_pct` | LiDAR spindle jitter | % | 0 to 50 | LiDAR spindle |
| `lidar_temp_c` | LiDAR temperature | °C | -20 to 110 | LiDAR spindle |
| `lidar_signal_pct` | LiDAR valid returns | % | 0 to 100 | LiDAR spindle |
| `fan_rpm` | Fan speed | rpm | 0 to 9000 | Cooling fan |
| `fan_duty_pct` | Fan drive | % | 0 to 100 | Cooling fan |
| `ctrl_temp_c` | Motor controller temperature | °C | -20 to 140 | Motor controller |
| `ctrl_faults_ph` | Controller faults per hour | 1/h | 0 to 500 | Motor controller |
| `ctrl_comm_err_pct` | Controller bus errors | % | 0 to 100 | Motor controller |
| `cpu_temp_c` | Computer temperature | °C | -20 to 120 | Onboard computer |
| `cpu_load_pct` | Computer load | % | 0 to 100 | Onboard computer |
| `mem_used_pct` | Memory in use | % | 0 to 100 | Onboard computer |
<!-- end -->

## What each source can deliver

| Channel group | ROS 2 standard messages | VDA 5050 |
|---|---|---|
| Charge, health, current | Yes | Yes |
| Battery temperature | Yes | No |
| Speed and distance | Yes | Yes |
| Load | No | Yes, if the robot weighs it |
| Motor, computer and room temperature | Yes, if published | No |
| Vibration and impact | No standard message | No |
| Controller faults | No | Counted from the error list |

Vibration carries most of the information about bearings and wheels, so a robot without it needs an added sensor before the forecasts for those parts mean much.

## Run an adapter

```sh
export MQTT_HOST=... MQTT_USERNAME=robot MQTT_PASSWORD=...
python -m pharmabot_adapters.ros2 --robot PB-21
python -m pharmabot_adapters.vda5050 --source fleet-broker --manufacturer ACME --serial 0042 --robot PB-21
```

Then read [what a real deployment needs](cards/prognosis-model.md#before-using-it-on-real-robots). The shipped models have only ever seen simulated robots.
