# Dataset card

**This is simulated data.** No reading comes from a physical robot.

The dataset is not stored in the repository. It is generated from a specification in [`dataset.py`](../../machine-learning/pharmabot_ml/dataset.py), and the same specification always gives the same bytes. The new model for remaining life learned from these robots:

<!-- table:data-facts -->
| Property | Value |
|---|---:|
| Robots | 480 |
| Robots with usual work at 22 °C | 240 |
| Robots with other work | 240, 0.7 to 1.5 times as much, at 16 to 32 °C |
| Robots that had worked for 6,000 h before | 120 |
| Operating hours recorded per robot | 6,000 |
| Robot hours | 2,880,000 |
| Part failures | 9,079 |
| Readings missing | 0.83% |
| Hours with a fault | 2.13% |
| Hours with a broken sensor | 2.31% |
| Labels cut short by an early replacement | 5.9% |
| Robots whose parts are replaced by age | 25% |
| Seeds | 1234, and 1300 to 1309 |
| SHA-256 | `7365bedf84c2c5dbafa895d0011fa62c6bc14efac0778dc48cdca709c6640519` |
<!-- end -->

The fingerprint covers every reading and label. Training recomputes it.

The first 240 robots are the whole dataset of release 2.0.0, from which its models and the autoencoder learned ([its card](../../benchmarks/archive/v2.0.0/dataset.md)). The other half was added for PPI-1200. Robots that had already worked matter, because in a fleet that begins with new parts the only old parts are those that last.

Other robots, with other seeds, calibrate, choose and judge the models. The [protocol](../validation/protocol.md) lists them.

## How wear works

Every component has a hidden damage level that grows at random, faster under stress. It fails at 1. Each part also has its own quality, so two identical robots age differently.

| Component | What speeds up wear |
|---|---|
| Battery pack | Heat, current and activity. Worn out at 70% state of health |
| Drive motors | Load to the third power (Lundberg-Palmgren) and heat |
| Caster wheels | Load times distance (Archard) and impacts |
| LiDAR spindle | Heat and temperature swings |
| Cooling fan | Speed, heat and dust |
| Motor controller | Heat and temperature swings (Coffin-Manson) |
| Onboard computer | Heat and load |

The laws are textbook ones. The constants were chosen by hand to be plausible and were not measured.

## How robots are used

Four profiles (ward, pharmacy, night and laboratory) differ in workload, daily peak and weekend work. Room temperature follows the time of day and the season.

In the added half, ten small fleets each have their own share of the usual work, from 0.7 to 1.5, and their own site temperature, from 16 to 32 °C.

## What goes wrong

- **Faults:** nine types. One of them, brake drag, never appears in development data.
- **Sensors:** they stick, drift, drop out or spike. Single readings and whole hours go missing.
- **Early replacement:** a quarter of the robots have parts replaced by age. For those parts the true life is unknown, and the label is only a lower bound.

## Channels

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

Readings outside the physical range count as missing.

## Labels

| Label | Meaning |
|---|---|
| Remaining life | Operating hours until damage reaches 1, capped at 720 |
| Fails within 7 days | Remaining life is 168 hours or less |
| Fault | Which transient fault is active |

Damage itself is never given to a model.

## What it cannot tell you

- How often real robots fail. Component lives were chosen, not observed.
- Failure modes nobody modelled, such as water, vandalism or software updates.
- Two faults at once on the same robot.
