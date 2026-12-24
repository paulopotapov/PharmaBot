"""Vectorised degradation and sensor model.

Each robot has eight wearing components with a hidden damage state in [0, 1]; a component
fails at 1. Damage grows as a gamma process whose rate follows textbook stress laws:

* battery           calendar ageing plus cycle ageing, both with an Arrhenius temperature factor;
                    the pack is worn out when its state of health reaches 70%
* motor bearings    Lundberg-Palmgren load-life law (load cubed) times Arrhenius
* casters           Archard wear (load times sliding distance) plus damage from impacts
* LiDAR             running hours times Arrhenius plus thermal cycling
* fan               running speed times Arrhenius, faster in dusty sites
* motor controller  Arrhenius plus thermal cycling (Coffin-Manson, swing squared)
* computer          Arrhenius times load

Robots follow different duty profiles, rest at different times and may be maintained
preventively. Sensors never expose damage directly. They mix it with load, ambient
temperature, a unit-specific offset and noise, and they fail too: they stick, drift, drop out
or spike, and whole hours can go missing.

The constants are plausible, not measured on a real robot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .spec import (
    CHANNEL_KEYS,
    COMPONENT_KEYS,
    COMPONENTS,
    FAULT_KEYS,
    FAULTS,
    N_CHANNELS,
    N_COMPONENTS,
    SENSOR_FAULTS,
)

C = {k: i for i, k in enumerate(COMPONENT_KEYS)}
CH = {k: i for i, k in enumerate(CHANNEL_KEYS)}
MEAN_LIFE = np.array([c.mean_life_h for c in COMPONENTS])
FAULT_COMPONENT = np.array([C[FAULTS[k].component] for k in FAULT_KEYS])
TRAINABLE_FAULTS = np.array([i for i, k in enumerate(FAULT_KEYS) if not FAULTS[k].held_out])
# Scales the stress laws so that the average life of the default fleet matches `mean_life_h`.
RATE_SCALE = np.array([0.476, 0.592, 0.592, 0.494, 0.811, 0.696, 1.415, 0.681])
KELVIN = 273.15
SOH_AT_END_OF_LIFE = 70.0


@dataclass(frozen=True)
class Profile:
    """How a robot is used: workload range, hour of its daily peak, width of the peak in hours,
    share of the activity that never stops, and how much work is left at weekends."""

    key: str
    label: str
    workload: tuple[float, float]
    peak_h: float
    width_h: float
    floor: float
    weekend: float


PROFILES: tuple[Profile, ...] = (
    Profile("ward", "Ward rounds, day shift", (0.7, 1.25), 14, 5.0, 0.22, 0.75),
    Profile("pharmacy", "Pharmacy, around the clock", (0.6, 1.1), 13, 11.0, 0.55, 0.95),
    Profile("night", "Night supply runs", (0.6, 1.15), 1, 4.5, 0.20, 0.9),
    Profile("laboratory", "Laboratory samples, heavy", (0.95, 1.4), 11, 4.5, 0.25, 0.4),
)


@dataclass(frozen=True)
class FleetConfig:
    """Everything that shapes a virtual fleet. The same config and seed give the same data."""

    fault_rate_per_h: float = 1 / 900
    intermittent_share: float = 0.35  # faults that come and go instead of staying on
    held_out_faults: bool = False  # also simulate failure modes that training never sees
    sensor_fault_rate_per_h: float = 1 / 2500
    missing_rate: float = 0.004  # single readings lost
    gap_rate_per_h: float = 1 / 1200  # connection lost for some hours
    preventive_share: float = 0.0  # robots whose parts are replaced by age
    workload_scale: float = 1.0
    site_temp_c: float = 22.0
    profiles: tuple[str, ...] = field(default_factory=lambda: tuple(p.key for p in PROFILES))
    random_start: bool = False


def arrhenius(temp_c: np.ndarray, ref_c: float, ea_over_k: float = 4500.0) -> np.ndarray:
    """Rate multiplier relative to `ref_c`; about 1.6x per +10 degrees near room temperature."""
    return np.exp(ea_over_k * (1 / (ref_c + KELVIN) - 1 / (np.asarray(temp_c) + KELVIN)))


@dataclass
class Sample:
    """One operating hour for the whole fleet. Arrays are indexed by robot first."""

    hour: int
    channels: np.ndarray  # (n, channels), NaN where a reading is missing
    age_h: np.ndarray  # (n, components) hours since each component was installed
    damage: np.ndarray  # (n, components) hidden ground truth
    failed: np.ndarray  # (n, components) bool, component failed during this hour
    replaced: np.ndarray  # (n, components) bool, replaced preventively before this hour
    fault: np.ndarray  # (n,) active fault index or -1
    sensor_fault: np.ndarray  # (n,) index of the channel whose sensor misbehaves, or -1
    in_service: np.ndarray  # (n,) False while the robot is stopped for repair
    online: np.ndarray  # (n,) False while the connection is lost


class FleetSimulator:
    REPAIR_HOURS = 8

    def __init__(self, n: int, seed: int = 0, config: FleetConfig | None = None):
        self.n = n
        self.config = cfg = config or FleetConfig()
        self.rng = rng = np.random.default_rng(seed)
        self.hour = 0
        chosen = [p for p in PROFILES if p.key in cfg.profiles]
        self.profile = rng.integers(0, len(chosen), n)
        low, high, self.peak, self.width, self.floor, self.weekend = (
            np.array([(*p.workload, p.peak_h, p.width_h, p.floor, p.weekend) for p in chosen])
        )[self.profile].T
        self.profile_keys = [chosen[i].key for i in self.profile]
        self.workload = rng.uniform(low, high) * cfg.workload_scale
        self._workload_mean = self.workload.copy()
        self.site_temp = rng.normal(cfg.site_temp_c, 2.0, n)
        self.dust = rng.lognormal(0, 0.25, n)
        self.ambient_ar = np.zeros(n)
        self.unit_rate = rng.lognormal(0, 0.28, (n, N_COMPONENTS))
        self.offset = rng.normal(0, 1, (n, N_CHANNELS))
        self.damage = np.zeros((n, N_COMPONENTS))
        self.age_h = np.zeros((n, N_COMPONENTS))
        if cfg.random_start:
            self.damage = rng.uniform(0, 0.8, (n, N_COMPONENTS))
            self.age_h = self.damage * MEAN_LIFE / self.unit_rate
        # part of the fleet is maintained by age; those lives are censored, not failures
        self.scheduled = rng.random(n) < cfg.preventive_share
        self.service_at = np.full((n, N_COMPONENTS), np.inf)
        self._schedule(*np.nonzero(np.repeat(self.scheduled[:, None], N_COMPONENTS, 1)))
        self.soc = rng.uniform(50, 100, n)
        self.temp_motor = np.full((n, 2), 30.0)
        self.temp_batt = np.full(n, 26.0)
        self.temp_ctrl = np.full(n, 34.0)
        self.temp_cpu = np.full(n, 45.0)
        self.temp_lidar = np.full(n, 31.0)
        self.repair_left = np.zeros(n, int)
        self.fault = np.full(n, -1)
        self.fault_left = np.zeros(n, int)
        self.severity = np.zeros(n)
        self.intermittent = np.zeros(n, bool)
        self.sensor = np.full(n, -1)  # channel with a broken sensor
        self.sensor_kind = np.zeros(n, int)
        self.sensor_age = np.zeros(n, int)
        self.sensor_left = np.zeros(n, int)
        self.sensor_value = np.zeros(n)
        self.gap_left = np.zeros(n, int)

    # --- operator actions -------------------------------------------------------------
    def replace(self, robot: int, component: str) -> None:
        self._install(np.array([robot]), np.array([C[component]]))
        self.repair_left[robot] = self.REPAIR_HOURS

    def inject_fault(self, robot: int, fault: str, hours: int = 24, severity: float = 1.0) -> None:
        self.fault[robot] = FAULT_KEYS.index(fault)
        self.fault_left[robot] = hours
        self.severity[robot] = severity
        self.intermittent[robot] = False

    def break_sensor(self, robot: int, channel: str, kind: str, hours: int = 48) -> None:
        self.sensor[robot] = CH[channel]
        self.sensor_kind[robot] = SENSOR_FAULTS.index(kind)
        self.sensor_age[robot], self.sensor_left[robot] = 0, hours

    def set_workload(self, robot: int, workload: float) -> None:
        self.workload[robot] = self._workload_mean[robot] = float(np.clip(workload, 0.3, 2.0))

    def _install(self, robots: np.ndarray, comps: np.ndarray) -> None:
        self.damage[robots, comps] = 0
        self.age_h[robots, comps] = 0
        self.unit_rate[robots, comps] = self.rng.lognormal(0, 0.28, len(robots))
        planned = self.scheduled[robots]
        self._schedule(robots[planned], comps[planned])

    def _schedule(self, robots: np.ndarray, comps: np.ndarray) -> None:
        self.service_at[robots, comps] = MEAN_LIFE[comps] * self.rng.uniform(0.5, 0.95, len(robots))

    # --- one hour ---------------------------------------------------------------------
    def step(self) -> Sample:
        rng, n, d = self.rng, self.n, self.damage
        self.hour += 1
        tod, weekday = self.hour % 24, (self.hour // 24) % 7

        due = self.age_h >= self.service_at
        replaced = due & (self.repair_left == 0)[:, None]
        robots, comps = np.nonzero(replaced)
        if len(robots):
            self._install(robots, comps)
            self.repair_left[robots] = self.REPAIR_HOURS

        # operating conditions: daily peak, weekend rest and slow changes in workload
        pull = 0.01 * (self._workload_mean - self.workload)
        self.workload = np.clip(self.workload + pull + rng.normal(0, 0.012, n), 0.3, 2.2)
        in_service = self.repair_left == 0
        off_peak = (tod - self.peak + 12) % 24 - 12
        day = self.floor + 0.95 * np.exp(-((off_peak / self.width) ** 2))
        week = np.where(weekday >= 5, self.weekend, 1.0)
        activity = self.workload * day * week * rng.lognormal(0, 0.12, n) * in_service
        self.ambient_ar = 0.95 * self.ambient_ar + rng.normal(0, 0.25, n)
        season = 3 * np.sin(2 * np.pi * self.hour / 8760)
        ambient = (
            self.site_temp + season + 1.8 * np.sin(2 * np.pi * (tod - 9) / 24) + self.ambient_ar
        )
        payload = np.clip(rng.normal(13, 3.5, n) * (0.5 + 0.5 * self.workload), 0, 40) * in_service
        speed = np.clip(0.85 + rng.normal(0, 0.05, n) - 0.006 * payload, 0.3, 1.2) * in_service
        distance = activity * 1.25

        f = self._transient_faults(in_service)

        # drive motors: friction grows with bearing damage
        md = d[:, [C["motor_left"], C["motor_right"]]]
        torque = (0.45 + 0.022 * payload[:, None]) * (0.35 + 0.65 * activity[:, None])
        over = np.stack([f["motor_overload"], 0.9 * f["brake_drag"]], 1)
        shake = np.stack([np.zeros(n), f["motor_misaligned"]], 1)
        m_current = 0.5 * in_service[:, None] + 3.0 * torque * (1 + 0.7 * md**1.5) * (
            1 + 0.55 * over
        )
        target = ambient[:, None] + 4 + 1.15 * m_current**1.5 + 9 * md**2 + 12 * over + 3 * shake
        self.temp_motor += 0.6 * (target - self.temp_motor)

        # battery: resistance rises and capacity falls with damage
        bd = d[:, C["battery"]]
        current = 2.2 * in_service + m_current.sum(1) * 1.1 + 0.4 * activity
        resistance = 0.045 * (1 + 1.3 * bd) * (1 + 0.45 * f["battery_cell"])
        sag = current * resistance
        self.temp_batt += 0.5 * (
            ambient + 3 + 9 * current**2 * resistance / 5 + 7 * f["battery_cell"] - self.temp_batt
        )
        soh = 100 - (100 - SOH_AT_END_OF_LIFE) * bd
        charging = (self.soc < 28) | ((np.abs(off_peak) > 9) & (self.soc < 96)) | ~in_service
        self.soc = np.clip(
            np.where(charging, self.soc + 38, self.soc - 1.35 * current / (soh / 100)), 5, 100
        )

        # casters: rolling vibration plus shocks from thresholds and lift gaps
        cd = d[:, C["casters"]]
        caster_vib = (
            0.7 + 0.9 * speed + 0.015 * payload + 3.4 * cd**1.6 + 4.2 * f["wheel_impact"]
        ) * in_service
        impact = (
            0.5 + rng.gumbel(0.9, 0.18, n) * (0.6 + 0.5 * activity) * (1 + 1.1 * cd**1.4)
            + 6 * f["wheel_impact"]
        ) * in_service  # fmt: skip
        m_vib = (
            0.6
            + 0.7 * speed[:, None]
            + 0.25 * torque
            + 5.2 * md**2.1
            + 0.12 * caster_vib[:, None]
            + 1.6 * over
            + 3.4 * shake
        ) * in_service[:, None]

        # fan and computer: the fan drives harder when the computer gets warm
        ld, fd, pd = d[:, C["lidar"]], d[:, C["fan"]], d[:, C["computer"]]
        load = (
            np.clip(24 + 30 * np.clip(activity, 0, 1.6) + 16 * pd**1.8, 5, 97)
            + 38 * f["runaway_process"]
        ).clip(5, 99) * np.where(in_service, 1, 0.4)
        cooling = (1 - 0.45 * fd**1.5) * (1 - 0.4 * f["fan_obstruction"])
        duty = np.clip(32 + 1.5 * (self.temp_cpu - 45), 20, 100)
        fan_rpm = (900 + 42 * duty) * cooling
        airflow = 0.35 + 0.65 * fan_rpm / 3200
        self.temp_cpu += 0.7 * (
            ambient + 8 + (0.17 * load + 7) * (1 + 0.5 * pd**1.5) / airflow - self.temp_cpu
        )
        memory = 41 + 6 * np.clip(activity, 0, 1.6) + 17 * pd**1.6 + 24 * f["runaway_process"]

        # LiDAR
        before = self.temp_lidar
        self.temp_lidar = (
            ambient + 9 + 2 * np.clip(activity, 0, 1.5) + 6 * ld**1.5 + 13 * f["lidar_heating"]
        )
        jitter = 0.25 + 2.6 * ld**1.9 + 0.5 * f["lidar_heating"]
        signal = 97 - 2 * (self.dust - 1) - 15 * ld**1.7 - 5 * f["lidar_heating"]
        lidar_swing = np.abs(self.temp_lidar - before)

        # motor controller
        xd = d[:, C["controller"]]
        before = self.temp_ctrl
        self.temp_ctrl = before + 0.6 * (
            ambient + 9 + 0.16 * m_current.sum(1) ** 1.7 + 9 * xd**1.5 - before
        )
        ctrl_swing = np.abs(self.temp_ctrl - before)
        trips = rng.poisson((0.25 + 5.0 * xd**2.2 + 5 * f["bus_errors"]) * (0.4 + activity))
        bus = 0.12 + 1.5 * xd**1.8 + 3.5 * f["bus_errors"]

        clean = {
            "payload_kg": payload,
            "speed_mps": speed,
            "distance_km": distance,
            "ambient_c": ambient,
            "battery_soc": self.soc,
            "battery_soh_pct": soh,
            "battery_sag_v": sag,
            "battery_current_a": current,
            "battery_temp_c": self.temp_batt,
            "battery_res_mohm": 1000 * resistance,
            "motor_left_current_a": m_current[:, 0],
            "motor_left_temp_c": self.temp_motor[:, 0],
            "motor_left_vib_mms": m_vib[:, 0],
            "motor_right_current_a": m_current[:, 1],
            "motor_right_temp_c": self.temp_motor[:, 1],
            "motor_right_vib_mms": m_vib[:, 1],
            "caster_vib_mms": caster_vib,
            "caster_impact_g": impact,
            "lidar_jitter_pct": jitter,
            "lidar_temp_c": self.temp_lidar,
            "lidar_signal_pct": signal,
            "fan_rpm": fan_rpm,
            "fan_duty_pct": duty,
            "ctrl_temp_c": self.temp_ctrl,
            "ctrl_faults_ph": trips * in_service,
            "ctrl_comm_err_pct": bus,
            "cpu_temp_c": self.temp_cpu,
            "cpu_load_pct": load,
            "mem_used_pct": memory,
        }
        channels = self._measure(np.column_stack([clean[k] for k in CHANNEL_KEYS]), in_service)
        channels, online = self._break_sensors(channels)

        # damage increments
        rate = np.column_stack(
            [
                arrhenius(self.temp_batt, 30) * (0.35 + 0.06 * current + 0.6 * activity),
                *[
                    arrhenius(self.temp_motor[:, i], 36) * (0.35 + 4.4 * torque[:, 0] ** 3)
                    for i in range(2)
                ],
                1.9 * distance * (0.5 + payload / 26) + 0.05 + 0.02 * impact**2,
                arrhenius(self.temp_lidar, 34) * (0.8 + 0.05 * lidar_swing**2),
                self.dust * (duty / 45) * arrhenius(self.temp_cpu, 47),
                arrhenius(self.temp_ctrl, 45) * (0.7 + 0.012 * ctrl_swing**2),
                arrhenius(self.temp_cpu, 50) * (0.5 + load / 100),
            ]
        )
        rate *= self.unit_rate * (1 + 2.0 * d**2) * RATE_SCALE / MEAN_LIFE
        active = self.fault >= 0
        rate[active, FAULT_COMPONENT[self.fault[active]]] *= 1 + 2 * self.severity[active]
        rate *= in_service[:, None]
        shape = 0.6
        self.damage = d + rng.gamma(shape, 1 / shape, d.shape) * rate
        self.age_h += 1

        failed = self.damage >= 1
        sample = Sample(
            self.hour,
            channels,
            self.age_h.copy(),
            np.minimum(self.damage, 1),
            failed,
            replaced,
            self.fault.copy(),
            self.sensor.copy(),
            in_service,
            online,
        )

        self.repair_left = np.maximum(self.repair_left - 1, 0)
        robots, comps = np.nonzero(failed)
        if len(robots):
            self._install(robots, comps)
            self.repair_left[robots] = self.REPAIR_HOURS
            self.fault[robots] = -1
        self.fault_left = np.maximum(self.fault_left - 1, 0)
        self.fault[self.fault_left == 0] = -1
        self.sensor_left = np.maximum(self.sensor_left - 1, 0)
        self.sensor[self.sensor_left == 0] = -1
        self.gap_left = np.maximum(self.gap_left - 1, 0)
        return sample

    def _transient_faults(self, in_service: np.ndarray) -> dict[str, np.ndarray]:
        """Current strength of every fault, 0 when absent."""
        rng, cfg = self.rng, self.config
        start = (self.fault < 0) & in_service & (rng.random(self.n) < cfg.fault_rate_per_h)
        pool = np.arange(len(FAULT_KEYS)) if cfg.held_out_faults else TRAINABLE_FAULTS
        k = start.sum()
        self.fault[start] = rng.choice(pool, k)
        self.fault_left[start] = rng.integers(8, 36, k)
        self.severity[start] = rng.uniform(0.1, 1.0, k)
        self.intermittent[start] = rng.random(k) < cfg.intermittent_share
        # an intermittent fault shows in about 60% of its hours
        present = in_service & (~self.intermittent | (rng.random(self.n) < 0.6))
        return {k: self.severity * ((self.fault == i) & present) for i, k in enumerate(FAULT_KEYS)}

    # relative noise, unit offset (both as a fraction of a typical value) and typical value
    _NOISE = np.array(
        [
            {
                "payload_kg": (0.03, 0.01, 13),
                "speed_mps": (0.03, 0.01, 0.8),
                "distance_km": (0.03, 0.01, 1),
                "ambient_c": (0.01, 0.01, 22),
                "battery_soc": (0.01, 0, 60),
                "battery_soh_pct": (0.012, 0.022, 90),  # an estimate by the battery's own firmware
                "battery_sag_v": (0.05, 0.05, 0.4),
                "battery_current_a": (0.04, 0.03, 9),
                "battery_temp_c": (0.015, 0.02, 30),
                "battery_res_mohm": (0.05, 0.06, 60),
                "motor_left_current_a": (0.05, 0.05, 3),
                "motor_left_temp_c": (0.02, 0.02, 36),
                "motor_left_vib_mms": (0.10, 0.12, 1.6),
                "motor_right_current_a": (0.05, 0.05, 3),
                "motor_right_temp_c": (0.02, 0.02, 36),
                "motor_right_vib_mms": (0.10, 0.12, 1.6),
                "caster_vib_mms": (0.10, 0.12, 1.8),
                "caster_impact_g": (0.06, 0.08, 1.6),
                "lidar_jitter_pct": (0.12, 0.15, 0.5),
                "lidar_temp_c": (0.015, 0.02, 33),
                "lidar_signal_pct": (0.008, 0.01, 95),
                "fan_rpm": (0.015, 0.02, 2800),
                "fan_duty_pct": (0.01, 0.01, 35),
                "ctrl_temp_c": (0.015, 0.02, 40),
                "ctrl_faults_ph": (0, 0, 1),  # a counter
                "ctrl_comm_err_pct": (0.12, 0.15, 0.25),
                "cpu_temp_c": (0.015, 0.02, 48),
                "cpu_load_pct": (0.04, 0.03, 45),
                "mem_used_pct": (0.02, 0.05, 45),
            }[k]
            for k in CHANNEL_KEYS
        ]
    )
    _MOVING = tuple(
        CH[k]
        for k in (
            "payload_kg",
            "speed_mps",
            "distance_km",
            "battery_sag_v",
            "battery_current_a",
            "motor_left_current_a",
            "motor_left_vib_mms",
            "motor_right_current_a",
            "motor_right_vib_mms",
            "caster_vib_mms",
            "caster_impact_g",
            "ctrl_faults_ph",
        )
    )
    _PERCENT = tuple(CH[k] for k in CHANNEL_KEYS if k.endswith("_pct") or k == "battery_soc")

    def _measure(self, clean: np.ndarray, in_service: np.ndarray) -> np.ndarray:
        noise, offset, typical = self._NOISE.T
        x = clean + typical * (noise * self.rng.normal(0, 1, clean.shape) + offset * self.offset)
        x[np.ix_(~in_service, self._MOVING)] = 0
        x = np.maximum(x, 0)
        x[:, self._PERCENT] = np.minimum(x[:, self._PERCENT], 100)
        return x

    def _break_sensors(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sensor faults, single lost readings and lost connections."""
        rng, cfg, n = self.rng, self.config, self.n
        start = (self.sensor < 0) & (rng.random(n) < cfg.sensor_fault_rate_per_h)
        k = start.sum()
        self.sensor[start] = rng.integers(0, N_CHANNELS, k)
        self.sensor_kind[start] = rng.integers(0, len(SENSOR_FAULTS), k)
        self.sensor_left[start] = rng.integers(12, 96, k)
        self.sensor_age[start] = 0
        broken = np.nonzero(self.sensor >= 0)[0]
        if len(broken):
            ch, kind = self.sensor[broken], self.sensor_kind[broken]
            true, age = x[broken, ch], self.sensor_age[broken]
            fresh = age == 0
            self.sensor_value[broken[fresh]] = true[fresh]
            typical = self._NOISE[ch, 2]
            drifted = true + 0.012 * typical * age
            spiked = np.where(rng.random(len(ch)) < 0.25, true + 25 * typical, true)
            held = self.sensor_value[broken]
            x[broken, ch] = np.choose(kind, [held, drifted, np.full(len(ch), np.nan), spiked])
            self.sensor_age[broken] += 1
        x[rng.random(x.shape) < cfg.missing_rate] = np.nan
        lost = (self.gap_left == 0) & (rng.random(n) < cfg.gap_rate_per_h)
        self.gap_left[lost] = rng.integers(2, 9, lost.sum())
        online = self.gap_left == 0
        x[~online] = np.nan
        return x, online
