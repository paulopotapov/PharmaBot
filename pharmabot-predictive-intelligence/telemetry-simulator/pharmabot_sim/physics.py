"""Vectorised degradation and sensor model.

Each robot has six wearing components with a hidden damage state in [0, 1]; a component
fails at 1. Damage grows as a gamma process whose rate follows textbook stress laws:

* battery         Arrhenius temperature factor times throughput
* motor bearings  Lundberg-Palmgren load-life law (load cubed) times Arrhenius
* casters         Archard wear (load times sliding distance)
* LiDAR and fan   running hours times Arrhenius

Sensors never expose damage directly. They mix it with load, ambient temperature, a
unit-specific offset and noise, which is what the models have to see through.
The constants are plausible, not measured on a real robot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spec import (
    CHANNEL_KEYS,
    COMPONENT_KEYS,
    COMPONENTS,
    FAULT_KEYS,
    FAULTS,
    N_COMPONENTS,
)

C = {k: i for i, k in enumerate(COMPONENT_KEYS)}
MEAN_LIFE = np.array([c.mean_life_h for c in COMPONENTS])
FAULT_COMPONENT = np.array([C[FAULTS[k]["component"]] for k in FAULT_KEYS])
# Scales the stress laws so that the average simulated life matches `mean_life_h`.
RATE_SCALE = np.array([0.495, 0.452, 0.452, 0.446, 0.729, 0.459])
KELVIN = 273.15


def arrhenius(temp_c: np.ndarray, ref_c: float, ea_over_k: float = 4500.0) -> np.ndarray:
    """Rate multiplier relative to `ref_c`; about 1.6x per +10 degrees near room temperature."""
    return np.exp(ea_over_k * (1 / (ref_c + KELVIN) - 1 / (np.asarray(temp_c) + KELVIN)))


@dataclass
class Sample:
    """One operating hour for the whole fleet. Arrays are indexed by robot first."""

    hour: int
    channels: np.ndarray  # (n, channels)
    age_h: np.ndarray  # (n, components) hours since each component was installed
    damage: np.ndarray  # (n, components) hidden ground truth
    failed: np.ndarray  # (n, components) bool, component failed during this hour
    fault: np.ndarray  # (n,) active fault index or -1
    in_service: np.ndarray  # (n,) False while the robot is stopped for repair


class FleetSimulator:
    REPAIR_HOURS = 8

    def __init__(
        self, n: int, seed: int = 0, fault_rate_per_h: float = 1 / 900, random_start: bool = False
    ):
        self.n = n
        self.rng = rng = np.random.default_rng(seed)
        self.fault_rate = fault_rate_per_h
        self.hour = 0
        self.workload = rng.uniform(0.6, 1.35, n)
        self._workload_mean = self.workload.copy()
        self.site_temp = rng.normal(22, 2.0, n)
        self.ambient_ar = np.zeros(n)
        self.unit_rate = rng.lognormal(0, 0.28, (n, N_COMPONENTS))
        self.offset = rng.normal(0, 1, (n, len(CHANNEL_KEYS)))
        self.damage = np.zeros((n, N_COMPONENTS))
        self.age_h = np.zeros((n, N_COMPONENTS))
        if random_start:
            self.damage = rng.uniform(0, 0.8, (n, N_COMPONENTS))
            self.age_h = self.damage * MEAN_LIFE / self.unit_rate
        self.soc = rng.uniform(50, 100, n)
        self.temp_motor = np.full((n, 2), 30.0)
        self.temp_batt = np.full(n, 26.0)
        self.temp_cpu = np.full(n, 45.0)
        self.repair_left = np.zeros(n, int)
        self.fault = np.full(n, -1)
        self.fault_left = np.zeros(n, int)
        self.severity = np.zeros(n)

    # --- operator actions -------------------------------------------------------------
    def replace(self, robot: int, component: str) -> None:
        self._install(np.array([robot]), np.array([C[component]]))
        self.repair_left[robot] = self.REPAIR_HOURS

    def inject_fault(self, robot: int, fault: str, hours: int = 24, severity: float = 1.0) -> None:
        self.fault[robot] = FAULT_KEYS.index(fault)
        self.fault_left[robot] = hours
        self.severity[robot] = severity

    def set_workload(self, robot: int, workload: float) -> None:
        self.workload[robot] = self._workload_mean[robot] = float(np.clip(workload, 0.3, 2.0))

    def _install(self, robots: np.ndarray, comps: np.ndarray) -> None:
        self.damage[robots, comps] = 0
        self.age_h[robots, comps] = 0
        self.unit_rate[robots, comps] = self.rng.lognormal(0, 0.28, len(robots))

    # --- one hour ---------------------------------------------------------------------
    def step(self) -> Sample:
        rng, n, d = self.rng, self.n, self.damage
        self.hour += 1
        tod = self.hour % 24

        # operating conditions
        pull = 0.01 * (self._workload_mean - self.workload)
        self.workload = np.clip(self.workload + pull + rng.normal(0, 0.012, n), 0.3, 2.0)
        in_service = self.repair_left == 0
        day = 0.25 + 0.95 * np.exp(-(((tod - 14) / 5.5) ** 2))
        activity = self.workload * day * rng.lognormal(0, 0.12, n) * in_service
        self.ambient_ar = 0.95 * self.ambient_ar + rng.normal(0, 0.25, n)
        season = 3 * np.sin(2 * np.pi * self.hour / 8760)
        ambient = (
            self.site_temp + season + 1.8 * np.sin(2 * np.pi * (tod - 9) / 24) + self.ambient_ar
        )
        payload = np.clip(rng.normal(13, 3.5, n) * (0.5 + 0.5 * self.workload), 0, 40) * in_service
        speed = np.clip(0.85 + rng.normal(0, 0.05, n) - 0.006 * payload, 0.3, 1.2) * in_service
        distance = activity * 1.25

        # transient faults
        start = (self.fault < 0) & in_service & (rng.random(n) < self.fault_rate)
        self.fault[start] = rng.integers(0, len(FAULT_KEYS), start.sum())
        self.fault_left[start] = rng.integers(8, 36, start.sum())
        self.severity[start] = rng.uniform(0.1, 1.0, start.sum())
        f = {k: self.severity * ((self.fault == i) & in_service) for i, k in enumerate(FAULT_KEYS)}

        # drive motors: friction grows with bearing damage
        md = d[:, [C["motor_left"], C["motor_right"]]]
        torque = (0.45 + 0.022 * payload[:, None]) * (0.35 + 0.65 * activity[:, None])
        over = np.stack([f["motor_overload"], np.zeros(n)], 1)
        m_current = 0.5 * in_service[:, None] + 3.0 * torque * (1 + 0.7 * md**1.5) * (
            1 + 0.55 * over
        )
        target = ambient[:, None] + 4 + 1.15 * m_current**1.5 + 9 * md**2 + 12 * over
        self.temp_motor += 0.6 * (target - self.temp_motor)

        # battery: resistance rises and capacity falls with damage
        bd = d[:, C["battery"]]
        current = 2.2 * in_service + m_current.sum(1) * 1.1 + 0.4 * activity
        resistance = 0.045 * (1 + 1.3 * bd) * (1 + 0.45 * f["battery_cell"])
        sag = current * resistance
        self.temp_batt += 0.5 * (
            ambient + 3 + 9 * current**2 * resistance / 5 + 7 * f["battery_cell"] - self.temp_batt
        )
        capacity = 1 - 0.3 * bd
        charging = (self.soc < 28) | ((tod < 6) & (self.soc < 96)) | ~in_service
        self.soc = np.clip(
            np.where(charging, self.soc + 38, self.soc - 1.35 * current / capacity), 5, 100
        )

        # casters, LiDAR, computer cooling
        cd, ld, fd = d[:, C["casters"]], d[:, C["lidar"]], d[:, C["fan"]]
        caster_vib = (
            0.7 + 0.9 * speed + 0.015 * payload + 3.4 * cd**1.6 + 4.2 * f["wheel_impact"]
        ) * in_service
        m_vib = (
            0.6
            + 0.7 * speed[:, None]
            + 0.25 * torque
            + 5.2 * md**2.1
            + 0.12 * caster_vib[:, None]
            + 1.6 * over
        ) * in_service[:, None]
        lidar_temp = ambient + 9 + 6 * ld**1.5 + 13 * f["lidar_heating"]
        jitter = 0.25 + 2.6 * ld**1.9 + 0.5 * f["lidar_heating"]
        cooling = (1 - 0.45 * fd**1.5) * (1 - 0.35 * f["fan_obstruction"])
        fan_rpm = (3000 + 900 * np.clip(activity, 0, 1.5)) * cooling
        self.temp_cpu += 0.7 * (ambient + 14 + 9 * activity + 12 / cooling - self.temp_cpu)

        clean = np.column_stack(
            [
                payload,
                speed,
                distance,
                ambient,
                self.soc,
                sag,
                current,
                self.temp_batt,
                m_current[:, 0],
                self.temp_motor[:, 0],
                m_vib[:, 0],
                m_current[:, 1],
                self.temp_motor[:, 1],
                m_vib[:, 1],
                caster_vib,
                jitter,
                lidar_temp,
                fan_rpm,
                self.temp_cpu,
            ]
        )
        channels = self._measure(clean, in_service)

        # damage increments
        rate = np.column_stack(
            [
                arrhenius(self.temp_batt, 30) * (0.5 + 0.9 * activity),
                *[
                    arrhenius(self.temp_motor[:, i], 36) * (0.35 + 2.2 * torque[:, 0] ** 3 * 2)
                    for i in range(2)
                ],
                1.9 * distance * (0.5 + payload / 26) + 0.05,
                arrhenius(lidar_temp, 34),
                arrhenius(self.temp_cpu, 47),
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
            self.fault.copy(),
            in_service,
        )

        self.repair_left = np.maximum(self.repair_left - 1, 0)
        robots, comps = np.nonzero(failed)
        if len(robots):
            self._install(robots, comps)
            self.repair_left[robots] = self.REPAIR_HOURS
            self.fault[robots] = -1
        self.fault_left = np.maximum(self.fault_left - 1, 0)
        self.fault[self.fault_left == 0] = -1
        return sample

    # relative noise, unit offset (both as a fraction of a typical value) and typical value
    _NOISE = np.array(
        [
            [0.03, 0.01, 13],
            [0.03, 0.01, 0.8],
            [0.03, 0.01, 1],
            [0.01, 0.01, 22],
            [0.01, 0, 60],
            [0.05, 0.05, 0.4],
            [0.04, 0.03, 9],
            [0.015, 0.02, 30],
            [0.05, 0.05, 3],
            [0.02, 0.02, 36],
            [0.10, 0.12, 1.6],
            [0.05, 0.05, 3],
            [0.02, 0.02, 36],
            [0.10, 0.12, 1.6],
            [0.10, 0.12, 1.8],
            [0.12, 0.15, 0.5],
            [0.015, 0.02, 33],
            [0.015, 0.02, 3500],
            [0.015, 0.02, 48],
        ]
    )

    def _measure(self, clean: np.ndarray, in_service: np.ndarray) -> np.ndarray:
        noise, offset, typical = self._NOISE.T
        x = clean + typical * (noise * self.rng.normal(0, 1, clean.shape) + offset * self.offset)
        moving = [0, 1, 2, 5, 6, 8, 10, 11, 13, 14]
        x[np.ix_(~in_service, moving)] = 0
        x = np.maximum(x, 0)
        x[:, 4] = np.minimum(x[:, 4], 100)
        return x
