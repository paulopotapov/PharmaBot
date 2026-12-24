"""When should each part be replaced?

Every candidate gets a cost per shift: the chance that it fails before that shift times what a
failure costs, plus the healthy life thrown away by going early. A mixed-integer program then
picks one shift per part so that the total is lowest and technicians, spare parts and the number
of robots on duty are respected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pharmabot_sim.spec import COMPONENTS
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.stats import norm

SHIFT_H = 8
MEAN_LIFE = {c.key: c.mean_life_h for c in COMPONENTS}
Z80 = 1.2816  # half width of an 80% interval in standard deviations


@dataclass
class Candidate:
    robot: str
    component: str
    rul_h: float
    low_h: float
    high_h: float


@dataclass
class Rules:
    technicians: int = 1  # parts that can be replaced per shift
    min_on_duty: int = 6
    robots: int = 8
    shifts: int = 42  # two weeks
    downtime_cost_h: float = 40.0
    planned_stop_h: float = 8.0
    failure_stop_h: float = 24.0
    part_cost: float = 300.0
    stock: dict[str, int] = field(default_factory=dict)
    lead_time_h: float = 120.0


@dataclass
class Visit:
    robot: str
    component: str
    shift: int | None  # None: does not fit, needs a decision
    failure_chance: float  # before the visit, or before the end of the plan without one


def failure_chance(c: Candidate, hours: np.ndarray) -> np.ndarray:
    """Normal distribution through the predicted life and its 80% interval."""
    spread = max((c.high_h - c.low_h) / (2 * Z80), 12.0)
    return norm.cdf((hours - c.rul_h) / spread)


def plan(candidates: list[Candidate], rules: Rules) -> list[Visit]:
    if not candidates:
        return []
    n, s = len(candidates), rules.shifts
    robots = sorted({c.robot for c in candidates})
    start = np.arange(s) * SHIFT_H
    end = float(s * SHIFT_H)
    failure = rules.failure_stop_h * rules.downtime_cost_h + rules.part_cost
    # variables: x[part, shift], then y[robot, shift] = robot is in the workshop
    nx, ny = n * s, len(robots) * s
    cost = np.zeros(nx + ny)
    for i, c in enumerate(candidates):
        wasted = rules.part_cost * np.maximum(c.rul_h - start, 0) / MEAN_LIFE[c.component]
        chance = failure_chance(c, start)
        # relative to never going, which costs the failure chance over the whole plan
        gain = (failure_chance(c, np.array([end]))[0] - chance) * failure
        cost[i * s : (i + 1) * s] = wasted - gain
    cost[nx:] = rules.planned_stop_h * rules.downtime_cost_h
    rows, cols, vals, low, high = [], [], [], [], []

    def constraint(entries: list[tuple[int, float]], lo: float, hi: float) -> None:
        for col, v in entries:
            rows.append(len(low))
            cols.append(col)
            vals.append(v)
        low.append(lo)
        high.append(hi)

    for i in range(n):
        constraint([(i * s + t, 1) for t in range(s)], 0, 1)
    for t in range(s):
        constraint([(i * s + t, 1) for i in range(n)], 0, rules.technicians)
        away = max(rules.robots - rules.min_on_duty, 0)
        constraint([(nx + r * s + t, 1) for r in range(len(robots))], 0, away)
        for r, robot in enumerate(robots):
            mine = [i for i, c in enumerate(candidates) if c.robot == robot]
            constraint([(i * s + t, 1) for i in mine] + [(nx + r * s + t, -len(mine))], -np.inf, 0)
    waiting = min(int(np.ceil(rules.lead_time_h / SHIFT_H)), s)
    for component in {c.component for c in candidates}:
        # until an order placed today arrives, only the store room counts
        need = [
            (i * s + t, 1)
            for i, c in enumerate(candidates)
            if c.component == component
            for t in range(waiting)
        ]
        constraint(need, 0, rules.stock.get(component, 0))
    matrix = coo_matrix((vals, (rows, cols)), shape=(len(low), nx + ny)).tocsr()
    result = milp(
        cost,
        constraints=LinearConstraint(matrix, low, high),
        integrality=np.ones(nx + ny),
        bounds=Bounds(0, 1),
        options={"time_limit": 5, "mip_rel_gap": 0.01},
    )
    chosen = np.zeros((n, s)) if result.x is None else result.x[:nx].reshape(n, s)
    visits = []
    for i, c in enumerate(candidates):
        shift = int(chosen[i].argmax()) if chosen[i].max() > 0.5 else None
        until = end if shift is None else start[shift]
        chance = float(failure_chance(c, np.array([until]))[0])
        visits.append(Visit(c.robot, c.component, shift, chance))
    return sorted(visits, key=lambda v: (v.shift is None, v.shift or 0, v.robot))
