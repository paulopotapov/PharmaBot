"""Why does a part have this estimate?

Exact Shapley values on the deployed model. The players are the part's own readings, its age,
how the robot is used and everything else. A player that is "absent" takes the values of the
average robot with nearly new parts, so the contributions add up exactly to the hours between
that robot's estimate and this one.

They describe the model, not the physics: a reading can matter because it goes along with wear,
without causing it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import factorial

import numpy as np
from pharmabot_sim.spec import (
    CHANNELS,
    COMPONENT_KEYS,
    COMPONENTS,
    N_CHANNELS,
    N_COMPONENTS,
    RUL_CAP_H,
)

Predict = Callable[[np.ndarray], np.ndarray]  # windows -> remaining life as a share of the cap
INDEX = {c.key: i for i, c in enumerate(CHANNELS)}
OPERATION = tuple(i for i, c in enumerate(CHANNELS) if c.group == "operation")


@dataclass
class Explanation:
    healthy_h: float
    rul_h: float
    hours: dict[str, float]  # player -> hours added (negative: life taken away)


def players(component: str) -> dict[str, list[int]]:
    """Feature columns of every player. Together they cover the whole input once."""
    k = COMPONENT_KEYS.index(component)
    own = COMPONENTS[k].channels
    out = {ch: [INDEX[ch]] for ch in own}
    out["age"] = [N_CHANNELS + k]
    out["operation"] = list(OPERATION)
    used = {i for cols in out.values() for i in cols}
    out["other"] = [i for i in range(N_CHANNELS + N_COMPONENTS + 1) if i not in used]
    return out


def shapley(predict: Predict, window: np.ndarray, healthy: np.ndarray, component: str):
    """`window` is (WINDOW, features) and `healthy` one row of features."""
    groups = players(component)
    n = len(groups)
    present = (np.arange(2**n)[:, None] >> np.arange(n)) & 1 == 1  # (coalition, player)
    use = np.zeros((2**n, window.shape[1]), bool)
    for p, columns in enumerate(groups.values()):
        use[:, columns] = present[:, [p]]
    batch = np.where(use[:, None], window, healthy).astype(np.float32)
    k = COMPONENT_KEYS.index(component)
    value = np.clip(predict(batch)[:, k], 0, 1) * RUL_CAP_H
    size = present.sum(1)
    weight = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    hours = {}
    for p, name in enumerate(groups):
        without = np.nonzero(~present[:, p])[0]
        gain = value[without | (1 << p)] - value[without]
        hours[name] = float((weight[size[without]] * gain).sum())
    return Explanation(float(value[0]), float(value[-1]), hours)
