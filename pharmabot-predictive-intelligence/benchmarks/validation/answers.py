"""What every candidate model answers on a fleet, in hours and probabilities.

hybrid, ensemble, gbm, gru, ...   the version 2 files, or the mean of several: "gru+gbm"
pair_varied, gru_varied, ...      the same models trained on varied robots
mixture_varied                    the file that mixes two of them with weights by component
gru_asym2, gbm_near6, ...         networks and trees trained with another loss (variants.py)
gbm_quantiles:0.4                 one quantile of a model that predicts several
survival:0.3                      a quantile of the predicted lifetime distribution
"""

from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import torch
from fleets import MEMBERS, Fleet, model_file
from pharmabot_ml import dataset as ds
from pharmabot_ml.models import GRUPrognosis, SurvivalPrognosis
from pharmabot_sim.spec import RUL_CAP_H
from variants import FOLDER, QUANTILES, TREES, QuantileGRU

AVERAGES = {
    "hybrid": MEMBERS,
    "ensemble": tuple(m for m in MEMBERS if m != "gbm"),
    "pair": ("gru", "gbm"),
}
AVERAGES |= {f"{k}_varied": tuple(f"{m}_varied" for m in v) for k, v in AVERAGES.items()}
MIXED = {"mixture_varied": AVERAGES["pair_varied"]}


@lru_cache(maxsize=4)
def network(name: str) -> torch.nn.Module:
    kind = {"gru_quantiles": QuantileGRU, "survival": SurvivalPrognosis}.get(name, GRUPrognosis)
    net = kind()
    net.load_state_dict(torch.load(FOLDER / f"{name}.pt", weights_only=True))
    return net.eval()


def network_outputs(name: str, f: Fleet) -> np.ndarray:
    """(window, component, output); the last output is the risk."""

    def compute(w: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            if name == "survival":
                scale, shape = network(name).parameters_of(torch.from_numpy(w))
                return torch.stack([scale, shape], -1).numpy()
            rul, logit = network(name)(torch.from_numpy(w))
            rul = rul if rul.ndim == 3 else rul.unsqueeze(-1)
            return torch.cat([rul, torch.sigmoid(logit).unsqueeze(-1)], -1).numpy()

    return f.keep(f"variant-{name}", compute)


def tree_outputs(name: str, f: Fleet) -> np.ndarray:
    """(window, component, output) in hours."""
    file = f.folder / f"variant-{name}.npy"
    if not file.exists():
        x = f.keep("summary", ds.summary)
        models = joblib.load(FOLDER / f"{name}.joblib").values()
        np.save(file, np.stack([np.stack([m.predict(x) for m in ms], 1) for ms in models], -1))
    return np.load(file)


def survival_quantile(f: Fleet, level: float) -> np.ndarray:
    log_scale, shape = np.moveaxis(network_outputs("survival", f).astype(np.float64), -1, 0)
    return RUL_CAP_H * np.exp(log_scale + np.log(-np.log(1 - level)) / shape)


def members_of(name: str) -> list[str]:
    return list(MIXED.get(name) or AVERAGES.get(name, name.split("+")))


def available(name: str) -> bool:
    """Has every member been trained?"""
    names = [n.partition(":")[0] for n in members_of(name)]
    trained = {p.stem for p in FOLDER.iterdir()}
    return all(n in trained or model_file(n).exists() for n in names)


def life(name: str, f: Fleet) -> np.ndarray:
    """Remaining life in hours, before any correction."""
    name = "+".join(AVERAGES.get(name, (name,)))
    if "+" in name:
        return np.mean([life(n, f) for n in name.split("+")], 0)
    base, _, level = name.partition(":")
    if base == "survival" and level:
        hours = survival_quantile(f, float(level))
    elif base in TREES:
        out = tree_outputs(base, f)
        hours = np.sort(out, -1)[..., QUANTILES.index(float(level))] if level else out[..., 0]
    elif (FOLDER / f"{base}.pt").exists() and base != "survival":
        out = network_outputs(base, f)[..., :-1] * RUL_CAP_H
        hours = out[..., QUANTILES.index(float(level))] if level else out[..., 0]
    else:
        hours = f.raw(base)[0] * RUL_CAP_H
    return np.clip(hours, 0, RUL_CAP_H).astype(np.float64)


def risk(name: str, f: Fleet) -> np.ndarray:
    """Chance to fail within seven days, before calibration. Variants of the boosting keep the
    version 2 risk, because only their remaining life was trained again."""
    names = AVERAGES.get(name, tuple(name.split("+")))
    out = []
    for n in names:
        base = n.partition(":")[0]
        if base in TREES:
            out.append(f.raw("gbm")[1])
        elif (FOLDER / f"{base}.pt").exists() and base != "survival":
            out.append(network_outputs(base, f)[..., -1])
        else:
            out.append(f.raw(base)[1])
    return np.mean(out, 0)


def spread(name: str, f: Fleet) -> np.ndarray:
    """Standard deviation between the members of a model, in hours."""
    return np.std([life(n, f) for n in members_of(name)], 0)
