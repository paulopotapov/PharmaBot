"""Models trained only for the validation study (PPI-1100, tasks B and D).

    python benchmarks/validation/variants.py gru_asym2   one variant -> build/validation/variants
    python benchmarks/validation/variants.py list        their names

Those with another loss see the same robots, windows and epochs as the version 2 models, so a
difference comes from the loss and not from the data. The others have the usual loss and other
robots: `gbm_more` saw 480 usual ones, which tells whether more robots or their varied work make
the difference. `gbm_new_parts` and `gru_new_parts` saw varied work, but every robot started with
new parts.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from fleets import CACHE
from pharmabot_ml import dataset as ds
from pharmabot_ml.models import GRUPrognosis, SurvivalPrognosis, survival_loss, window_summary
from pharmabot_ml.registry import graph_record, prognosis_record
from pharmabot_ml.train import (
    Data,
    TrainConfig,
    jitter,
    summaries,
    train_gbm,
    train_prognosis,
)
from pharmabot_sim.spec import N_COMPONENTS, RUL_CAP_H
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import Tensor, nn

FOLDER = CACHE / "variants"
QUANTILES = (0.1, 0.25, 0.4, 0.5, 0.9)


# --- networks ---------------------------------------------------------------------------------
class QuantileGRU(GRUPrognosis):
    """The version 2 GRU with one output per quantile. Sorted, so quantiles never cross."""

    def __init__(self, hidden: int = 64):
        super().__init__(hidden)
        self.head.rul = nn.Linear(96, N_COMPONENTS * len(QUANTILES))

    def quantiles(self, x: Tensor) -> tuple[Tensor, Tensor]:
        out, _ = self.gru(x)
        z = self.head.body(torch.cat([out[:, -1], window_summary(x)], -1))
        q = self.head.rul(z).reshape(-1, N_COMPONENTS, len(QUANTILES))
        return q, self.head.risk(z)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        q, risk = self.quantiles(x)
        return q.sort(-1).values, risk


def pinball(q: Tensor, y: Tensor) -> Tensor:
    level = torch.tensor(QUANTILES)
    gap = y.unsqueeze(-1) - q
    return torch.maximum(level * gap, (level - 1) * gap).mean(-1)


def network_loss(kind: str, model: nn.Module, x: Tensor, lab: ds.Labels) -> Tensor:
    y = torch.from_numpy(lab.rul_h / RUL_CAP_H)
    known, known_risk = torch.from_numpy(lab.known), torch.from_numpy(lab.known_risk)
    if kind == "survival":
        failed = (known & (y < 1)).float()
        return survival_loss(*model.parameters_of(x), y, failed).mean()
    near = {"gru_near6": 6.0}.get(kind, 1.5)
    weight = 1 + near * torch.exp(-y * RUL_CAP_H / 120)
    if kind == "gru_quantiles":
        q, logit = model.quantiles(x)
        loss = weight * pinball(q, y) * known
    else:
        rul, logit = model(x)
        # a part replaced early lived at least y: only a shorter estimate is an error
        target = torch.where(known, y, torch.maximum(y, rul.detach()))
        over = {"gru_asym2": 2.0, "gru_asym4": 4.0}.get(kind, 1.0)
        huber = nn.functional.smooth_l1_loss(rul, target, beta=0.1, reduction="none")
        # a promise of life that is not there costs `over` times a warning that came too early
        loss = weight * huber * torch.where(rul > target, over, 1.0)
    risk = nn.functional.binary_cross_entropy_with_logits(
        logit, torch.from_numpy(lab.fails), reduction="none"
    )
    return loss.mean() + 0.2 * (risk * known_risk).mean()


def train_network(kind: str, data: Data) -> nn.Module:
    """The version 2 schedule. Training stops early on its own loss, not on the mean error, because
    a model that is pessimistic on purpose must not be selected for being accurate on average."""
    cfg = TrainConfig()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = {"gru_quantiles": QuantileGRU, "survival": SurvivalPrognosis}.get(kind, GRUPrognosis)()
    opt = torch.optim.AdamW(model.parameters(), cfg.learning_rate, weight_decay=1e-3)
    steps = cfg.epochs * -(-len(data.train.hour) // cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.learning_rate, total_steps=steps)

    def loss_on(s: ds.Split) -> Tensor:
        x = torch.from_numpy(ds.gather(data.x, s))
        return network_loss(kind, model, x, ds.labels(data.h, s))

    best, best_state = np.inf, None
    for epoch in range(cfg.epochs):
        model.train()
        train = jitter(data, cfg.stride, rng)
        order = rng.permutation(len(train.hour))
        for i in range(0, len(order), cfg.batch_size):
            idx = np.sort(order[i : i + cfg.batch_size])
            loss = loss_on(ds.Split(train.robot[idx], train.hour[idx]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            parts = [ds.Split(data.val.robot[i : i + 4096], data.val.hour[i : i + 4096])
                     for i in range(0, len(data.val.hour), 4096)]  # fmt: skip
            val = float(np.average([loss_on(p).item() for p in parts],
                                   weights=[len(p.hour) for p in parts]))  # fmt: skip
        print(kind, json.dumps({"epoch": epoch + 1, "val_loss": val}), flush=True)
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval()


# --- gradient boosting ------------------------------------------------------------------------
def train_trees(kind: str, data: Data) -> dict[str, list]:
    """Remaining life only; the risk models of version 2 are kept."""
    x, y = summaries(data, data.train), ds.labels(data.h, data.train)
    near = {"gbm_near6": 6.0, "gbm_near20": 20.0}.get(kind, 1.5)
    weight = 1 + near * np.exp(-y.rul_h / 120)
    kw = {"max_iter": 200, "learning_rate": 0.08, "random_state": 0}
    jobs = {"mean": {}}
    if kind == "gbm_quantiles":
        jobs = {f"q{q:g}": {"loss": "quantile", "quantile": q} for q in QUANTILES}
    out = {}
    for name, more in jobs.items():
        out[name] = []
        for c in range(N_COMPONENTS):
            k = y.known[:, c]
            m = HistGradientBoostingRegressor(**kw, **more).fit(x[k], y.rul_h[k, c], weight[k, c])
            out[name].append(m)
        print(kind, name, flush=True)
    return out


NETWORKS = ("gru_asym2", "gru_asym4", "gru_near6", "gru_quantiles", "survival")
TREES = ("gbm_near6", "gbm_near20", "gbm_quantiles", "gbm_more")
NEW_PARTS = ("gbm_new_parts", "gru_new_parts")  # called gbm_new_parts_varied in the study


def train_on_new_parts(kind: str, cfg: TrainConfig) -> None:
    ds.OPERATION = tuple((work, temperature, 0) for work, temperature, _ in ds.OPERATION)
    data = Data(cfg.robots, cfg.hours, cfg.stride)
    if kind.startswith("gbm"):
        record = graph_record("gbm", train_gbm(data), data)
    else:
        cfg.model = "gru"
        record = prognosis_record(train_prognosis(cfg, data), data)
    (CACHE.parent / f"prognosis-{kind}.onnx").write_bytes(record["onnx"])


def main() -> None:
    import joblib

    kind = sys.argv[1]
    if kind == "list":
        print(*NETWORKS, *TREES, *NEW_PARTS)
        return
    torch.set_num_threads(1)
    FOLDER.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = TrainConfig()
    if kind in NEW_PARTS:
        train_on_new_parts(kind, cfg)
        return
    if kind == "gbm_more":
        ds.OPERATION = ((1.0, 22, 0),) * len(ds.OPERATION)
        data = Data(cfg.robots, cfg.hours, cfg.stride)
    else:
        data = Data(ds.TRAINING.robots, cfg.hours, cfg.stride, varied=False)
    if kind in TREES:
        joblib.dump(train_trees(kind, data), FOLDER / f"{kind}.joblib")
    else:
        torch.save(train_network(kind, data).state_dict(), FOLDER / f"{kind}.pt")
    print(f"{kind} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
