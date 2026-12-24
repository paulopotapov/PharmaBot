"""How the shipped models behave outside the comfortable test set.

    python benchmarks/evaluate_models.py conditions      other fleets and an unseen fault
    python benchmarks/evaluate_models.py speed           latency, throughput, memory
    python benchmarks/evaluate_models.py explanations    are the explanations faithful?
    python benchmarks/evaluate_models.py policies        a simulated year under three policies
    python benchmarks/evaluate_models.py bundle          results -> artifacts/evaluation.json

Every robot here comes from a simulator seed that no training run uses.
"""

from __future__ import annotations

import json
import platform
import resource
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort
from pharmabot_api.explain import players, shapley
from pharmabot_api.maintenance import Rules
from pharmabot_features.outputs import interpret
from pharmabot_features.pipeline import WARMUP, Normaliser, clean
from pharmabot_ml import dataset as ds
from pharmabot_ml.train import score_anomaly_history, score_history
from pharmabot_sim.physics import MEAN_LIFE, FleetConfig, FleetSimulator
from pharmabot_sim.spec import (
    COMPONENT_KEYS,
    N_CHANNELS,
    N_COMPONENTS,
    RUL_CAP_H,
    WINDOW,
)

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "machine-learning/artifacts"
RESULTS = ROOT / "benchmarks/results"
REGISTRY = json.loads((ARTIFACTS / "registry.json").read_text())["models"]
KEEP = (
    "mae_h", "mae_last30d_h", "bias_last72h_h", "risk_pr_auc", "brier", "calibration_error",
    "interval_coverage", "interval_coverage_last30d", "alarms",
)  # fmt: skip


def session(name: str, threads: int = 0) -> ort.InferenceSession:
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    return ort.InferenceSession(ARTIFACTS / f"{name}.onnx", opt, providers=["CPUExecutionProvider"])


def champion(task: str) -> dict:
    return next(m for m in REGISTRY if m["task"] == task and m["stage"] == "champion")


def save(name: str, data: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps(data, indent=1)[:3000])


# --- other conditions -------------------------------------------------------------------------
def conditions() -> None:
    models = [m for m in REGISTRY if m["task"] == "prognosis" and m["stage"] != "baseline"]
    out: dict = {"prognosis": {}, "anomaly": {}}
    for key, (label, spec) in ds.SHIFTED.items():
        h = ds.simulate(spec)
        rows = {}
        for m in models:
            r = score_history((ARTIFACTS / m["file"]).read_bytes(), m["meta"], h)
            rows[m["name"]] = {k: r[k] for k in KEEP}
        out["prognosis"][key] = {"label": label, "models": rows}
        print(key, {k: round(v["mae_last30d_h"]) for k, v in rows.items()}, flush=True)
    a = champion("anomaly")
    for key, config in {
        "known_faults": FleetConfig(fault_rate_per_h=1 / 300),
        "with_unseen_fault": FleetConfig(fault_rate_per_h=1 / 300, held_out_faults=True),
    }.items():
        h = ds.simulate(replace(ds.BASE, name=key, seed=560, config=config))
        out["anomaly"][key] = score_anomaly_history(
            (ARTIFACTS / a["file"]).read_bytes(), a["meta"], h
        )
    save("conditions", out)


# --- cost of serving --------------------------------------------------------------------------
def one_speed(name: str, features: int) -> dict:
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    s = session(name, threads=1)
    rng = np.random.default_rng(0)
    one = rng.normal(size=(1, WINDOW, features)).astype(np.float32)
    many = rng.normal(size=(256, WINDOW, features)).astype(np.float32)
    s.run(None, {"window": many})
    single = []
    for _ in range(200):
        t = time.perf_counter()
        s.run(None, {"window": one})
        single.append(time.perf_counter() - t)
    t = time.perf_counter()
    for _ in range(10):
        s.run(None, {"window": many})
    batch = (time.perf_counter() - t) / 10
    return {
        "latency_ms_p50": 1000 * float(np.median(single)),
        "latency_ms_p95": 1000 * float(np.quantile(single, 0.95)),
        "windows_per_second": 256 / batch,
        "memory_mb": (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024,
        "file_mb": (ARTIFACTS / f"{name}.onnx").stat().st_size / 1e6,
    }


def speed() -> None:
    """Each model in a fresh process, one thread, so that memory is not shared."""
    out = {}
    for m in REGISTRY:
        if m["stage"] == "baseline":
            continue
        line = subprocess.run(  # noqa: S603
            [sys.executable, __file__, "speed-of", m["name"], m["task"]],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        out[m["name"]] = json.loads(line)
    save("speed", {"cpu": platform.processor() or platform.machine(), "threads": 1, "models": out})


# --- explanations -----------------------------------------------------------------------------
def worn_windows(meta: dict, per_component: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows whose part `c` fails within two weeks, and that c."""
    h = ds.simulate(replace(ds.BASE, name="explanations", seed=561))
    x = Normaliser.from_json(meta["normaliser"]).features(ds.cleaned(h), h.age_h)
    split = ds.windows(h, np.arange(len(x)), 24)
    y = ds.labels(h, split)
    rng = np.random.default_rng(0)
    pick = []
    for c in range(N_COMPONENTS):
        near = np.nonzero(y.known[:, c] & (y.rul_h[:, c] < 336))[0]
        pick += [(k, c) for k in rng.permutation(near)[:per_component]]
    k, c = np.array(pick).T
    return ds.gather(x, ds.Split(split.robot[k], split.hour[k])), c


def explanations() -> None:
    import torch
    from pharmabot_ml.models import PROGNOSIS_MODELS
    from scipy.stats import spearmanr

    best = champion("prognosis")
    healthy = np.array(best["meta"]["reference"]["healthy"], np.float32)
    x, comp = worn_windows(best["meta"], 25)
    served = session(best["name"])

    def life(batch: np.ndarray, c: int) -> np.ndarray:
        share = served.run(None, {"window": batch.astype(np.float32)})[0][:, c]
        return np.clip(share, 0, 1) * RUL_CAP_H

    rng = np.random.default_rng(1)
    share: dict[str, dict[str, list]] = {c: {} for c in COMPONENT_KEYS}
    top_effect, other_effect, additive, seconds = [], [], [], []
    for window, c in zip(x, comp, strict=True):
        name = COMPONENT_KEYS[c]
        t = time.perf_counter()
        e = shapley(lambda b: served.run(None, {"window": b})[0], window, healthy, name)
        seconds.append(time.perf_counter() - t)
        additive.append(abs(sum(e.hours.values()) - (e.rul_h - e.healthy_h)))
        taken = {k: max(-v, 0) for k, v in e.hours.items()}
        for k, v in taken.items():
            share[name].setdefault(k, []).append(v / max(sum(taken.values()), 1e-9))
        # deletion test: give one input back its healthy value and see how much life returns
        columns = players(name)
        top = max(taken, key=taken.get)
        rest = [k for k in columns if k != top]
        batch = np.stack([window, window, window])
        batch[1][:, columns[top]] = healthy[columns[top]]
        chosen = rng.choice(rest)
        batch[2][:, columns[chosen]] = healthy[columns[chosen]]
        r = life(batch, c)
        top_effect.append(r[1] - r[0])
        other_effect.append(r[2] - r[0])

    # permutation importance on the same model: error added by shuffling one input
    importance: dict[str, dict[str, float]] = {}
    h = ds.simulate(replace(ds.BASE, name="importance", seed=562))
    norm = Normaliser.from_json(best["meta"]["normaliser"])
    f = norm.features(ds.cleaned(h), h.age_h)
    split = ds.windows(h, np.arange(len(f)), 72)
    y, w = ds.labels(h, split), ds.gather(f, split)
    for c, name in enumerate(COMPONENT_KEYS):
        near = y.known[:, c] & (y.rul_h[:, c] < RUL_CAP_H)
        wc, true = w[near], y.rul_h[near, c]
        base = np.abs(life(wc, c) - true).mean()
        importance[name] = {}
        for k, columns in players(name).items():
            mixed = wc.copy()
            mixed[:, :, columns] = wc[rng.permutation(len(wc))][:, :, columns]
            importance[name][k] = float(np.abs(life(mixed, c) - true).mean() - base)

    # integrated gradients need gradients, so both methods are compared on the LSTM member
    weights = ROOT / "machine-learning/build/lstm.pt"
    agreement = None
    if weights.exists():
        net = PROGNOSIS_MODELS["lstm"]()
        net.load_state_dict(torch.load(weights, weights_only=True))
        net.eval()
        lstm = session("lstm")
        rank = []
        for window, c in zip(x[::4], comp[::4], strict=True):
            name = COMPONENT_KEYS[c]
            e = shapley(lambda b: lstm.run(None, {"window": b})[0], window, healthy, name)
            steps = torch.linspace(0.5 / 64, 1 - 0.5 / 64, 64)[:, None, None]
            base = torch.from_numpy(np.broadcast_to(healthy, window.shape).copy())
            path = (base + steps * (torch.from_numpy(window) - base)).requires_grad_()
            net(path)[0][:, c].sum().backward()
            ig = (path.grad.mean(0) * (torch.from_numpy(window) - base)).sum(0).numpy()
            pairs = [(e.hours[k], ig[cols].sum()) for k, cols in players(name).items()]
            rank.append(spearmanr(*np.array(pairs).T).statistic)
        agreement = float(np.nanmean(rank))
    save(
        "explanations",
        {
            "model": best["name"],
            "windows": len(x),
            "largest_additivity_error_h": max(additive),
            "seconds_per_explanation": float(np.median(seconds)),
            "life_returned_by_top_input_h": float(np.mean(top_effect)),
            "life_returned_by_another_input_h": float(np.mean(other_effect)),
            "rank_agreement_with_integrated_gradients": agreement,
            "mean_share": {
                c: {k: float(np.mean(v)) for k, v in d.items()} for c, d in share.items()
            },
            "permutation_importance_h": importance,
        },
    )


# --- maintenance policies ---------------------------------------------------------------------
YEAR = 8760
EVERY = 6  # hours between two decisions
COST = Rules()


def run_policy(groups: list[dict], robots: int, seed: int) -> list[dict]:
    """One simulated year. Every group of `robots` follows its own rule in the same simulation."""
    n = robots * len(groups)
    sim = FleetSimulator(n, seed, FleetConfig(random_start=True))
    group = np.repeat(np.arange(len(groups)), robots)
    age_limit = np.array([g.get("age_share", np.inf) for g in groups])[group]
    life_limit = np.array([g.get("life_h", -1.0) for g in groups])[group]
    risk_limit = np.array([g.get("risk", np.inf) for g in groups])[group]
    watched = np.nonzero(life_limit >= 0)[0]
    best = champion("prognosis")
    model = session(best["name"])
    norm = Normaliser.from_json(best["meta"]["normaliser"])
    keep = WINDOW + WARMUP
    ch = np.full((n, keep, N_CHANNELS), np.nan, np.float32)
    age = np.zeros((n, keep, N_COMPONENTS), np.float32)
    failures, parts, visits = np.zeros(n), np.zeros(n), np.zeros(n)
    for hour in range(keep + YEAR):
        s = sim.step()
        ch, age = np.roll(ch, -1, 1), np.roll(age, -1, 1)
        ch[:, -1], age[:, -1] = s.channels, s.age_h
        if hour < keep:
            continue
        failures += s.failed.sum(1)
        if hour % EVERY:
            continue
        go = s.age_h >= age_limit[:, None] * MEAN_LIFE
        if len(watched):
            x = norm.features(clean(ch[watched], axis=1), age[watched])[:, -WINDOW:]
            p = interpret(*model.run(None, {"window": x}), best["meta"])
            hit = (p.rul < life_limit[watched, None]) | (p.risk >= risk_limit[watched, None])
            go[watched] |= hit
        go &= (s.in_service & s.online)[:, None]
        for robot in np.nonzero(go.any(1))[0]:
            visits[robot] += 1
            for c in np.nonzero(go[robot])[0]:
                parts[robot] += 1
                sim.replace(robot, COMPONENT_KEYS[c])
    out = []
    for i, g in enumerate(groups):
        m = group == i
        f, p, v = (float(a[m].mean()) for a in (failures, parts, visits))
        stopped = f * COST.failure_stop_h + v * COST.planned_stop_h
        out.append(
            g
            | {
                "failures": f,
                "parts": f + p,
                "planned_visits": v,
                "hours_stopped": stopped,
                "availability": 1 - stopped / YEAR,
                "cost": stopped * COST.downtime_cost_h + (f + p) * COST.part_cost,
            }
        )
    return out


def policies() -> None:
    """Each policy is tuned on one set of robots and judged on another."""
    tune = [{"policy": "corrective"}]
    tune += [{"policy": "preventive", "age_share": a} for a in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0)]
    tune += [
        {"policy": "predictive", "life_h": life, "risk": risk}
        for life in (0, 48, 96, 168)
        for risk in (0.3, 0.6, 0.9)
    ]
    tuned = run_policy(tune, 20, 900)
    best = [
        min((r for r in tuned if r["policy"] == name), key=lambda r: r["cost"])
        for name in ("corrective", "preventive", "predictive")
    ]
    rules = [{k: r[k] for k in ("policy", "age_share", "life_h", "risk") if k in r} for r in best]
    runs = [run_policy(rules, 40, seed) for seed in (901, 902, 903)]
    numbers = [
        k for k in runs[0][0] if k not in rules[0] and k not in ("age_share", "life_h", "risk")
    ]
    final = [
        rule
        | {k: float(np.mean([r[i][k] for r in runs])) for k in numbers}
        | {"cost_spread": float(np.std([r[i]["cost"] for r in runs], ddof=1))}
        for i, rule in enumerate(rules)
    ]
    save(
        "policies",
        {
            "robots": 120,
            "hours": YEAR,
            "per": "robot and year",
            "assumptions": {
                "downtime_cost_h": COST.downtime_cost_h,
                "planned_stop_h": COST.planned_stop_h,
                "failure_stop_h": COST.failure_stop_h,
                "part_cost": COST.part_cost,
            },
            "policies": final,
            "tuning": tuned,
        },
    )


def bundle() -> None:
    parts = ("conditions", "speed", "explanations", "policies")
    data = {k: json.loads((RESULTS / f"{k}.json").read_text()) for k in parts}
    del data["policies"]["tuning"]
    data["dataset"] = json.loads((ARTIFACTS / "dataset.json").read_text())
    (ARTIFACTS / "evaluation.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    ort.disable_telemetry_events()
    command = sys.argv[1]
    if command == "speed-of":
        width = N_CHANNELS if sys.argv[3] == "anomaly" else ds.N_FEATURES
        print(json.dumps(one_speed(sys.argv[2], width)))
    else:
        {
            "conditions": conditions,
            "speed": speed,
            "explanations": explanations,
            "policies": policies,
            "bundle": bundle,
        }[command]()
