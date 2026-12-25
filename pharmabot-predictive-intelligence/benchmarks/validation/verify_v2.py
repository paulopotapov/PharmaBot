"""Independent verification of the version 2 results (PPI-1100, task A).

    python benchmarks/validation/verify_v2.py dataset       regenerate the data, compare SHA-256
    python benchmarks/validation/verify_v2.py rescore       score the shipped files again
    python benchmarks/validation/verify_v2.py conditions    the five shifted fleets again
    python benchmarks/validation/verify_v2.py policies      the simulated year again
    python benchmarks/validation/verify_v2.py retrain [NAMES]  train the twelve models again, seed 0
    python benchmarks/validation/verify_v2.py retrained     compare them with the published numbers
    python benchmarks/validation/verify_v2.py native        ONNX against scikit-learn and PyTorch
    python benchmarks/validation/verify_v2.py hashes        SHA-256 of every version 2 artifact
    python benchmarks/validation/verify_v2.py leakage       splits, normalisation, causality, twins
    python benchmarks/validation/verify_v2.py builds HTML ZIP   build the demo page and the Mac
                                                            app again, compare with these files

Every step runs the code and the files of the baseline commit, from a separate checkout in
machine-learning/build/baseline, so nothing changed on this branch can influence it. `native`
needs `retrain` first.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from common import BASELINE, ROOT, compare, environment, git, save, sha256

if "PHARMABOT_BASELINE" not in os.environ:
    checkout = ROOT / "machine-learning/build/baseline"
    if not checkout.exists():
        git("worktree", "add", "--detach", str(checkout), BASELINE)
    tree = checkout / ROOT.name
    folders = ("telemetry-simulator", "data-pipeline", "backend", "machine-learning", "benchmarks")
    env = {"PYTHONPATH": os.pathsep.join(str(tree / f) for f in folders),
           "PHARMABOT_BASELINE": str(tree)}  # fmt: skip
    again = [sys.executable, __file__, *sys.argv[1:]]
    raise SystemExit(subprocess.run(again, env=os.environ | env).returncode)  # noqa: S603

import evaluate_models as v2
import onnxruntime as ort
import pharmabot_ml
from pharmabot_features.outputs import relative_residual
from pharmabot_ml import dataset as ds
from pharmabot_ml.evaluate import anomaly_metrics
from pharmabot_ml.train import BASELINES, Data, anomaly_windows, score_graph, score_history
from pharmabot_sim.spec import FAULT_KEYS

ort.disable_telemetry_events()
TREE = Path(os.environ["PHARMABOT_BASELINE"])
if not Path(pharmabot_ml.__file__).is_relative_to(TREE):
    raise SystemExit(f"expected the baseline code, got {pharmabot_ml.__file__}")
ARTIFACTS, BUILD = v2.ARTIFACTS, TREE / "machine-learning/build"
REGISTRY = v2.REGISTRY
MODELS = ("tcn", "lstm_physics", "survival", "transformer", "lstm", "gru", "gbm", "random_forest",
          "ridge", "age", "weibull", "autoencoder")  # fmt: skip
# ranges are stored with two decimals, so rounding inside a network can move one by 0.01 h. The
# documents print hours with one decimal, percentages with one and PR-AUC with three
TOLERANCE = {"hours": 0.0101, "shares": 0.0005}


def report(name: str, rows: dict) -> None:
    lines = {k: r for k, r in rows.items() if "numbers_compared" in r}
    for k, r in rows.items():
        lines |= {f"{k}, {part}": v for part, v in r.items()
                  if isinstance(v, dict) and "numbers_compared" in v}  # fmt: skip
    good = {k: all(r[u]["largest_difference"] <= limit for u, limit in TOLERANCE.items())
            for k, r in lines.items()}  # fmt: skip
    save(f"v2/{name}", {"baseline": BASELINE, "environment": environment(),
                        "tolerance": TOLERANCE, "reproduced": all(good.values()),
                        "numbers_compared": sum(r["numbers_compared"] for r in lines.values()),
                        "rows": rows})  # fmt: skip
    for k, r in lines.items():
        gaps = ", ".join(f"{r[u]['largest_difference']:.3g} {u}" for u in TOLERANCE)
        print(f"{k:32} {r['numbers_compared']:4} numbers, largest difference {gaps}")
    differs = [k for k, v in good.items() if not v]
    print(f"differs: {differs}" if differs else "reproduced")


def dataset() -> None:
    published = json.loads((ARTIFACTS / "dataset.json").read_text())
    h = ds.simulate(ds.TRAINING)
    measured = ds.describe(ds.TRAINING, h)
    rows = {
        "sha256": {"published": published["sha256"], "measured": measured["sha256"],
                   "identical": published["sha256"] == measured["sha256"]},
        "facts": compare(published, measured),
    }  # fmt: skip
    report("dataset", rows)
    print("SHA-256 identical:", rows["sha256"]["identical"])


def anomaly_test_metrics(blob: bytes, meta: dict, data: Data) -> dict:
    """The version 2 numbers of the autoencoder, from its ONNX file and stored limits."""
    test = anomaly_windows(data.signals, data.h, data.test_r, 5)
    session = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    (residual,) = session.run(None, {"window": test.x})
    score = relative_residual(residual, test.complete, meta).max(1)
    usable, faulty = ~test.broken, test.fault >= 0
    out = anomaly_metrics(score[usable], faulty[usable], 1.0)
    out["recall_by_fault"] = {
        k: float((score[test.fault == i] > 1).mean()) if (test.fault == i).any() else None
        for i, k in enumerate(FAULT_KEYS)
    }
    out["alarms_on_broken_sensors"] = float((score[test.broken & ~faulty] > 1).mean())
    return out


def rescore() -> None:
    """Validation and test metrics of every shipped file on the regenerated fleet."""
    data = Data(240, 6000, 8)
    rows = {}
    for m in REGISTRY:
        if m["stage"] == "baseline":
            continue
        blob = (ARTIFACTS / m["file"]).read_bytes()
        t0 = time.time()
        if m["task"] == "anomaly":
            measured = anomaly_test_metrics(blob, m["meta"], data)
            rows[m["name"]] = compare(m["metrics"]["test"], measured)
        else:
            again = score_graph(blob, data)
            rows[m["name"]] = compare(m["metrics"], {"val": again["val"], "test": again["test"]})
            for part in ("intervals", "calibration"):
                rows[m["name"]][part] = compare(m["meta"][part], again[part])
        rows[m["name"]]["seconds"] = round(time.time() - t0, 1)
    for name in ("age", "weibull", "ridge", "random_forest"):
        published = next(m for m in REGISTRY if m["name"] == name)
        again = BASELINES[name](data)
        again = {k: again[k] for k in ("val", "test")}
        rows[f"{name} (retrained)"] = compare(published["metrics"], again)
    report("rescore", rows)


def conditions() -> None:
    published = json.loads((v2.RESULTS / "conditions.json").read_text())
    rows = {}
    models = [m for m in REGISTRY if m["task"] == "prognosis" and m["stage"] != "baseline"]
    for key, (_, spec) in ds.SHIFTED.items():
        h = ds.simulate(spec)
        for m in models:
            r = score_history((ARTIFACTS / m["file"]).read_bytes(), m["meta"], h)
            rows[f"{key}/{m['name']}"] = compare(
                published["prognosis"][key]["models"][m["name"]], {k: r[k] for k in v2.KEEP}
            )
        print(key, flush=True)
    report("conditions", rows)


def policies() -> None:
    """The maintenance year is a simulation driven by the model, so it must repeat exactly."""
    published = json.loads((v2.RESULTS / "policies.json").read_text())
    saved = {}
    keep, v2.save = v2.save, lambda name, data: saved.update({name: data})
    try:
        v2.policies()
    finally:
        v2.save = keep
    again = saved["policies"]
    rows = {
        p["policy"]: compare(p, q)
        for p, q in zip(published["policies"], again["policies"], strict=True)
    }
    rows["tuning"] = compare(dict(enumerate(published["tuning"])), dict(enumerate(again["tuning"])))
    report("policies", rows)


def hashes() -> None:
    files = sorted(ARTIFACTS.iterdir()) + sorted(v2.RESULTS.glob("*.json"))
    files += [TREE / "frontend/public/recording.json", TREE / "docs/demo.mp4"]
    files += [TREE / "docs/reports/benchmark-report.md", TREE / "docs/reports/test-report.md",
              TREE / "docs/cards/prognosis-model.md", TREE / "docs/cards/dataset.md"]  # fmt: skip
    save(
        "v2/hashes",
        {
            "baseline": BASELINE,
            "environment": environment(),
            "files": {
                str(f.relative_to(TREE)): {"sha256": sha256(f), "bytes": f.stat().st_size}
                for f in files
                if f.is_file()
            },
        },
    )


def leakage() -> None:
    """Can anything about the test robots, or about the future, reach a model or its choice?"""
    data = Data(240, 6000, 8)
    splits = [set(r.tolist()) for r in (data.train_r, data.val_r, data.test_r)]
    overlap = {"training and validation": splits[0] & splits[1],
               "training and test": splits[0] & splits[2],
               "validation and test": splits[1] & splits[2]}  # fmt: skip
    shipped = [m for m in REGISTRY if m["stage"] != "baseline"]

    # normalisation: the shipped numbers must follow from the training robots alone
    stats = np.array(shipped[0]["meta"]["normaliser"]["mean"])
    cleaned = ds.cleaned(data.h).channels
    from_train = ds.Normaliser.fit(cleaned[data.train_r]).mean
    from_all = ds.Normaliser.fit(cleaned).mean
    scale = np.array(shipped[0]["meta"]["normaliser"]["std"])

    # causality: features up to hour t must not change when everything after t is taken away
    changed, looked_at = 0, 0
    for t in (300, 1777, 4321):
        cut = ds.clean(data.h.channels[:20, : t + 1], axis=1)
        short = data.norm.features(cut, data.h.age_h[:20, : t + 1])
        changed += int((short != data.x[:20, : t + 1]).sum())
        looked_at += short.size

    # the same robot in two fleets would also be a leak
    fleets = {"training": ds.TRAINING, "gate": ds.replace(ds.BASE, robots=40, hours=48, seed=777)}
    fleets |= {k: ds.replace(v, hours=48, skip_hours=0) for k, (_, v) in ds.SHIFTED.items()}
    seen: dict[bytes, str] = {}
    twins = []
    for name, spec in fleets.items():
        h = data.h if name == "training" else ds.simulate(spec)
        for robot in np.nan_to_num(h.channels[:, :48], nan=-1):
            key = hashlib.sha256(robot.tobytes()).digest()
            if key in seen:
                twins.append([seen[key], name])
            seen[key] = name

    deployable = [m for m in shipped if m["task"] == "prognosis"]
    by = {s: min(deployable, key=lambda m: m["metrics"][s]["mae_last30d_h"])["name"]
          for s in ("val", "test")}  # fmt: skip
    rows = {
        "robots": dict(zip(("training", "validation", "test"), map(len, splits), strict=True)),
        "robots in two splits": {k: len(v) for k, v in overlap.items()},
        "largest gap to a normaliser fitted on the training robots, in standard deviations":
            float((np.abs(stats - from_train) / scale).max()),
        "largest gap to one fitted on all robots": float((np.abs(stats - from_all) / scale).max()),
        "features that change when the future is removed": changed,
        "features compared": looked_at,
        "robots that appear in two fleets": len(twins),
        "robots compared": len(seen) + len(twins),
        "champion": next(m["name"] for m in deployable if m["stage"] == "champion"),
        "lowest error on validation robots": by["val"],
        "lowest error on test robots": by["test"],
        "error of every model": {
            m["name"]: {s: m["metrics"][s]["mae_last30d_h"] for s in ("val", "test")}
            for m in deployable
        },
    }  # fmt: skip
    save("v2/leakage", {"baseline": BASELINE, "environment": environment(), **rows})
    print(json.dumps(rows, indent=1))


def zip_contents(file: Path) -> dict[str, str]:
    with zipfile.ZipFile(file) as z:
        return {i.filename: hashlib.sha256(z.read(i)).hexdigest()
                for i in z.infolist() if not i.is_dir()}  # fmt: skip


def builds() -> None:
    """The Mac app is compared file by file: a zip stores the time of the build, so the archive
    itself always differs. Signing on Linux needs rcodesign."""
    page, app = (Path(p).resolve() for p in sys.argv[2:4])
    front, desktop = TREE / "frontend", TREE / "desktop"
    for folder, commands in {
        front: (["npm", "ci"], ["npm", "run", "build:demo"]),
        desktop: (["npm", "ci"], ["npm", "run", "build"]),
    }.items():
        for command in commands:
            subprocess.run(command, cwd=folder, check=True, stdout=subprocess.DEVNULL)  # noqa: S603
    new_page = next((front / "dist-single").glob("*.html"))
    new_app = next((desktop / "out").glob("*.zip"))
    old, new = zip_contents(app), zip_contents(new_app)
    data = {
        "html": {"delivered": sha256(page), "rebuilt": sha256(new_page),
                 "bytes": new_page.stat().st_size, "identical": sha256(page) == sha256(new_page)},
        "mac_app": {
            "delivered_files": len(old),
            "rebuilt_files": len(new),
            "identical_files": sum(old.get(k) == v for k, v in new.items()),
            "different_files": sorted(
                k for k in old.keys() | new.keys() if old.get(k) != new.get(k)
            ),
            "archive_delivered": sha256(app),
            "archive_rebuilt": sha256(new_app),
        },
    }  # fmt: skip
    save("v2/builds", {"baseline": BASELINE, "environment": environment(), **data})
    print(json.dumps(data, indent=1))


def retrain() -> None:
    """Four trainings at a time, one thread each, as in version 2."""
    waiting, running = sys.argv[2:] or list(MODELS), []
    while waiting or running:
        while waiting and len(running) < 4:
            command = [sys.executable, "-m", "pharmabot_ml.cli", "train", waiting.pop(0)]
            running.append(subprocess.Popen(command, cwd=TREE / "machine-learning"))  # noqa: S603
        time.sleep(2)
        running = [p for p in running if p.poll() is None]


def bare(file: Path) -> tuple[bytes, dict[str, np.ndarray]]:
    """An ONNX graph without the debug notes of the exporter, which name folders of the machine
    that trained it, and its weights."""
    import onnx

    model = onnx.load(file)
    g = model.graph
    parts = [g.node, g.value_info, g.input, g.output, g.initializer, model.functions,
             *(f.node for f in model.functions)]  # fmt: skip
    for noted in [model, model.graph, *(item for part in parts for item in part)]:
        del noted.metadata_props[:]
    weights = {i.name: onnx.numpy_helper.to_array(i) for i in model.graph.initializer}
    return model.SerializeToString(deterministic=True), weights


def retrained() -> None:
    """Do the twelve trainings give the published numbers and the shipped files again?"""
    published = {(m["task"], m["name"]): m for m in REGISTRY}
    rows = {}
    for file in sorted(BUILD.glob("*-*.json")):
        again = json.loads(file.read_text())
        old = published[again["task"], again["name"]]
        row = rows[again["name"]] = compare(old["metrics"], again["metrics"])
        row["learning curve"] = compare(old["curve"], again["curve"])
        if "file" in old:
            new_file, old_file = file.with_suffix(".onnx"), ARTIFACTS / old["file"]
            (graph, weights), (old_graph, old_weights) = bare(new_file), bare(old_file)
            row["file"] = {
                "bytes_identical": sha256(new_file) == sha256(old_file),
                "identical_without_debug_notes": graph == old_graph,
                "weights_identical": weights.keys() == old_weights.keys()
                and all(np.array_equal(weights[k], old_weights[k]) for k in weights),
            }
            print(again["name"], row["file"])
    report("retrained", rows)


def native() -> None:
    """Three comparisons per model on the test windows of version 2.

    1. the exported ONNX file against the framework that trained it (same weights)
    2. the retrained ONNX file against the shipped one (does training repeat?)
    3. averages against the mean of their shipped members
    """
    import torch
    from pharmabot_ml.models import PROGNOSIS_MODELS
    from pharmabot_ml.train import summaries

    data = Data(240, 6000, 8)
    x = ds.gather(data.x, data.test)
    cap = v2.RUL_CAP_H
    rows: dict[str, dict] = {}

    def gaps(a: np.ndarray, b: np.ndarray, unit: float) -> dict:
        d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)) * unit
        p999 = float(np.quantile(d, 0.999))
        return {"max": float(d.max()), "mean": float(d.mean()), "p999": p999}

    def out(blob: bytes) -> tuple[np.ndarray, np.ndarray]:
        s = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
        parts = [s.run(None, {"window": x[i : i + 4096]}) for i in range(0, len(x), 4096)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    files = [m for m in REGISTRY if m["task"] == "prognosis" and m["stage"] != "baseline"]
    shipped = {m["name"]: out((ARTIFACTS / m["file"]).read_bytes()) for m in files}
    for name, cls in PROGNOSIS_MODELS.items():
        weights = BUILD / f"{name}.pt"
        if not weights.exists():
            print("no retrained weights for", name)
            continue
        net = cls()
        net.load_state_dict(torch.load(weights, weights_only=True))
        net.eval()
        with torch.no_grad():
            parts = [net(torch.from_numpy(x[i : i + 4096])) for i in range(0, len(x), 4096)]
        rul = torch.cat([p[0] for p in parts]).numpy()
        risk = torch.sigmoid(torch.cat([p[1] for p in parts])).numpy()
        again = out((BUILD / f"prognosis-{name}.onnx").read_bytes())
        rows[name] = {
            "windows": len(x),
            "native_vs_exported": {"rul_h": gaps(rul, again[0], cap),
                                   "risk": gaps(risk, again[1], 1)},
            "retrained_vs_shipped": {"rul_h": gaps(again[0], shipped[name][0], cap),
                                     "risk": gaps(again[1], shipped[name][1], 1)},
            "native_vs_shipped": {"rul_h": gaps(rul, shipped[name][0], cap),
                                  "risk": gaps(risk, shipped[name][1], 1)},
        }  # fmt: skip
        print(name, json.dumps(rows[name]), flush=True)

    # gradient boosting: scikit-learn itself against the shipped conversion
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    flat, y = summaries(data, data.train), ds.labels(data.h, data.train)
    test_flat = summaries(data, data.test)
    weight = 1 + 1.5 * np.exp(-y.rul_h / 120)
    kw = {"max_iter": 200, "learning_rate": 0.08, "random_state": 0}
    rul, risk = np.empty((len(x), 8)), np.empty((len(x), 8))
    for c in range(8):
        k, r = y.known[:, c], y.known_risk[:, c]
        reg = HistGradientBoostingRegressor(**kw).fit(flat[k], y.rul_h[k, c], weight[k, c])
        clf = HistGradientBoostingClassifier(**kw).fit(flat[r], y.fails[r, c])
        rul[:, c] = np.clip(reg.predict(test_flat), 0, cap) / cap
        risk[:, c] = clf.predict_proba(test_flat)[:, 1]
    rows["gbm"] = {
        "windows": len(x),
        "native_vs_shipped": {"rul_h": gaps(rul, shipped["gbm"][0], cap),
                              "risk": gaps(risk, shipped["gbm"][1], 1)},
        "note": "many windows have the same statistics, whose last digits NumPy and ONNX round "
                "differently, so single windows land in another leaf",
    }  # fmt: skip
    again = out((BUILD / "prognosis-gbm.onnx").read_bytes())
    was = shipped["gbm"]
    rows["gbm"]["retrained_vs_shipped"] = {"rul_h": gaps(again[0], was[0], cap),
                                           "risk": gaps(again[1], was[1], 1)}  # fmt: skip
    print("gbm", json.dumps(rows["gbm"]), flush=True)
    for name, members in (("ensemble", None), ("hybrid", None)):
        members = next(m for m in REGISTRY if m["name"] == name)["meta"]["members"]
        mean_rul = np.mean([np.clip(shipped[m][0], 0, 1) for m in members], 0)
        mean_risk = np.mean([shipped[m][1] for m in members], 0)
        rows[name] = {
            "windows": len(x),
            "members": members,
            "average_of_shipped_members_vs_shipped": {
                "rul_h": gaps(mean_rul, shipped[name][0], cap),
                "risk": gaps(mean_risk, shipped[name][1], 1),
            },
        }  # fmt: skip
        print(name, json.dumps(rows[name]), flush=True)
    save("v2/native", {"baseline": BASELINE, "environment": environment(),
                       "unit": "hours for rul_h, probability for risk", "rows": rows})  # fmt: skip


if __name__ == "__main__":
    steps = (dataset, rescore, conditions, policies, retrain, retrained, native, hashes, leakage,
             builds)  # fmt: skip
    {f.__name__: f for f in steps}[sys.argv[1]]()
