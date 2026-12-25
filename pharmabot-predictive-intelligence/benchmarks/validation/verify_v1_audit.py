"""The version 1 numbers quoted in the audit, the case study and the white paper, measured again.

    python benchmarks/validation/verify_v1_audit.py

The audit published them without a raw file. This scores the version 1 models with the version 1
code, from a separate checkout of the audited commit, on the regenerated version 1 test robots.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from common import ROOT, environment, git, save

AUDITED = "0a6209f5b5c9915a35cb091d8dee90dda7935e69"

if "PHARMABOT_V1" not in os.environ:
    checkout = ROOT / "machine-learning/build/version-1"
    if not checkout.exists():
        git("worktree", "add", "--detach", str(checkout), AUDITED)
    tree = checkout / ROOT.name
    folders = ("telemetry-simulator", "backend", "machine-learning")
    env = {"PYTHONPATH": os.pathsep.join(str(tree / f) for f in folders), "PHARMABOT_V1": str(tree)}
    again = [sys.executable, __file__]
    raise SystemExit(subprocess.run(again, env=os.environ | env).returncode)  # noqa: S603

import onnxruntime as ort  # noqa: E402
import pharmabot_ml  # noqa: E402
from pharmabot_ml import dataset as ds  # noqa: E402
from pharmabot_ml.evaluate import apply_intervals  # noqa: E402
from pharmabot_ml.train import Data  # noqa: E402
from pharmabot_sim.spec import COMPONENT_KEYS, RUL_CAP_H  # noqa: E402

TREE = Path(os.environ["PHARMABOT_V1"])
assert Path(pharmabot_ml.__file__).is_relative_to(TREE)  # noqa: S101


def calibration_error(risk: np.ndarray, fails: np.ndarray) -> float:
    which = np.clip((risk * 10).astype(int), 0, 9)
    return float(sum(abs(risk[which == b].mean() - fails[which == b].mean()) * (which == b).mean()
                     for b in range(10) if (which == b).any()))  # fmt: skip


def main() -> None:
    artifacts = TREE / "machine-learning/artifacts"
    models = json.loads((artifacts / "registry.json").read_text())["models"]
    data = Data(240, 6000, 8)
    x, (true, fails) = ds.gather(data.x, data.test), ds.labels(data.h, data.test)
    near, out = true < RUL_CAP_H, {}
    for m in models:
        if m["task"] != "prognosis" or m["stage"] == "baseline":
            continue
        session = ort.InferenceSession(artifacts / m["file"], providers=["CPUExecutionProvider"])
        parts = [session.run(None, {"window": x[i : i + 4096]}) for i in range(0, len(x), 4096)]
        rul = np.clip(np.concatenate([p[0] for p in parts]), 0, 1) * RUL_CAP_H
        risk = np.concatenate([p[1] for p in parts])
        low, high = apply_intervals(rul, m["meta"]["intervals"])
        inside, error = (true >= low) & (true <= high), rul - true
        row = out[m["name"]] = {
            "stage": m["stage"],
            "mae_stored_h": m["metrics"]["test"]["mae_last30d_h"],
            "mae_last30d_h": float(np.abs(error)[near].mean()),
            "brier": float(((risk - fails) ** 2).mean()),
            "calibration_error": calibration_error(risk.ravel(), fails.ravel()),
            "coverage_all": float(inside.mean()),
            "coverage_last30d": float(inside[near].mean()),
        }
        if m["stage"] == "champion":
            row["by_true_life"] = {
                f"{a}-{b} h": {
                    "windows": int(k.sum()),
                    "mae_h": float(np.abs(error)[k].mean()),
                    "bias_h": float(error[k].mean()),
                    "coverage": float(inside[k].mean()),
                }
                for a, b in ((0, 72), (72, 168), (168, 336), (336, 720))
                for k in [(true >= a) & (true < b)]
            }  # fmt: skip
            row["coverage_last30d_by_component"] = {
                c: float(inside[:, i][near[:, i]].mean()) for i, c in enumerate(COMPONENT_KEYS)
            }
        print(m["name"], json.dumps(row), flush=True)
    save("v2/version-1-audit", {"audited_commit": AUDITED, "environment": environment(),
                                "simulated": True, "models": out})  # fmt: skip


if __name__ == "__main__":
    main()
