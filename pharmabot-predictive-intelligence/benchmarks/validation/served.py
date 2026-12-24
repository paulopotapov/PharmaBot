"""The models of the final evaluation, exactly as the platform would serve them.

version_2          the champion of release 2.0.0, as shipped
hybrid_new_table   the same file with the new correction, ranges and risk scale
gru_varied, ...    trained on varied robots by `python -m pharmabot_ml.cli train NAME`
"""

from __future__ import annotations

import json

from common import ARTIFACTS, ROOT
from fleets import registry
from pharmabot_ml.dataset import Normaliser
from pharmabot_ml.train import calibrate, run_windows
from pharmabot_mlops.evaluation import Served

BUILD = ROOT / "machine-learning/build"


def served(name: str) -> Served:
    if name.endswith("_varied"):
        stem = BUILD / f"prognosis-{name.removesuffix('_varied')}"
        meta = json.loads(stem.with_suffix(".json").read_text())["meta"]
        return stem.with_suffix(".onnx").read_bytes(), meta
    blob, meta = (ARTIFACTS / "hybrid.onnx").read_bytes(), registry()["hybrid"]["meta"]
    if name == "version_2":
        return blob, meta
    file = BUILD / "validation/hybrid-new-table.json"
    if not file.exists():
        norm = Normaliser.from_json(meta["normaliser"])
        file.write_text(json.dumps(calibrate(lambda f, s: run_windows(blob, f, s), norm)))
    return blob, {"normaliser": meta["normaliser"]} | json.loads(file.read_text())
