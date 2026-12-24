"""The CAD model, the component map, the simulator and the models must describe one robot."""

import json
import struct
import subprocess
import sys

import numpy as np
from pharmabot_ml.dataset import N_FEATURES
from pharmabot_sim.spec import CHANNEL_KEYS, COMPONENTS, FAULTS, N_CHANNELS


def glb_parts(path):
    data = path.read_bytes()
    magic, _, _ = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF"
    (length,) = struct.unpack("<I", data[12:16])
    nodes = json.loads(data[20 : 20 + length])["nodes"]
    return {n["name"].split("-")[0] for n in nodes if "mesh" in n}


def test_component_map_matches_spec_and_cad(root):
    m = json.loads((root / "digital-twin/component-map.json").read_text())
    assert set(m["components"]) == {c.key for c in COMPONENTS}
    mapped = {p for c in m["components"].values() for p in c["parts"]} | set(m["structure"])
    assert mapped == glb_parts(root / "cad-models/pharmabot.glb")
    assert set(m["see_through"]) <= set(m["structure"])


def test_spec_is_consistent():
    used = [ch for c in COMPONENTS for ch in c.channels]
    assert len(used) == len(set(used)), "a channel belongs to at most one component"
    assert set(used) <= set(CHANNEL_KEYS)
    assert {f.component for f in FAULTS.values()} <= {c.key for c in COMPONENTS}


def test_registry_is_deployable(root, registry):
    for task in ("prognosis", "anomaly"):
        assert sum(m["stage"] == "champion" for m in registry if m["task"] == task) == 1
    for m in registry:
        if m["stage"] == "baseline":
            continue
        assert (root / "machine-learning/artifacts" / m["file"]).stat().st_size > 1000
        assert np.shape(m["meta"]["normaliser"]["mean"]) == (N_CHANNELS,)
    # every channel, the age of every part, and the share of missing readings
    assert N_CHANNELS + len(COMPONENTS) + 1 == N_FEATURES


def test_shipped_numbers_belong_to_one_dataset(root, registry):
    """Every model was judged on the dataset that dataset.json describes."""
    dataset = json.loads((root / "machine-learning/artifacts/dataset.json").read_text())
    used = {m["meta"]["dataset"] for m in registry if m["stage"] != "baseline"}
    assert used == {dataset["sha256"]}
    evaluation = json.loads((root / "machine-learning/artifacts/evaluation.json").read_text())
    assert evaluation["dataset"]["sha256"] == dataset["sha256"]
    champion = next(
        m["name"] for m in registry if m["task"] == "prognosis" and m["stage"] == "champion"
    )
    assert evaluation["explanations"]["model"] == champion
    assert all(champion in r["models"] for r in evaluation["conditions"]["prognosis"].values())


def test_champion_was_chosen_on_validation(registry):
    deployable = [m for m in registry if m["task"] == "prognosis" and m["stage"] != "baseline"]
    best = min(deployable, key=lambda m: m["metrics"]["val"]["mae_last30d_h"])
    assert best["stage"] == "champion"


def test_documents_show_the_measured_numbers(root):
    """Tables in README.md and docs/ come from the files above; `make docs` refreshes them."""
    check = [sys.executable, "benchmarks/report.py", "--check"]
    result = subprocess.run(check, cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
