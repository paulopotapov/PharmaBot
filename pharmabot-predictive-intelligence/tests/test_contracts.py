"""The CAD model, the component map, the simulator and the models must describe one robot."""

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from pharmabot_ml.dataset import N_FEATURES
from pharmabot_ml.registry import identity
from pharmabot_sim.spec import CHANNEL_KEYS, COMPONENTS, FAULTS, N_CHANNELS


def serving(registry):
    """The model for remaining life that a new installation starts with."""
    return next(m for m in registry if m["task"] == "prognosis" and m["stage"] == "champion")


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


def test_shipped_numbers_belong_to_known_datasets(root, registry):
    """The champion learned from the dataset that dataset.json describes, every other model from
    the one of release 2.0.0."""

    def read(file):
        return json.loads((root / file).read_text())

    now = read("machine-learning/artifacts/dataset.json")["sha256"]
    before = read("benchmarks/archive/v2.0.0/dataset.json")["sha256"]
    champion = serving(registry)
    for m in registry:
        if m["stage"] != "baseline":
            assert m["meta"]["dataset"] == (now if m is champion else before), m["name"]
    evaluation = read("machine-learning/artifacts/evaluation.json")
    assert evaluation["dataset"]["sha256"] == now
    assert evaluation["explanations"]["model"] == champion["name"]
    for fleet in evaluation["conditions"]["prognosis"].values():
        assert champion["name"] in fleet["models"]


def test_version_2_is_preserved(root):
    """Every benchmark file of release 2.0.0 still exists byte for byte."""
    published = json.loads((root / "benchmarks/results/validation/v2/hashes.json").read_text())
    for name, about in published["files"].items():
        copy = root / "benchmarks/archive/v2.0.0" / Path(name).name
        kept = copy if copy.exists() else root / name
        assert hashlib.sha256(kept.read_bytes()).hexdigest() == about["sha256"], name


def test_champion_is_the_model_that_was_frozen_and_passed(root, registry):
    """Chosen on development robots, judged once on robots whose seeds come from the hash of the
    frozen protocol, and shipped without a change."""
    results = root / "benchmarks/results/validation"
    file = root / "benchmarks/validation/protocol.json"
    protocol, plan = hashlib.sha256(file.read_bytes()).hexdigest(), json.loads(file.read_text())
    final = json.loads((results / "final/results.json").read_text())
    study = json.loads((results / "development/models.json").read_text())
    champion = serving(registry)
    name = champion["name"]
    assert name == study["choice"]["chosen"] == plan["candidate"] == final["candidate"]
    assert final["protocol_sha256"] == protocol
    for fleet, about in final["fleets"].items():
        digest = hashlib.sha256(f"{protocol}:{fleet}".encode()).digest()
        assert about["seed"] == str(int.from_bytes(digest[:8]))
    blob = (root / "machine-learning/artifacts" / champion["file"]).read_bytes()
    assert identity(blob, champion["meta"]) == plan["models"][name]
    assert final["models"][name]["gate"]["passed"]
    assert champion["meta"]["final_evaluation"] == final["models"][name]["gate"]


def test_documents_show_the_measured_numbers(root):
    """Tables in README.md and docs/ come from the files above; `make docs` refreshes them."""
    check = [sys.executable, "benchmarks/report.py", "--check"]
    result = subprocess.run(check, cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
