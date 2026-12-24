"""The promotion gate: every limit can stop a model, and no model can prepare for its judges."""

import copy
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from pharmabot_ml import dataset as ds
from pharmabot_mlops import evaluation
from pharmabot_mlops.gate import judge_anomaly, judge_prognosis, limits, verdict
from pharmabot_sim.spec import COMPONENT_KEYS

GATES = limits()["prognosis"]


def every(value):
    return dict.fromkeys(COMPONENT_KEYS, value)


def gap(difference, low, high):
    return {"difference": difference, "interval": [low, high], "meaningful": low > 0 or high < 0}


def good_model() -> dict:
    """What `evaluation.compare` returns for a model that should pass."""
    new = {
        "label": "new robots",
        "failures": every(200),
        "coverage_last30d": 0.8,
        "bias_final72h_h": 0.5,
        "per_component": {"coverage_last30d": every(0.8), "bias_final72h_h": every(1.0)},
        "risk_pr_auc": 0.945,
        "warned_a_day_ahead": 0.995,
        "false_alarms_per_robot_month": 0.03,
        "width_last30d_h": 212,
        "interval_score_all_h": 185,
        "against_champion": {
            "risk_pr_auc": gap(0.001, -0.002, 0.004),
            "warned_a_day_ahead": gap(0.0, -0.002, 0.002),
            "interval_score_all_h": gap(-5, -9, -1),
        },
    }
    return {
        "fleets": {
            "new_robots": new,
            "heavy_use": copy.deepcopy(new) | {"label": "35% more work"},
        },
        "resources": {
            "latency_ms_p95": 0.5,
            "windows_per_second": 9000,
            "memory_mb": 80,
            "file_mb": 7,
        },
    }


def judged(change=lambda f: None, gates=GATES) -> dict:
    found = good_model()
    change(found)
    return verdict(judge_prognosis(found, gates))


def test_a_good_model_passes_every_check():
    result = judged()
    assert result["passed"], result["reason"]
    assert {c["gate"] for c in result["checks"]} == {
        "component coverage",
        "near-failure bias",
        "failure detection",
        "interval width",
        "distribution shift",
        "resources",
    }


def new(key, value):
    return lambda f: f["fleets"]["new_robots"].update({key: value})


def part(key, value, fleet="new_robots"):
    return lambda f: f["fleets"][fleet]["per_component"][key].update(battery=value)


def shifted(key, value):
    return lambda f: f["fleets"]["heavy_use"].update({key: value})


def against(metric, *values, fleet="new_robots"):
    return lambda f: f["fleets"][fleet]["against_champion"].update({metric: gap(*values)})


def costs(key, value):
    return lambda f: f["resources"].update({key: value})


@pytest.mark.parametrize(
    ("gate", "change"),
    [
        # the battery range of release 2.0.0, which its own gate let through
        ("component coverage", part("coverage_last30d", 0.702)),
        ("component coverage", part("coverage_last30d", 0.93)),
        ("component coverage", lambda f: f["fleets"]["new_robots"]["failures"].update(battery=12)),
        # the optimism of release 2.0.0, and the opposite mistake
        ("near-failure bias", new("bias_final72h_h", 21.2)),
        ("near-failure bias", new("bias_final72h_h", -21.2)),
        ("near-failure bias", part("bias_final72h_h", 40)),
        ("failure detection", new("risk_pr_auc", 0.85)),
        ("failure detection", new("warned_a_day_ahead", 0.9)),
        ("failure detection", new("false_alarms_per_robot_month", 0.5)),
        ("failure detection", against("risk_pr_auc", -0.02, -0.03, -0.012)),
        ("failure detection", against("warned_a_day_ahead", -0.02, -0.04, -0.01)),
        # coverage must not be bought with useless width
        ("interval width", new("width_last30d_h", 500)),
        ("interval width", against("interval_score_all_h", 40, 30, 50)),
        ("distribution shift", shifted("coverage_last30d", 0.6)),
        ("distribution shift", part("coverage_last30d", 0.4, "heavy_use")),
        ("distribution shift", shifted("bias_final72h_h", 38)),
        ("distribution shift", against("risk_pr_auc", -0.05, -0.06, -0.04, fleet="heavy_use")),
        ("resources", costs("latency_ms_p95", 80)),
        ("resources", costs("windows_per_second", 100)),
        ("resources", costs("memory_mb", 4000)),
        ("resources", costs("file_mb", 500)),
    ],
)
def test_every_gate_can_stop_a_model(gate, change):
    result = judged(change)
    assert not result["passed"]
    assert {c["gate"] for c in result["checks"] if not c["passed"]} == {gate}
    assert result["reason"].startswith(next(c["text"] for c in result["checks"] if not c["passed"]))


def test_uncertain_losses_do_not_pass_as_equal():
    """A difference that looks small but could be large is not proof of being as good."""
    result = judged(against("risk_pr_auc", -0.002, -0.03, 0.026))
    assert not result["passed"]


def test_missing_numbers_do_not_pass():
    nothing = float("nan")
    assert not judged(new("bias_final72h_h", nothing))["passed"]
    assert not judged(new("risk_pr_auc", nothing))["passed"]
    for component in COMPONENT_KEYS:  # wherever it stands in the list
        shares = every(0.8) | {component: nothing}
        change = {"coverage_last30d": shares, "bias_final72h_h": every(1.0)}
        assert not judged(shifted("per_component", change))["passed"]


def test_limits_are_settings(tmp_path, monkeypatch):
    changed = limits()
    changed["prognosis"]["component_coverage"]["high"] = 0.79
    file = tmp_path / "gates.json"
    file.write_text(json.dumps(changed))
    monkeypatch.setenv("PHARMABOT_GATES", str(file))
    assert not judged(gates=limits()["prognosis"])["passed"]
    monkeypatch.delenv("PHARMABOT_GATES")
    assert judged(gates=limits()["prognosis"])["passed"]


def test_the_gate_asks_for_what_was_promised():
    """Release 2.0.0 let models through with 70% of the 80% range, on average over all parts."""
    share = GATES["component_coverage"]
    assert share["low"] >= 0.75 and share["high"] <= 0.85
    assert GATES["near_failure_bias"]["fleet_h"] <= 5


def test_anomaly_model_must_keep_up_with_the_champion():
    champion, gates = {"pr_auc": 0.95, "false_alarm_rate": 0.005}, limits()["anomaly"]
    assert verdict(judge_anomaly(champion, champion, gates))["passed"]
    worse, louder = champion | {"pr_auc": 0.8}, champion | {"false_alarm_rate": 0.02}
    assert not verdict(judge_anomaly(worse, champion, gates))["passed"]
    assert not verdict(judge_anomaly(louder, champion, gates))["passed"]
    assert verdict(judge_anomaly(champion, None, gates))["passed"]


# --- new robots for every model -------------------------------------------------------------
SIZE = limits()["evaluation"]
META = {"life_table": {"life_h": [1.0]}, "calibration": {"slope": 1.0}, "config": {"seed": 0}}


def test_every_model_meets_its_own_robots():
    seed = evaluation.seed_of((b"weights", META))
    assert seed == evaluation.seed_of((b"weights", dict(reversed(META.items()))))
    assert seed != evaluation.seed_of((b"other weights", META))
    recalibrated = META | {"calibration": {"slope": 1.1}}
    assert seed != evaluation.seed_of((b"weights", recalibrated))
    # what does not change an answer does not change the robots, so it cannot buy a second try
    assert seed == evaluation.seed_of((b"weights", META | {"note": "please try again"}))


def test_judging_robots_are_never_training_robots():
    used = {s.seed for s in (ds.TRAINING, *ds.CALIBRATION, *[s for _, s in ds.SHIFTED.values()])}
    used |= {s.seed for s in ds.varied(240, 100)}
    seeds = [spec.seed for _, _, spec in evaluation.fleets(evaluation.seed_of((b"x", META)), SIZE)]
    assert len({str(s) for s in seeds}) == len(ds.SHIFTED)
    assert not {str(s) for s in seeds} & {str(s) for s in used}
    small = [replace(ds.BASE, robots=3, hours=200, seed=s) for s in seeds[:2]]
    prints = {ds.fingerprint(ds.simulate(s)) for s in small}
    assert len(prints) == 2


def test_the_whole_evaluation_runs_on_a_shipped_model(root, registry):
    """A tiny fleet is no evidence, and the gate says so instead of letting the model through."""
    m = next(m for m in registry if m["task"] == "prognosis" and m["stage"] == "champion")
    served = (root / "machine-learning/artifacts" / m["file"]).read_bytes(), m["meta"]
    size = {"robots": 6, "shifted_robots": 4, "hours": 1500, "stride_h": 48, "resamples": 20}
    said = []
    found = evaluation.compare(served, served, size, said.append)
    assert len(said) == len(ds.SHIFTED) == len(found["fleets"])
    again = evaluation.compare(served, None, size, said.append)
    assert again["fleets"]["new_robots"]["sha256"] == found["fleets"]["new_robots"]["sha256"]
    for fleet in found["fleets"].values():
        assert all(g["difference"] == 0 for g in fleet["against_champion"].values())
    result = verdict(judge_prognosis(found, GATES))
    assert not result["passed"]
    assert any("too few to judge" in c["text"] for c in result["checks"])
    # the database refuses NaN, which small fleets produce
    json.dumps([evaluation.storable(found), result], allow_nan=False)


def test_seed_is_a_plain_hash_that_anyone_can_repeat():
    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    shaping = {k: META[k] for k in ("calibration", "life_table")}  # in alphabetical order
    parts = {
        "onnx_sha256": digest(b"weights"),
        "serving_sha256": digest(json.dumps(shaping).encode()),
    }
    seed = evaluation.seed_of((b"weights", META))
    assert seed == int(digest(json.dumps(parts).encode())[:16], 16)
    assert np.random.default_rng([seed, 0]).random() < 1
