"""Decides whether a model may be offered for promotion.

Every limit lives in `gates.json`, so it can be reviewed and changed without touching code;
`PHARMABOT_GATES` names another file. A model must pass every gate. Missing evidence is a
failure, not a pass: a component with too few failures to judge keeps the model out.

The gate never deploys anything. It archives models that fail and leaves the final click to a
person.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from math import isnan
from pathlib import Path

from pharmabot_sim.spec import COMPONENTS

LABEL = {c.key: c.label for c in COMPONENTS}


@dataclass(frozen=True)
class Check:
    gate: str
    passed: bool
    text: str  # what was measured and what is allowed, for people


def limits() -> dict:
    file = os.environ.get("PHARMABOT_GATES") or Path(__file__).with_name("gates.json")
    return json.loads(Path(file).read_text())


def judge_prognosis(findings: dict, gates: dict) -> list[Check]:
    """`findings` comes from `evaluation.compare`: the numbers of one model on new robots and on
    the changed fleets, the paired differences to the champion, and what the file costs to run."""
    out: list[Check] = []

    def check(gate: str, passed: bool, text: str) -> None:
        out.append(Check(gate, bool(passed), text))

    new = findings["fleets"]["new_robots"]
    g = gates["component_coverage"]
    for c, share in new["per_component"]["coverage_last30d"].items():
        lives = new["failures"][c]
        if lives < g["min_lives"]:
            check("component coverage", False,
                  f"{LABEL[c]}: {lives} failures are too few to judge, "
                  f"{g['min_lives']} are needed")  # fmt: skip
            continue
        check("component coverage", g["low"] <= share <= g["high"],
              f"{LABEL[c]}: the 80% range holds {share:.1%} of the time, "
              f"allowed {g['low']:.0%} to {g['high']:.0%}")  # fmt: skip

    g = gates["near_failure_bias"]
    check("near-failure bias", abs(new["bias_final72h_h"]) <= g["fleet_h"],
          f"mean error in the final 72 h is {new['bias_final72h_h']:+.1f} h, "
          f"allowed {g['fleet_h']:g} h either way")  # fmt: skip
    for c, bias in new["per_component"]["bias_final72h_h"].items():
        if new["failures"][c] < gates["component_coverage"]["min_lives"]:
            continue  # reported above
        check("near-failure bias", abs(bias) <= g["component_h"],
              f"{LABEL[c]}: mean error in the final 72 h is {bias:+.1f} h, "
              f"allowed {g['component_h']:g} h either way")  # fmt: skip

    g = gates["detection"]
    check("failure detection", new["risk_pr_auc"] >= g["pr_auc"],
          f"PR-AUC for failures within 7 days is {new['risk_pr_auc']:.3f}, "
          f"at least {g['pr_auc']:.3f} is needed")  # fmt: skip
    check("failure detection", new["warned_a_day_ahead"] >= g["warned"],
          f"{new['warned_a_day_ahead']:.1%} of failures are announced a day ahead, "
          f"at least {g['warned']:.0%} is needed")  # fmt: skip
    check("failure detection", new["false_alarms_per_robot_month"] <= g["false_alarms"],
          f"{new['false_alarms_per_robot_month']:.2f} false alarms per robot and month, "
          f"at most {g['false_alarms']:.2f} is allowed")  # fmt: skip

    def no_worse(gate: str, fleet: dict, metric: str, loss: float, name: str) -> None:
        """The whole 95% interval of the paired difference has to stay above the allowed loss."""
        if not (gap := fleet.get("against_champion", {}).get(metric)):
            return
        check(gate, gap["interval"][0] >= -loss,
              f"{name} differs from the champion by {gap['difference']:+.4f} "
              f"(95% interval {gap['interval'][0]:+.4f} to {gap['interval'][1]:+.4f}), "
              f"a loss of {loss:g} is allowed")  # fmt: skip

    no_worse("failure detection", new, "risk_pr_auc", g["pr_auc_loss"], "PR-AUC")
    no_worse("failure detection", new, "warned_a_day_ahead", g["warned_loss"],
             "the share of failures announced a day ahead")  # fmt: skip

    g = gates["interval"]
    check("interval width", new["width_last30d_h"] <= g["width_h"],
          f"the range is {new['width_last30d_h']:.0f} h wide, "
          f"at most {g['width_h']:g} h is allowed")  # fmt: skip
    if gap := new.get("against_champion", {}).get("interval_score_all_h"):
        # over all parts: looking only at those that failed would reward ranges that rule out
        # that a part stays healthy
        score = new["interval_score_all_h"]
        champion = score - gap["difference"]
        check("interval width", score <= champion * (1 + g["score_excess"]),
              f"interval score {score:.0f} h against {champion:.0f} h of the champion, "
              f"{g['score_excess']:.0%} more is allowed")  # fmt: skip

    g = gates["shift"]
    for name, fleet in findings["fleets"].items():
        if name == "new_robots":
            continue
        where, share = fleet["label"], fleet["coverage_last30d"]
        check("distribution shift", g["coverage_low"] <= share <= g["coverage_high"],
              f"{where}: the 80% range holds {share:.1%} of the time, "
              f"allowed {g['coverage_low']:.0%} to {g['coverage_high']:.0%}")  # fmt: skip
        shares = fleet["per_component"]["coverage_last30d"]
        # a component that never failed there has no share. It counts as the weakest
        c = min(shares, key=lambda k: (not isnan(shares[k]), shares[k]))
        low = "no failures to judge" if isnan(shares[c]) else f"{shares[c]:.1%}"
        check("distribution shift", shares[c] >= g["component_coverage_low"],
              f"{where}: the weakest component is {LABEL[c]} with {low}, "
              f"at least {g['component_coverage_low']:.0%} is needed")  # fmt: skip
        check("distribution shift", abs(fleet["bias_final72h_h"]) <= g["bias_h"],
              f"{where}: mean error in the final 72 h is {fleet['bias_final72h_h']:+.1f} h, "
              f"allowed {g['bias_h']:g} h either way")  # fmt: skip
        no_worse("distribution shift", fleet, "risk_pr_auc", g["pr_auc_loss"], f"{where}: PR-AUC")

    g, r = gates["resources"], findings["resources"]
    check("resources", r["latency_ms_p95"] <= g["latency_ms_p95"],
          f"95% of single windows take at most {r['latency_ms_p95']:.2f} ms, "
          f"allowed {g['latency_ms_p95']:g} ms")  # fmt: skip
    check("resources", r["windows_per_second"] >= g["windows_per_second"],
          f"{r['windows_per_second']:,.0f} windows per second in batches of 64, "
          f"at least {g['windows_per_second']:,} are needed")  # fmt: skip
    check("resources", r["memory_mb"] <= g["memory_mb"],
          f"{r['memory_mb']:.0f} MB of memory, allowed {g['memory_mb']:g} MB")  # fmt: skip
    check("resources", r["file_mb"] <= g["file_mb"],
          f"the file has {r['file_mb']:.1f} MB, allowed {g['file_mb']:g} MB")  # fmt: skip
    return out


def judge_anomaly(new: dict, champion: dict | None, gates: dict) -> list[Check]:
    if champion is None:
        return []
    g, was = gates["against_champion"], champion
    return [
        Check("fault detection", new["pr_auc"] >= was["pr_auc"] * (1 - g["pr_auc_loss"]),
              f"PR-AUC for faults is {new['pr_auc']:.3f}, the champion has {was['pr_auc']:.3f}"),
        Check("fault detection",
              new["false_alarm_rate"] <= was["false_alarm_rate"] * (1 + g["false_alarm_excess"]),
              f"the false alarm rate is {new['false_alarm_rate']:.1%}, "
              f"the champion has {was['false_alarm_rate']:.1%}"),
    ]  # fmt: skip


def verdict(checks: list[Check]) -> dict:
    """What is stored with the model and shown to the operator."""
    failed = [c for c in checks if not c.passed]
    reason = f"passed {len(checks)} checks" if checks else "no champion to compare with"
    if failed:
        more = f" (and {len(failed) - 1} more checks failed)" if len(failed) > 1 else ""
        reason = failed[0].text + more
    return {"passed": not failed, "reason": reason, "checks": [asdict(c) for c in checks]}
