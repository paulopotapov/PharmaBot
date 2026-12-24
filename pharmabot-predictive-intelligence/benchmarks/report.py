"""Fills the tables in README.md and docs/ from the measured files, so no number is typed by hand.

    python benchmarks/report.py            write the tables
    python benchmarks/report.py --check    fail when a document is out of date

A table lives between `<!-- table:name -->` and `<!-- end -->`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from pharmabot_sim.spec import CHANNELS, COMPONENTS, FAULTS

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "machine-learning/artifacts"
BLOCK = re.compile(r"(<!-- table:([a-z-]+) -->\n).*?(<!-- end -->)", re.S)
NAME = {
    "ensemble": "Networks averaged",
    "hybrid": "Networks and boosting averaged",
    "gbm": "Gradient boosting",
    "lstm": "LSTM",
    "lstm_physics": "LSTM with physics loss",
    "gru": "GRU",
    "tcn": "Temporal convolutional network",
    "transformer": "Transformer",
    "survival": "Weibull survival network",
    "random_forest": "Random forest",
    "ridge": "Linear (ridge) regression",
    "weibull": "Weibull by age",
    "age": "Replacement by age",
    "autoencoder": "Autoencoder",
    "pca": "PCA",
    "zscore": "Per-channel z-score",
    "isolation_forest": "Isolation forest",
}
LABEL = {c.key: c.label for c in COMPONENTS} | {c.key: c.label for c in CHANNELS}
LABEL |= {
    "age": "Age of the part",
    "operation": "How the robot is used",
    "other": "Readings of other parts",
}
POLICY = {
    "corrective": "Repair after a failure",
    "preventive": "Replace by age",
    "predictive": "Replace when predicted",
}


def percent(v: float | None, digits: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{digits}f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    line = "|" + "|".join(["---", *["---:"] * (len(head) - 1)]) + "|"
    return (
        "\n".join(
            ["| " + " | ".join(r) + " |" for r in [head]]
            + [line]
            + ["| " + " | ".join(r) + " |" for r in rows]
        )
        + "\n"
    )


class Tables:
    def __init__(self) -> None:
        models = json.loads((ARTIFACTS / "registry.json").read_text())["models"]
        self.data = json.loads((ARTIFACTS / "evaluation.json").read_text())
        self.dataset = json.loads((ARTIFACTS / "dataset.json").read_text())
        self.prognosis = sorted(
            (m for m in models if m["task"] == "prognosis"),
            key=lambda m: m["metrics"]["test"]["mae_last30d_h"],
        )
        self.anomaly = sorted(
            (m for m in models if m["task"] == "anomaly"),
            key=lambda m: -m["metrics"]["test"]["pr_auc"],
        )
        self.champion = next(m for m in self.prognosis if m["stage"] == "champion")

    def name(self, m: dict) -> str:
        return f"**{NAME[m['name']]}**" if m["stage"] == "champion" else NAME[m["name"]]

    def summary(self) -> str:
        head = ["Model", "Mean error, last 30 days", "Failure within 7 days, PR-AUC"]
        return table(
            head,
            [
                [self.name(m), f"{t['mae_last30d_h']:.1f} h", f"{t['risk_pr_auc']:.3f}"]
                for m in self.prognosis
                for t in [m["metrics"]["test"]]
            ],
        )

    def life(self) -> str:
        head = [
            "Model",
            "MAE (h)",
            "RMSE (h)",
            "Median error (h)",
            "Bias under 72 h (h)",
            "80% range holds",
            "PR-AUC",
            "Precision",
            "Recall",
            "F1",
            "Brier",
            "ECE",
        ]
        rows = []
        for m in self.prognosis:
            t = m["metrics"]["test"]
            rows.append(
                [
                    self.name(m),
                    *(f"{t[k]:.1f}" for k in ("mae_last30d_h", "rmse_last30d_h")),
                    f"{t['median_ae_last30d_h']:.1f}",
                    f"{t['bias_last72h_h']:+.1f}",
                    percent(t["interval_coverage_last30d"]),
                    f"{t['risk_pr_auc']:.3f}",
                    *(f"{t[k]:.2f}" for k in ("risk_precision", "risk_recall", "risk_f1")),
                    *(f"{t[k]:.4f}" for k in ("brier", "calibration_error")),
                ]
            )
        return table(head, rows)

    def seeds(self) -> str:
        rows = []
        for m in self.prognosis:
            if s := m["metrics"].get("seeds"):
                mean, sd = s["mae_last30d_h"]
                rows.append([NAME[m["name"]], str(s["runs"]), f"{mean:.1f} ± {sd:.1f}"])
        return table(["Model", "Trainings", "MAE, last 30 days (h)"], rows)

    def alarms(self) -> str:
        head = [
            "Model",
            "Failures",
            "Warned a day ahead",
            "Median warning (h)",
            "False alarms per robot and month",
        ]
        return table(
            head,
            [
                [
                    self.name(m),
                    str(a["failures"]),
                    percent(a["warned_a_day_ahead"]),
                    f"{a['median_lead_h']:.0f}",
                    f"{a['false_alarms_per_robot_month']:.2f}",
                ]
                for m in self.prognosis
                for a in [m["metrics"]["test"]["alarms"]]
            ],
        )

    def components(self) -> str:
        t = self.champion["metrics"]["test"]
        error, cover = t["per_component_mae_last30d_h"], t["per_component_coverage_last30d"]
        return table(
            ["Component", "MAE, last 30 days (h)", "80% range holds"],
            [
                [LABEL[k], f"{error[k]:.1f}", percent(cover[k])]
                for k in sorted(error, key=error.get)
            ],
        )

    def conditions(self) -> str:
        head = [
            "Fleet",
            "MAE, last 30 days (h)",
            "Bias under 72 h (h)",
            "PR-AUC",
            "80% range holds",
            "Warned a day ahead",
            "False alarms per robot and month",
        ]
        rows = []
        for r in self.data["conditions"]["prognosis"].values():
            m = r["models"][self.champion["name"]]
            rows.append(
                [
                    r["label"],
                    f"{m['mae_last30d_h']:.1f}",
                    f"{m['bias_last72h_h']:+.1f}",
                    f"{m['risk_pr_auc']:.3f}",
                    percent(m["interval_coverage_last30d"]),
                    percent(m["alarms"]["warned_a_day_ahead"]),
                    f"{m['alarms']['false_alarms_per_robot_month']:.2f}",
                ]
            )
        return table(head, rows)

    def conditions_models(self) -> str:
        fleets = self.data["conditions"]["prognosis"]
        names = [m["name"] for m in self.prognosis if m["stage"] != "baseline"]
        return table(
            ["Model", *(r["label"] for r in fleets.values())],
            [
                [NAME[n], *(f"{r['models'][n]['mae_last30d_h']:.1f}" for r in fleets.values())]
                for n in names
            ],
        )

    def anomalies(self) -> str:
        meta = next(m["meta"] for m in self.anomaly if m["stage"] == "champion")
        faulty, total = meta["test_fault_windows"], meta["test_windows"]
        rows = []
        for m in self.anomaly:
            t = m["metrics"]["test"]
            hit, wrong = t["recall"] * faulty, t["false_alarm_rate"] * (total - faulty)
            precision = hit / max(hit + wrong, 1e-9)
            f1 = 2 * precision * t["recall"] / max(precision + t["recall"], 1e-9)
            rows.append(
                [
                    self.name(m),
                    f"{t['pr_auc']:.3f}",
                    f"{precision:.2f}",
                    f"{t['recall']:.2f}",
                    f"{f1:.2f}",
                    percent(t["false_alarm_rate"], 2),
                ]
            )
        return table(["Method", "PR-AUC", "Precision", "Recall", "F1", "False alarm rate"], rows)

    def faults(self) -> str:
        best = next(m for m in self.anomaly if m["stage"] == "champion")
        seen = best["metrics"]["test"]["recall_by_fault"]
        new = self.data["conditions"]["anomaly"]["with_unseen_fault"]["recall_by_fault"]
        return table(
            ["Fault", "Faulty hours found"],
            [
                [
                    f"{f.label} (never seen in development)" if f.held_out else f.label,
                    percent(new.get(k) if f.held_out else seen.get(k)),
                ]
                for k, f in FAULTS.items()
            ],
        )

    def speed(self) -> str:
        head = [
            "Model",
            "Median (ms)",
            "95th percentile (ms)",
            "Windows per second",
            "Memory (MB)",
            "File (MB)",
        ]
        models = self.data["speed"]["models"]
        return table(
            head,
            [
                [
                    NAME[k],
                    f"{s['latency_ms_p50']:.2f}",
                    f"{s['latency_ms_p95']:.2f}",
                    f"{s['windows_per_second']:,.0f}",
                    f"{s['memory_mb']:.0f}",
                    f"{s['file_mb']:.1f}",
                ]
                for k, s in sorted(models.items(), key=lambda kv: kv[1]["latency_ms_p50"])
            ],
        )

    def explanations(self) -> str:
        e = self.data["explanations"]
        rows = [
            ["Explained windows", str(e["windows"])],
            [
                "Largest gap between the shares and the prediction",
                f"{e['largest_additivity_error_h']:.3f} h",
            ],
            [
                "Life returned by restoring the top input",
                f"{e['life_returned_by_top_input_h']:.0f} h",
            ],
            [
                "Life returned by restoring another input",
                f"{e['life_returned_by_another_input_h']:.0f} h",
            ],
            ["Time for one explanation", f"{1000 * e['seconds_per_explanation']:.0f} ms"],
        ]
        if (v := e["rank_agreement_with_integrated_gradients"]) is not None:
            rows.append(["Rank correlation with integrated gradients", f"{v:.2f}"])
        return table(["Check", "Result"], rows)

    def drivers(self) -> str:
        rows = []
        for k, d in self.data["explanations"]["mean_share"].items():
            top = sorted(d.items(), key=lambda kv: -kv[1])[:3]
            rows.append([LABEL[k], ", ".join(f"{LABEL[n]} {percent(v, 0)}" for n, v in top)])
        return table(["Component", "Largest average shares"], rows)

    def policies(self) -> str:
        head = ["Policy", "Rule", "Failures", "Parts", "Planned stops", "Availability", "Cost"]
        rows = []
        for p in self.data["policies"]["policies"]:
            rule = {
                "corrective": lambda _: "Wait for the failure",
                "preventive": lambda p: f"At {percent(p['age_share'], 0)} of the typical life",
                "predictive": lambda p: (
                    f"Under {p['life_h']} h of predicted life, or {percent(p['risk'], 0)} risk"
                ),
            }[p["policy"]](p)
            rows.append(
                [
                    POLICY[p["policy"]],
                    rule,
                    *(f"{p[k]:.1f}" for k in ("failures", "parts", "planned_visits")),
                    percent(p["availability"], 2),
                    f"€{p['cost']:,.0f} ± {p['cost_spread']:,.0f}",
                ]
            )
        return table(head, rows)

    def data_facts(self) -> str:
        d = self.dataset
        return table(
            ["Property", "Value"],
            [
                ["Robots", str(d["spec"]["robots"])],
                ["Operating hours per robot", f"{d['spec']['hours']:,}"],
                ["Robot hours", f"{d['robot_hours']:,}"],
                ["Part failures", f"{d['failures']:,}"],
                ["Readings missing", percent(d["missing_share"], 2)],
                ["Hours with a fault", percent(d["faulty_hours"], 2)],
                ["Hours with a broken sensor", percent(d["broken_sensor_hours"], 2)],
                ["Labels cut short by an early replacement", percent(d["censored_share"])],
                [
                    "Robots whose parts are replaced by age",
                    percent(d["spec"]["config"]["preventive_share"], 0),
                ],
                ["Seed", str(d["spec"]["seed"])],
                ["SHA-256", f"`{d['sha256']}`"],
            ],
        )

    def channels(self) -> str:
        part = {ch: c.label for c in COMPONENTS for ch in c.channels}
        return table(
            ["Channel", "Meaning", "Unit", "Physical range", "Component"],
            [
                [
                    f"`{c.key}`",
                    c.label,
                    c.unit,
                    f"{c.low:g} to {c.high:g}",
                    part.get(c.key, "Operation"),
                ]
                for c in CHANNELS
            ],
        )


def main() -> None:
    tables, stale = Tables(), []
    for file in [ROOT / "README.md", *sorted((ROOT / "docs").glob("**/*.md"))]:
        old = file.read_text()
        new = BLOCK.sub(
            lambda m: m[1] + getattr(tables, m[2].replace("-", "_"))() + m[3],
            old,
        )
        if new != old:
            stale.append(str(file.relative_to(ROOT)))
            if "--check" not in sys.argv:
                file.write_text(new)
    if stale and "--check" in sys.argv:
        raise SystemExit(f"out of date, run `make docs`: {', '.join(stale)}")
    print("updated" if stale else "up to date", *stale)


if __name__ == "__main__":
    main()
