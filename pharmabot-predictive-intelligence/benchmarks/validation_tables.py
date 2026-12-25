"""Tables of docs/validation/, written by report.py from benchmarks/results/validation/."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import cache
from pathlib import Path

from markdown_tables import model_name, percent, table
from pharmabot_sim.spec import COMPONENTS

RESULTS = Path(__file__).resolve().parent / "results/validation"
PART = {c.key: c.label for c in COMPONENTS}
FLEETS = {
    "new_robots": "New robots",
    "later": "Months later",
    "heavy_use": "35% more work",
    "hot_site": "8 °C warmer",
    "bad_sensors": "Sensor trouble",
    "beyond_training": "70% more work, 13 °C warmer",
}
SHIFTS = ("later", "heavy_use", "hot_site", "bad_sensors")  # judged by the gate
RANGES = {"0-72h": "0 to 72 h", "72-168h": "72 to 168 h", "168-336h": "168 to 336 h",
          "336-720h": "336 to 720 h"}  # fmt: skip
PERCENTILES = ("p05", "p25", "p50", "p75", "p90", "p95", "p99")
# Metrics with a better direction: name, sign of a change for the worse, format. The raw false
# alarms of one component count an eighth of the robot's time, see assessment.Scored.
DIRECTION = {
    "mae_last30d_h": ("Error, last 30 days", 1, lambda v: f"{v:.1f} h"),
    "overestimate_rate": ("More than 48 h too optimistic", 1, percent),
    "long_forecast_rate": ("Final 72 h, told more than 168 h", 1, percent),
    "width_last30d_h": ("Width of the range", 1, lambda v: f"{v:.0f} h"),
    "interval_score_last30d_h": ("Interval score, last 30 days", 1, lambda v: f"{v:.0f} h"),
    "interval_score_all_h": ("Interval score, all parts", 1, lambda v: f"{v:.0f} h"),
    "risk_pr_auc": ("PR-AUC", -1, lambda v: f"{v:.3f}"),
    "warned_a_day_ahead": ("Warned a day ahead", -1, percent),
    "false_alarms_per_robot_month": ("False alarms per robot and month", 1, lambda v: f"{v:.3f}"),
}
OLD = {
    "version_2": "Version 2 as shipped",
    "version 2 as shipped": "Version 2 as shipped",
    "hybrid_new_table": "Version 2, recalibrated",
}


@cache
def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def hours(v: float, digits: int = 1) -> str:
    return "n/a" if v is None else f"{v:+.{digits}f}"


def share(v: float) -> str:
    return percent(v, 0)


def between(ends: list[float], show: Callable[[float], str] = hours) -> str:
    return f"{show(ends[0])} to {show(ends[1])}"


def model(name: str) -> str:
    return OLD.get(name) or model_name(name)


class Verification:
    """Task A: was release 2.0.0 what it said it was?"""

    def verify_steps(self) -> str:
        rows = []
        for step, what in {
            "dataset": "Dataset, simulated again",
            "rescore": "Shipped files, scored again on the test robots",
            "retrained": "All 14 methods, trained from the start",
            "conditions": "Nine files on the five shifted fleets",
            "policies": "One simulated year under three maintenance policies",
        }.items():
            d = load(f"v2/{step}")
            parts = [r for row in d["rows"].values() for r in (row, *row.values())
                     if isinstance(r, dict) and "numbers_compared" in r]  # fmt: skip
            worst = [max(r[u]["largest_difference"] for r in parts) for u in ("hours", "shares")]
            rows.append([what, f"{d['numbers_compared']:,}", *(f"{v:.1g}" for v in worst),
                         "yes" if d["reproduced"] else "**no**"])  # fmt: skip
        return table(
            ["Repeated", "Numbers compared", "Largest gap in hours", "Largest gap elsewhere",
             "Same as published"], rows
        )  # fmt: skip

    def verify_onnx(self) -> str:
        rows, against = [], {
            "native_vs_shipped": "the framework that trained it",
            "average_of_shipped_members_vs_shipped": "its members, averaged by hand",
        }  # fmt: skip
        for name, r in load("v2/native")["rows"].items():
            for key, what in against.items():
                if key in r:
                    life, risk = r[key]["rul_h"], r[key]["risk"]
                    rows.append([name, what, f"{life['max']:.4f}", f"{life['mean']:.6f}",
                                 f"{risk['max']:.1e}"])  # fmt: skip
        return table(["ONNX file", "Compared with", "Largest gap (h)", "Average gap (h)",
                      "Largest gap in risk"], rows)  # fmt: skip

    def verify_speed(self) -> str:
        rows = []
        for name, r in load("v2/latency")["models"].items():
            one = r["1 threads"]
            single, batch = one["real_windows"]["1"], one["real_windows"]["256"]
            rows.append([
                name, f"{single['ms_p50']:.3f}", f"{1000 / single['ms_p50']:,.0f}",
                f"{batch['windows_per_second']:,.0f}", f"{one['fit']['ms_per_call']:.3f}",
                f"{one['fit']['ms_per_window']:.4f}",
            ])  # fmt: skip
        return table(["Model", "One window (ms)", "Per second, 1 window a call",
                      "Per second, 256 windows a call", "Cost of a call (ms)",
                      "Cost of a window (ms)"], rows)  # fmt: skip

    def verify_reuse(self) -> str:
        return table(["Trainings tried", "Gain on the reused 40 robots (h)", "Real gain (h)"], [
            [f"{r['attempts']:,}", hours(r["fixed_fleet_shows_h"], 2), hours(r["really_h"], 2)]
            for r in load("v2/holdout-reuse")["rows"]
        ])  # fmt: skip

    def verify_sentences(self) -> str:
        return table(["Document", "Sentence", "Raw data"], [
            [r["document"], r["claim"], r["verdict"]] for r in load("v2/traceability")["sentences"]
        ])  # fmt: skip

    def verify_hashes(self) -> str:
        return table(["File", "Bytes", "SHA-256"], [
            [f"`{k}`", f"{v['bytes']:,}", f"`{v['sha256']}`"]
            for k, v in load("v2/hashes")["files"].items()
        ])  # fmt: skip


def covered(row: dict) -> str:
    parts = row["per_component"]["coverage_last30d"].values()
    return f"{share(row['coverage_last30d'])} ({share(min(parts))} to {share(max(parts))})"


def shifted_bias(fleets: dict) -> list[str]:
    return [hours(r["bias_final72h_h"]) for k, r in fleets.items() if k != "dev_new_robots"]


class Development:
    """Tasks B to E on the development robots, before anything was frozen."""

    def dev_corrections(self) -> str:
        rows = [r for r in load("development/point")["rows"] if r["model"] == "hybrid"]
        return table(
            ["Correction of the version 2 hybrid", "MAE (h)", "Bias under 72 h (h)",
             "Over 48 h too optimistic", "Told under 72 h: bias (h)", *list(FLEETS.values())[1:5]],
            [[r["correction"], f"{a['mae_last30d_h']:.1f}", hours(a["bias_final72h_h"]),
              percent(a["overestimate_rate"]), hours(a["bias_when_told_under_72h_h"], 0),
              *shifted_bias(r["fleets"])]
             for r in rows for a in [r["fleets"]["dev_new_robots"]]],
        )  # fmt: skip

    def dev_losses(self) -> str:
        seen: dict = {}
        for r in load("development/point")["rows"]:
            seen.setdefault(r["model"], {})[r["correction"]] = r["fleets"]
        rows = []
        for name, r in seen.items():
            if name == "hybrid":
                continue
            a, b = (r[k]["dev_new_robots"] for k in ("as trained", "life table"))
            heavy = r["life table"]["dev_heavy_use"]["bias_final72h_h"]
            rows.append([f"`{name}`", f"{a['mae_last30d_h']:.1f}", hours(a["bias_final72h_h"]),
                         percent(a["overestimate_rate"]), f"{b['mae_last30d_h']:.1f}",
                         hours(b["bias_final72h_h"]), percent(b["overestimate_rate"]),
                         hours(heavy)])  # fmt: skip
        return table(["Model", "MAE (h)", "Bias under 72 h (h)", "Over 48 h too optimistic",
                      "Corrected: MAE (h)", "Bias (h)", "Over 48 h",
                      "Bias with 35% more work (h)"], rows)  # fmt: skip

    @property
    def chosen(self) -> str:
        return load("development/models")["choice"]["chosen"]

    def dev_thresholds(self) -> str:
        rules = load(f"development/thresholds-{self.chosen}")["rules"]
        return table(["Act when", "Failures caught a day ahead", "Median lead (h)",
                      "False alarms per robot and month", "Caught without the correction"], [
            [f"{r['rule']} {r['limit']:g}" + (" h" if r["limit"] > 1 else ""),
             percent(r["warned_a_day_ahead"]), f"{r['median_lead_h']:.0f}",
             f"{r['false_alarms_per_robot_month']:.3f}", percent(raw["warned_a_day_ahead"])]
            for raw, r in zip(rules["raw"], rules["corrected"], strict=True)
        ])  # fmt: skip

    def dev_ages(self) -> str:
        models = load("development/ages")["models"]
        titles = {
            "hybrid": "Version 2, recalibrated",
            "trained on new parts only": "New model, had it seen new parts only",
            "trained on older robots too": "**New model**, half of the varied robots older",
            "calibrated on older robots too": "The same, calibrated on older robots too",
            "with a table for old parts": "The same, with a table for parts over 5,000 h",
        }
        *_, oldest = bands = next(iter(models.values()))["ages_h"]
        head = [f"{int(a):,} to {int(b):,} h" for a, b in (k.split("-") for k in bands)]
        rows = []
        for n, m in models.items():
            new = m["new_robots"]
            rows.append([
                titles[n], *(hours(r["bias_final72h_h"]) for r in m["ages_h"].values()),
                share(m["ages_h"][oldest]["warned_a_day_ahead"]),
                between([f(new["coverage_last30d"].values()) for f in (min, max)], share),
                hours(max(new["bias_final72h_h"].values(), key=abs)),
            ])  # fmt: skip
        rows.append(["Windows", *(f"{r['windows']:,}" for r in bands.values()), "", "", ""])
        return table(["Bias in the final 72 h, by age of the part (h)", *head,
                      "Oldest parts: failures announced a day ahead",
                      "New robots: range holds, weakest and strongest component",
                      "New robots: worst bias of a component (h)"], rows)  # fmt: skip

    def dev_ranges(self) -> str:
        return self.ranges(self.chosen)

    def dev_ranges_before(self) -> str:
        return self.ranges("hybrid")

    def ranges(self, name: str) -> str:
        rows = []
        for method, fleets in load(f"development/ranges-{name}")["methods"].items():
            a, b = fleets["dev_new_robots"], fleets["dev_heavy_use"]
            rows.append([method, covered(a), share(a["coverage_0-72h"]),
                         share(a["coverage_336-720h"]), f"{a['width_last30d_h']:.0f}",
                         f"{a['interval_score_last30d_h']:.0f}",
                         f"{a['interval_score_all_h']:.0f}", covered(b)])  # fmt: skip
        return table(["Ranges", "Holds (weakest to strongest component)", "In the final 72 h",
                      "With 336 to 720 h left", "Width (h)", "Interval score, last 30 days (h)",
                      "Interval score, all parts (h)", "Holds with 35% more work"],
                     rows)  # fmt: skip

    def dev_models(self) -> str:
        rows = []
        for name, m in load("development/models")["models"].items():
            a, b = m["fleets"]["dev_new_robots"], m["fleets"]["dev_heavy_use"]
            gap = a.get("against_hybrid", {}).get("mae_last30d_h")
            rows.append([model(name), str(len(m["members"])), f"{a['mae_last30d_h']:.1f}",
                         between(gap["interval"]) if gap else "", f"{a['risk_pr_auc']:.3f}",
                         hours(a["bias_final72h_h"]), covered(a), f"{b['mae_last30d_h']:.1f}",
                         hours(b["bias_final72h_h"]), covered(b)])  # fmt: skip
        return table(["Candidate", "Models inside", "MAE (h)", "Against the hybrid (h, 95%)",
                      "PR-AUC", "Bias under 72 h (h)", "Range holds", "35% more work: MAE (h)",
                      "Bias (h)", "Range holds"], rows)  # fmt: skip

    def dev_costs(self) -> str:
        return table(["Candidate", "One window (ms)", "95th percentile (ms)", "Windows per second",
                      "Memory (MB)", "File (MB)", "Gates failed"], [
            [model(name), f"{c['latency_ms_p50']:.2f}", f"{c['latency_ms_p95']:.2f}",
             f"{c['windows_per_second']:,.0f}", f"{c['memory_mb']:.0f}", f"{c['file_mb']:.1f}",
             ", ".join(dict.fromkeys(k["gate"] for k in m["gate"]["checks"] if not k["passed"]))
             or "none"]
            for name, m in load("development/models")["models"].items() if (c := m.get("cost"))
        ])  # fmt: skip

    def dev_choice(self) -> str:
        choice = load("development/models")["choice"]
        rows = []
        for name, r in choice["eligible"].items():
            title = f"**{model(name)}**" if name == choice["chosen"] else model(name)
            gap = "" if name == choice["most_accurate"] else between(r["interval"])
            rows.append([title, f"{r['mae_last30d_h']:.1f}", gap,
                         "yes" if r["equivalent"] else "no",
                         f"{r['latency_ms_p50']:.2f}"])  # fmt: skip
        return table(["Passes every gate", "MAE (h)", "Behind the most accurate (h, 95%)",
                      "As good", "One window (ms)"], rows)  # fmt: skip

    def gate_power(self) -> str:
        models = load("development/gate-power")["models"]
        sizes = next(iter(models.values()))
        return table(["Robots, and in each shifted fleet", *map(model, models)], [
            [size, *(share(m[size]["passes"]) for m in models.values())] for size in sizes
        ])  # fmt: skip


class Final:
    """The evaluation that ran once, on robots nobody could know before the freeze."""

    @property
    def result(self) -> dict:
        return load("final/results")

    def new(self, name: str) -> dict:
        return self.result["models"][name]["fleets"]["new_robots"]

    def pair(self) -> tuple[dict, dict]:
        return self.new(self.result["reference"]), self.new(self.result["candidate"])

    def final_targets(self) -> str:
        """The numbers behind the gates, worst case first."""
        r, rows = self.result, []
        g = json.loads((RESULTS.parents[1] / "validation/protocol.json").read_text())["gates"]
        checks = self.result["models"][r["candidate"]]["gate"]["checks"]
        models = [r["models"][r[k]] for k in ("reference", "candidate")]
        news = [m["fleets"]["new_robots"] for m in models]
        others = [[f for k, f in m["fleets"].items() if k in SHIFTS] for m in models]

        def largest(values: list[float]) -> str:
            return hours(max(values, key=abs))

        def add(what: str, limit: str, values: list[str], gate: str) -> None:
            mine = [c["passed"] for c in checks if c["gate"] == gate]
            rows.append([what, limit, *values, "yes" if all(mine) else "**no**"])

        cover, near, found = g["component_coverage"], g["near_failure_bias"], g["detection"]
        holds = [n["per_component"]["coverage_last30d"].values() for n in news]
        add("80% range holds, weakest and strongest component",
            f"{share(cover['low'])} to {share(cover['high'])}",
            [between([min(h), max(h)], percent) for h in holds], "component coverage")  # fmt: skip
        add("Bias in the final 72 h", f"{near['fleet_h']:g} h either way",
            [hours(n["bias_final72h_h"]) for n in news], "near-failure bias")  # fmt: skip
        add("The same, worst component", f"{near['component_h']:g} h either way",
            [largest(n["per_component"]["bias_final72h_h"].values()) for n in news],
            "near-failure bias")  # fmt: skip
        add("Failure within 7 days, PR-AUC", f"at most {found['pr_auc_loss']:g} less",
            [f"{n['risk_pr_auc']:.3f}" for n in news], "failure detection")  # fmt: skip
        add("Failures announced a day ahead", f"at most {percent(found['warned_loss'], 0)} less",
            [percent(n["warned_a_day_ahead"]) for n in news], "failure detection")  # fmt: skip
        add("False alarms per robot and month", f"{found['false_alarms']:g}",
            [f"{n['false_alarms_per_robot_month']:.2f}" for n in news],
            "failure detection")  # fmt: skip
        add("Width of the range", f"{g['interval']['width_h']} h",
            [f"{n['width_last30d_h']:.0f}" for n in news], "interval width")  # fmt: skip
        add("Four changed fleets: range holds, worst and best",
            f"{share(g['shift']['coverage_low'])} to {share(g['shift']['coverage_high'])}",
            [between([f(x["coverage_last30d"] for x in o) for f in (min, max)], percent)
             for o in others], "distribution shift")  # fmt: skip
        add("Four changed fleets: largest bias", f"{g['shift']['bias_h']} h either way",
            [largest([x["bias_final72h_h"] for x in o]) for o in others],
            "distribution shift")  # fmt: skip
        return table(["What", "Limit", "Version 2", "New model", "Gate passed"], rows)

    def final_fleets(self) -> str:
        return table(["Fleet", "Robots", "Seed", "SHA-256 of the data"], [
            [f["label"], str(f["robots"]), f"`{f['seed']}`", f"`{f['sha256']}`"]
            for f in self.result["fleets"].values()
        ])  # fmt: skip

    def by_part(self, metric: str, show: Callable[[float], str]) -> list[list[str]]:
        rows = []
        for c, label in (PART | {None: "**All**"}).items():
            row = [label]
            for r in self.pair():
                point = r["per_component"][metric][c] if c else r[metric]
                ends = r["confidence_95"][f"{metric}/{c}" if c else metric]
                row += [show(point), between(ends, show)]
            rows.append(row)
        return rows

    def final_bias(self) -> str:
        old, new = self.pair()
        rows = self.by_part("bias_final72h_h", hours)
        for row, c in zip(rows, [*PART, None], strict=True):
            row += [percent(r["per_component"]["overestimate_rate"][c] if c
                            else r["overestimate_rate"]) for r in (old, new)]  # fmt: skip
        return table(["Component", "Version 2: bias (h)", "95% interval", "New model: bias (h)",
                      "95% interval", "Over 48 h too optimistic: version 2", "New model"],
                     rows)  # fmt: skip

    def final_percentiles(self) -> str:
        rows = []
        for title, r in zip(("Version 2", "New model"), self.pair(), strict=True):
            for c, p in r["error_percentiles_final72h"].items():
                part = PART.get(c, "all components").lower()
                rows.append([f"{title}, {part}", f"{p['windows']:,}",
                             *(hours(p[q], 0) for q in PERCENTILES)])  # fmt: skip
        return table(["Error in the final 72 h (h)", "Windows",
                      *(f"{int(q[1:])}%" for q in PERCENTILES)], rows)  # fmt: skip

    def final_coverage(self) -> str:
        old, new = self.pair()
        rows = self.by_part("coverage_last30d", percent)
        lives = [*new["failures"].values(), sum(new["failures"].values())]
        for row, n, c in zip(rows, lives, [*PART, None], strict=True):
            row.insert(1, f"{n:,}")
            row += [f"{r['per_component']['width_last30d_h'][c] if c else r['width_last30d_h']:.0f}"
                    for r in (old, new)]  # fmt: skip
        return table(["Component", "Failures", "Version 2 holds", "95% interval",
                      "New model holds", "95% interval", "Width (h): version 2", "New model"],
                     rows)  # fmt: skip

    def final_ranges(self) -> str:
        old, new = self.pair()
        rows = []
        for k, label in RANGES.items():
            row = [label]
            for r in (old, new):
                ends = r["confidence_95"][f"coverage_{k}"]
                row += [percent(r[f"coverage_{k}"]), between(ends, percent),
                        f"{r[f'width_{k}_h']:.0f}", hours(r[f"bias_{k}_h"])]  # fmt: skip
            rows.append(row)
        head = ["holds", "95% interval", "width (h)", "bias (h)"]
        return table(["True life left", *(f"Version 2: {h}" for h in head),
                      *(f"New model: {h}" for h in head)], rows)  # fmt: skip

    def final_components(self) -> str:
        """The new model alone, for its card."""
        r, rows = self.new(self.result["candidate"]), []
        for c, label in (PART | {None: "**All**"}).items():
            lives = r["failures"][c] if c else sum(r["failures"].values())
            row = [label, f"{lives:,}"]
            for metric, show in (
                ("mae_last30d_h", lambda v: f"{v:.1f}"),
                ("bias_final72h_h", hours),
                ("coverage_last30d", percent),
            ):
                point = r["per_component"][metric][c] if c else r[metric]
                ends = r["confidence_95"][f"{metric}/{c}" if c else metric]
                row += [show(point), between(ends, show)]
            rows.append(row)
        return table(["Component", "Failures", "MAE, last 30 days (h)", "95% interval",
                      "Bias under 72 h (h)", "95% interval", "80% range holds", "95% interval"],
                     rows)  # fmt: skip

    def final_conditions(self) -> str:
        """The new model alone on every fleet, for its card."""
        fleets, rows = self.result["models"][self.result["candidate"]]["fleets"], []
        for k, label in FLEETS.items():
            f = fleets[k]
            rows.append([label, f"{f['mae_last30d_h']:.1f}", hours(f["bias_final72h_h"]),
                         covered(f), f"{f['risk_pr_auc']:.3f}", percent(f["warned_a_day_ahead"]),
                         f"{f['false_alarms_per_robot_month']:.2f}"])  # fmt: skip
        return table(["Fleet", "MAE, last 30 days (h)", "Bias under 72 h (h)",
                      "80% range holds (weakest to strongest component)", "PR-AUC",
                      "Warned a day ahead", "False alarms per robot and month"], rows)  # fmt: skip

    def final_shift(self) -> str:
        r, rows = self.result, []
        for k, label in FLEETS.items():
            for title, name in (("version 2", r["reference"]), ("new model", r["candidate"])):
                f = r["models"][name]["fleets"][k]
                rows.append([f"{label}: {title}", f"{f['mae_last30d_h']:.1f}",
                             hours(f["bias_final72h_h"]), covered(f), f"{f['width_last30d_h']:.0f}",
                             f"{f['interval_score_all_h']:.0f}", f"{f['risk_pr_auc']:.3f}",
                             percent(f["warned_a_day_ahead"]),
                             f"{f['false_alarms_per_robot_month']:.2f}"])  # fmt: skip
        return table(["Fleet and model", "MAE (h)", "Bias under 72 h (h)", "Range holds",
                      "Width (h)", "Interval score (h)", "PR-AUC", "Warned a day ahead",
                      "False alarms per robot and month"], rows)  # fmt: skip

    def final_shift_components(self) -> str:
        """The new model on the changed fleets, component by component."""
        fleets, rows = self.result["models"][self.result["candidate"]]["fleets"], []
        changed = [k for k in FLEETS if k != "new_robots"]
        for c in (*PART, None):
            row = [PART[c] if c else "**All**"]
            for k in changed:
                f = fleets[k]["per_component"] if c else fleets[k]
                holds, bias = (f[m][c] if c else f[m] for m in
                               ("coverage_last30d", "bias_final72h_h"))  # fmt: skip
                row.append(f"{share(holds)}, {hours(bias)}")
            rows.append(row)
        return table(["Component", *(FLEETS[k] for k in changed)], rows)

    def final_regressions(self) -> str:
        """All that the new model does worse than version 2, wherever the 95% interval is clear."""
        r, rows = self.result, []
        was, now = (r["models"][r[k]]["fleets"] for k in ("reference", "candidate"))
        for fleet, label in FLEETS.items():
            for metric, (what, worse, show) in DIRECTION.items():
                for c in (None, *PART):
                    gap = now[fleet]["against_champion"].get(f"{metric}/{c}" if c else metric)
                    if not gap or not gap["meaningful"] or gap["difference"] * worse < 0:
                        continue
                    unit = len(PART) if c and metric == "false_alarms_per_robot_month" else 1
                    before, after = (
                        show((f["per_component"][metric][c] if c else f[metric]) / unit)
                        for f in (was[fleet], now[fleet])
                    )
                    low, high = (show(v / unit) for v in gap["interval"])
                    rows.append([label, what, PART[c] if c else "All", before, after,
                                 f"{low} to {high}"])  # fmt: skip
        return table(["Fleet", "What", "Component", "Version 2", "New model",
                      "Worse by (95%)"], rows)  # fmt: skip

    def final_models(self) -> str:
        rows = []
        for name, m in self.result["models"].items():
            a, cost = m["fleets"]["new_robots"], m["resources"]
            gap = a["against_candidate"]["mae_last30d_h"]["interval"]
            mine = name == self.result["candidate"]
            rows.append([f"**{model(name)}**" if mine else model(name),
                         f"{a['mae_last30d_h']:.1f}", "" if mine else between(gap),
                         f"{a['risk_pr_auc']:.3f}",
                         hours(a["bias_final72h_h"]), covered(a),
                         f"{cost['latency_ms_p50']:.2f}", f"{cost['windows_per_second']:,.0f}",
                         f"{cost['memory_mb']:.0f}", f"{cost['file_mb']:.1f}",
                         "yes" if m["gate"]["passed"] else "no"])  # fmt: skip
        return table(["Model", "MAE (h)", "Against the new model (h, 95%)", "PR-AUC",
                      "Bias under 72 h (h)", "Range holds", "One window (ms)",
                      "Windows per second", "Memory (MB)", "File (MB)", "Passes every gate"],
                     rows)  # fmt: skip

    def final_gates(self) -> str:
        models = self.result["models"]
        judged = models[self.result["candidate"]]["gate"]["checks"]
        gates = list(dict.fromkeys(c["gate"] for c in judged))
        rows = []
        for name, m in models.items():
            row = [model(name)]
            for g in gates:
                checks = [c["passed"] for c in m["gate"]["checks"] if c["gate"] == g]
                fails = checks.count(False)
                row.append(f"{fails} of {len(checks)} fail" if fails else "pass")
            rows.append(row)
        return table(["Model", *(g.capitalize() for g in gates)], rows)
