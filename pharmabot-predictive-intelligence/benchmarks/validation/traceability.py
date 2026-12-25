"""Does every number that release 2.0.0 published lead back to a raw result?

    python benchmarks/validation/traceability.py

Tables are written by report.py from JSON files, so they are checked as a whole. Sentences were
typed by hand, so each one with a measurement is listed here with the raw numbers it rests on.
Sentences that describe settings (28 days, port 8080) are not measurements and are left out.
Reads the documents and results of the baseline commit, not of this branch.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

import numpy as np
from common import BASELINE, RESULTS, ROOT, environment, save

TREE = ROOT / "machine-learning/build/baseline" / ROOT.name
MODELS = json.loads((TREE / "machine-learning/artifacts/registry.json").read_text())["models"]
BUNDLE = json.loads((TREE / "machine-learning/artifacts/evaluation.json").read_text())


def raw(name: str) -> dict:
    return json.loads((TREE / f"benchmarks/results/{name}.json").read_text())


def by_time(service: str, key: str, start: float, end: float) -> list[float]:
    rows = [r for r in raw("kubernetes-1500-robots")["samples"] if start <= r["t"] <= end]
    values = [r[service][key] if service else r[key] for r in rows]
    return [min(values), float(np.median(values)), max(values)]


def first(service: str, replicas: int) -> float:
    rows = raw("kubernetes-1500-robots")["samples"]
    return next(r["t"] for r in rows if r[service]["replicas"] >= replicas)


def test_metric(name: str, *path: str) -> float:
    value = next(m for m in MODELS if m["name"] == name)["metrics"]["test"]
    for p in path:
        value = value[p]
    return value


def tests_reported() -> list[int]:
    text = (TREE / "docs/reports/test-report.md").read_text()
    return [int(n) for n in re.findall(r"\| (\d+) passed \|", text)]


def audit(*path: str) -> float:
    value = json.loads((RESULTS / "v2/version-1-audit.json").read_text())["models"]["hybrid"]
    for p in path:
        value = value[p]
    return value


def claims() -> list[tuple[str, str, object, str]]:
    """Document, sentence, what the raw files say, verdict."""
    ok, no = "agrees", "no raw data in the repository"
    training = sum(m["meta"].get("train_seconds", 0) for m in MODELS) / 60
    counted = [m for m in MODELS if m["task"] == "prognosis"]
    names = ("dataset", "speed", "explanations", "policies", "conditions")
    return [
        ("performance.md", "one replica, 60 to 76 s: 1,380 to 1,500 samples scored per second",
         by_time("inference", "rate", 60, 76), ok),
        ("performance.md", "one replica, 60 to 76 s: delay 5 to 7 s",
         by_time("inference", "lag", 60, 76), ok),
        ("performance.md", "one replica, 60 to 76 s: fleet request 5 to 10 ms",
         by_time("", "fleet_ms", 60, 76), ok),
        ("performance.md", "four replicas, 111 to 303 s: 1,350 to 1,590 samples scored per second",
         by_time("inference", "rate", 111, 303), ok),
        ("performance.md", "four replicas, 111 to 303 s: delay typically 2 s, up to 9 s",
         by_time("inference", "lag", 111, 303), ok),
        ("performance.md", "four replicas, 111 to 303 s: fleet request 5 to 42 ms",
         by_time("", "fleet_ms", 111, 303), ok),
        ("performance.md", "about 1,500 messages stored per second",
         by_time("ingest", "rate", 60, 303), ok),
        ("performance.md", "three replicas after 86 s, four after 101 s",
         [first("inference", 3), first("inference", 4)], ok),
        ("performance.md", "a delay of about 490 s in the first 10 seconds",
         by_time("inference", "lag", 5, 10), ok),
        ("test-report.md", "105 unit tests, 7 in Docker Compose and 11 of the interface passed",
         tests_reported(), ok),
        ("test-report.md", "inference went from 1 to 4 replicas and ingest from 1 to 2",
         [by_time(s, "replicas", 0, 303) for s in ("inference", "ingest")], ok),
        ("test-report.md", "no sideways scrolling at 1440 and 390 px, no page errors",
         None, no),
        ("benchmark-report.md", "11 methods and 2 averages of them for remaining life",
         [sum("members" not in m["meta"] for m in counted),
          sum("members" in m["meta"] for m in counted)], ok),
        ("benchmark-report.md", "each network trained three times: mean and spread",
         "only the mean and the spread were kept, not the single runs", no),
        ("benchmark-report.md", "speed: one window at a time",
         "true for the two time columns; windows per second were measured with 256 windows a "
         "call, which the page does not say", "misleading"),
        ("benchmark-report.md", "a single GRU is ten times faster",
         BUNDLE["speed"]["models"]["hybrid"]["latency_ms_p50"]
         / BUNDLE["speed"]["models"]["gru"]["latency_ms_p50"], ok),
        ("prognosis-model.md", "battery ranges hold less often than 80%",
         test_metric("hybrid", "per_component_coverage_last30d", "battery"), ok),
        ("white-paper.md, case-study.md", "version 1: 82.8% overall, 65.1% in the last 30 days",
         [audit("coverage_all"), audit("coverage_last30d")], ok),
        ("white-paper.md", "integrated gradients rank the inputs in nearly the same order",
         BUNDLE["explanations"]["rank_agreement_with_integrated_gradients"], ok),
        ("Makefile", "retraining takes about 45 minutes on 4 cores",
         f"{training:.0f} processor minutes for the networks with seed 0 alone", "plausible"),
        ("evaluation.json", "the bundle holds the same numbers as the raw files",
         [BUNDLE[n] == (raw(n) if n != "dataset" else
                        json.loads((TREE / "machine-learning/artifacts/dataset.json").read_text()))
          if n != "policies" else
          BUNDLE[n] == {k: v for k, v in raw(n).items() if k != "tuning"} for n in names], ok),
    ]  # fmt: skip


def main() -> None:
    command = [sys.executable, "benchmarks/report.py", "--check"]
    check = subprocess.run(command, cwd=TREE, capture_output=True, text=True)  # noqa: S603
    documents = [TREE / "README.md", *sorted((TREE / "docs").glob("**/*.md"))]
    tables = {str(d.relative_to(TREE)): re.findall(r"<!-- table:([a-z-]+) -->", d.read_text())
              for d in documents}  # fmt: skip
    tables = {k: v for k, v in tables.items() if v}
    rows = [dict(zip(("document", "claim", "raw", "verdict"), c, strict=True)) for c in claims()]
    save("v2/traceability", {
        "baseline": BASELINE, "environment": environment(),
        "tables_match_their_files": check.returncode == 0, "tables": tables, "sentences": rows,
    })  # fmt: skip
    print("tables:", sum(map(len, tables.values())), "match their files:", check.returncode == 0)
    for r in rows:
        print(f"{r['verdict']:30} {r['document']}: {r['claim']} | {r['raw']}")


if __name__ == "__main__":
    main()
