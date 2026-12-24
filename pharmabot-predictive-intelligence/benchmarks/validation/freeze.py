"""Writes protocol.json: which models are judged, on which robots and by which rules.

    python benchmarks/validation/freeze.py CHAMPION OTHER ...

Runs once, after every choice was made on the development fleets. The seeds of the final fleets
come from the SHA-256 of this file (see final.py), so nobody can know them while anything can
still be changed. Commit and push the file before running final.py.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict

from common import ROOT, environment, sha256
from fleets import conditions, fleet
from pharmabot_ml.dataset import SHIFTED
from pharmabot_ml.registry import identity
from pharmabot_mlops.gate import limits
from served import served

PROTOCOL = ROOT / "benchmarks/validation/protocol.json"
REFERENCE = "version_2"
ROBOTS, SHIFTED_ROBOTS = 1000, 400
# the training robots work at most half as much again as usual, on sites up to 32 °C
BEYOND = fleet("final_beyond_training", SHIFTED_ROBOTS, 5000, 0, workload_scale=1.7, site_temp_c=35)


def main() -> None:
    champion, *others = sys.argv[1:]
    if PROTOCOL.exists():
        raise SystemExit("protocol.json is written once and exists already")
    fleets = {}
    normal = conditions("final", ROBOTS, SHIFTED_ROBOTS, [0] * 5)
    for name, spec in (normal | {BEYOND.name: BEYOND}).items():
        key = name.removeprefix("final_")
        label = SHIFTED[key][0] if key in SHIFTED else "70% more work, site 13 °C warmer"
        fleets[key] = {"label": label, "gated": key in SHIFTED} | {
            k: v for k, v in asdict(spec).items() if k not in ("name", "seed")
        }
    plan = {
        "about": "Final evaluation of PPI-1100 and PPI-1200. Every robot is simulated.",
        "environment": environment(),
        "candidate": champion,
        "reference": REFERENCE,
        "models": {n: identity(*served(n)) for n in (REFERENCE, champion, *others)},
        "gates": limits()["prognosis"],
        "stride_h": 24,
        "resamples": 2000,
        "seed": "first 8 bytes of SHA-256(SHA-256 of this file in hex + ':' + name of the fleet)",
        "fleets": fleets,
    }
    PROTOCOL.write_text(json.dumps(plan, indent=1) + "\n")
    print("SHA-256 of the protocol:", sha256(PROTOCOL))


if __name__ == "__main__":
    main()
