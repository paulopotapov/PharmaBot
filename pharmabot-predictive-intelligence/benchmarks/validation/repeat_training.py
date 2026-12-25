"""Does training from scratch give the shipped champion again?

    make train                                                     # in another checkout
    python benchmarks/validation/repeat_training.py OTHER/machine-learning/build

The two files are never equal byte for byte, because the exporter writes down in which folder and
on which line the source code was. Everything that shapes an answer has to be equal.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from common import ARTIFACTS, bare, environment, save, sha256

MODEL = "mixture"


def main() -> None:
    build = Path(sys.argv[1]) / f"prognosis-{MODEL}"
    again = json.loads(build.with_suffix(".json").read_text())
    models = json.loads((ARTIFACTS / "registry.json").read_text())["models"]
    shipped = next(m for m in models if m["name"] == f"{MODEL}_varied")
    files = build.with_suffix(".onnx"), ARTIFACTS / shipped["file"]
    (graph, weights), (old_graph, old_weights) = map(bare, files)
    same = {
        "graph": graph == old_graph,
        "network weights and trees": weights.keys() == old_weights.keys()
        and all(np.array_equal(w, old_weights[k]) for k, w in weights.items()),
        "metrics": again["metrics"] == shipped["metrics"],
    } | {k: again["meta"][k] == v for k, v in shipped["meta"].items() if k != "final_evaluation"}
    for what, equal in same.items():
        print(f"{what:28}", "identical" if equal else "DIFFERENT")
    save("final/repeat-training", {
        "environment": environment(), "simulated": True, "model": shipped["name"],
        "everything_identical": all(same.values()), "identical": same,
        "bytes_identical": sha256(files[0]) == sha256(files[1]),
    })  # fmt: skip


if __name__ == "__main__":
    main()
