"""Where the time of a prediction goes: batching, warm-up, threads, callers and input data.

    python benchmarks/validation/latency.py                   the version 2 models
    python benchmarks/validation/latency.py --out NAME a b    these files from machine-learning/

Every model and thread count gets a fresh process. Nothing else should run on the machine; the
load average before the start is written into the result. Other tenants of the same host still
slow it down at times, up to twofold, so everything is measured in several rounds and the fastest
one counts. The slowest is kept to show the difference.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from common import ARTIFACTS, ROOT, environment, save

BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
THREADS = (1, 2, 4)
ROUNDS = 4
SECONDS = 0.4  # spent on every measurement point in every round


def times(call, seconds: float = SECONDS, least: int = 10) -> np.ndarray:
    out, end = [], time.perf_counter() + seconds
    while len(out) < least or time.perf_counter() < end:
        t = time.perf_counter()
        call()
        out.append(time.perf_counter() - t)
    return 1000 * np.array(out)


def digest(ms: np.ndarray, batch: int) -> dict:
    return {
        "calls": len(ms),
        "ms_p50": float(np.median(ms)),
        "ms_p95": float(np.quantile(ms, 0.95)),
        "ms_mean": float(ms.mean()),
        "windows_per_second": float(1000 * batch / ms.mean()),
    }


def callers(session: ort.InferenceSession, x: np.ndarray, n: int) -> float:
    """Windows per second when n threads share one session."""
    end = time.perf_counter() + SECONDS

    def work(_: int) -> int:
        done = 0
        while time.perf_counter() < end:
            session.run(None, {"window": x})
            done += len(x)
        return done

    t = time.perf_counter()
    with ThreadPoolExecutor(n) as pool:
        total = sum(pool.map(work, range(n)))
    return total / (time.perf_counter() - t)


def one(file: Path, threads: int, windows: Path) -> dict:
    real = np.load(windows)
    rng = np.random.default_rng(0)
    noise = rng.normal(size=real.shape).astype(np.float32)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    t = time.perf_counter()
    s = ort.InferenceSession(file, opt, providers=["CPUExecutionProvider"])
    out: dict = {"load_ms": 1000 * (time.perf_counter() - t)}

    def measure(x: np.ndarray, sizes: tuple[int, ...]) -> dict:
        rounds: dict[int, list[dict]] = {b: [] for b in sizes}
        for _ in range(ROUNDS):
            for b in sizes:
                ms = times(lambda part=x[:b]: s.run(None, {"window": part}))
                rounds[b].append(digest(ms, b))
        return {
            str(b): min(r, key=lambda d: d["ms_p50"])
            | {"slowest_round_ms_p50": max(d["ms_p50"] for d in r)}
            for b, r in rounds.items()
        }

    # the first calls of a new session, one window each, before anything has warmed up
    cold = []
    for _ in range(50):
        t = time.perf_counter()
        s.run(None, {"window": real[:1]})
        cold.append(1000 * (time.perf_counter() - t))
    out["first_calls_ms"] = [round(v, 4) for v in cold[:10]]
    out["calls_until_within_10_percent"] = int(
        next(i for i, v in enumerate(cold) if v <= 1.1 * np.median(cold[25:]))
    )
    out["real_windows"] = measure(real, BATCHES)
    out["random_windows"] = measure(noise, (1, 256))
    # time of a call = cost of calling + cost per window
    b = np.array(BATCHES, float)
    ms = np.array([out["real_windows"][str(n)]["ms_p50"] for n in BATCHES])
    slope, fixed = np.polyfit(b, ms, 1, w=1 / ms)
    out["fit"] = {"ms_per_call": float(fixed), "ms_per_window": float(slope)}
    if threads == 1:
        out["callers"] = {
            f"{n} callers, batch {k}": max(callers(s, real[:k], n) for _ in range(ROUNDS))
            for n in (1, 2, 4)
            for k in (1, 64)
        }
    return out


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--one"]:
        print(json.dumps(one(Path(args[1]), int(args[2]), Path(args[3]))))
        return
    models = ("gru", "gbm", "ensemble", "hybrid")
    name, files = "v2/latency", [ARTIFACTS / f"{m}.onnx" for m in models]
    if args[:1] == ["--out"]:
        name, files = args[1], [ROOT / "machine-learning" / f for f in args[2:]]
    from fleets import CACHE, DEVELOPMENT, Fleet

    f = Fleet(DEVELOPMENT["dev_new_robots"])
    pick = np.sort(np.random.default_rng(0).permutation(len(f.split.hour))[:256])
    windows = CACHE / "latency-windows.npy"
    from pharmabot_ml import dataset as ds

    np.save(windows, ds.gather(f.x, ds.Split(f.split.robot[pick], f.split.hour[pick])))
    load = os.getloadavg()
    out: dict = {}
    for file in files:
        out[file.stem] = {}
        for threads in THREADS:
            command = [sys.executable, __file__, "--one", str(file), str(threads), str(windows)]
            done = subprocess.run(command, capture_output=True, text=True, check=True)  # noqa: S603
            r = out[file.stem][f"{threads} threads"] = json.loads(done.stdout)
            single, batch, fit = r["real_windows"]["1"], r["real_windows"]["256"], r["fit"]
            print(f"{file.stem:10} {threads} threads  batch 1 {single['ms_p50']:.3f} ms  "
                  f"batch 256 {batch['windows_per_second']:,.0f}/s  "
                  f"call {fit['ms_per_call']:.3f} ms + {fit['ms_per_window']:.4f} ms per window",
                  flush=True)  # fmt: skip
    save(name, {"environment": environment(), "load_average_before": load,
                "rounds": ROUNDS, "seconds_per_round": SECONDS, "models": out})  # fmt: skip


if __name__ == "__main__":
    main()
