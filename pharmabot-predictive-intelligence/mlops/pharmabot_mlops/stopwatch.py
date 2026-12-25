"""Time and memory of one ONNX file on one thread.

python -m pharmabot_mlops.stopwatch MODEL.onnx WINDOWS.npy
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROUNDS = 5


def resident_mb() -> float:
    """Memory held right now. Only Linux tells; elsewhere the peak so far stands in for it."""
    statm = Path("/proc/self/statm")
    if statm.exists():
        return int(statm.read_text().split()[1]) * resource.getpagesize() / 1e6
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def measure(file: Path, windows: np.ndarray) -> dict:
    """Latency is one window per call, throughput the whole batch per call. The two answer
    different questions and one cannot be computed from the other."""
    before = resident_mb()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(file, options, providers=["CPUExecutionProvider"])

    def times(x: np.ndarray, calls: int) -> np.ndarray:
        out = []
        for _ in range(calls + 20):  # the first calls warm up and do not count
            t = time.perf_counter()
            session.run(None, {"window": x})
            out.append(time.perf_counter() - t)
        return np.array(out[20:])

    def fastest(x: np.ndarray, calls: int) -> np.ndarray:
        """Others on the same host can only slow a call down, so the fastest of several rounds, a
        moment apart, comes closest to what the model itself needs."""
        rounds = []
        for _ in range(ROUNDS):
            rounds.append(times(x, calls))
            time.sleep(0.2)
        return min(rounds, key=np.median)

    single, batch = fastest(windows[:1], 100), fastest(windows, 20)
    return {
        "latency_ms_p50": 1000 * float(np.median(single)),
        "latency_ms_p95": 1000 * float(np.quantile(single, 0.95)),
        "windows_per_second": len(windows) / float(np.median(batch)),
        "batch": len(windows),
        "memory_mb": resident_mb() - before,  # the session keeps what it once needed
        "file_mb": file.stat().st_size / 1e6,
    }


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]), np.load(sys.argv[2]))))
