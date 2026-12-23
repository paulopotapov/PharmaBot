"""Every worker reports CPU, memory, throughput and backlog so the Infrastructure page shows
the real replicas, wherever they run."""

from __future__ import annotations

import os
import resource
import socket
import threading
import time

import psycopg

INSTANCE = socket.gethostname()


class Heartbeat(threading.Thread):
    def __init__(self, database_url: str, service: str, interval: float = 5.0):
        super().__init__(daemon=True)
        self.url, self.service, self.interval = database_url, service, interval
        self.processed = 0  # increased by the owner
        self.lag = 0.0  # seconds behind, set by the owner
        self._quit = threading.Event()

    def stop(self) -> None:
        self._quit.set()

    def run(self) -> None:
        last_n, last_t, last_cpu = 0, time.monotonic(), sum(os.times()[:2])
        while not self._quit.wait(self.interval):
            n, t, cpu = self.processed, time.monotonic(), sum(os.times()[:2])
            try:
                with psycopg.connect(self.url, autocommit=True, connect_timeout=5) as conn:
                    conn.execute(
                        "INSERT INTO service_samples (service, instance, cpu_pct, memory_mb, rate, "
                        "lag) VALUES (%s, %s, %s, %s, %s, %s)",
                        (
                            self.service,
                            INSTANCE,
                            100 * (cpu - last_cpu) / (t - last_t),
                            memory_mb(),
                            (n - last_n) / (t - last_t),
                            self.lag,
                        ),
                    )
            except psycopg.Error:
                continue  # the next beat reports again
            last_n, last_t, last_cpu = n, t, cpu


def memory_mb() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * resource.getpagesize() / 1e6
    except OSError:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
