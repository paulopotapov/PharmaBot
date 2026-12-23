"""Runs the platform's own load test and records what the services report about themselves.

    python benchmarks/load_test.py --robots 1000 --seconds 180 --out benchmarks/results/k8s.json

Needs a running stack; the operator password is read from OPERATOR_PASSWORD or infrastructure/.env.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def operator_password() -> str:
    if value := os.environ.get("OPERATOR_PASSWORD"):
        return value
    for line in (ROOT / "infrastructure/.env").read_text().splitlines():
        if line.startswith("OPERATOR_PASSWORD="):
            return line.split("=", 1)[1]
    raise SystemExit("no operator password found")


def sign_in(client: httpx.Client) -> dict[str, str]:
    r = client.post("/api/session", json={"password": operator_password()})
    r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['token']}"}


def sample(client: httpx.Client, t0: float) -> dict:
    d = client.get("/api/infrastructure").json()
    t = time.perf_counter()
    client.get("/api/fleet").raise_for_status()
    latency = time.perf_counter() - t
    out: dict = {
        "t": round(time.time() - t0),
        "fleet_ms": round(1000 * latency, 1),
        "load_robots": d["database"]["load_robots"],
    }
    for name in ("ingest", "inference", "api"):
        group = [r for r in d["replicas"] if r["service"] == name]
        out[name] = {
            "replicas": len(group),
            "rate": round(sum(r["rate"] for r in group), 1),
            "cpu_pct": round(sum(r["cpu_pct"] for r in group), 1),
            "lag": round(max((r["lag"] for r in group), default=0), 2),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--robots", type=int, default=1000)
    p.add_argument("--seconds", type=int, default=180)
    p.add_argument("--after", type=int, default=90, help="keep sampling after the load ends")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    with httpx.Client(base_url=a.url, timeout=15) as client:
        headers = sign_in(client)
        client.post(
            "/api/load-test", headers=headers, json={"robots": a.robots, "seconds": a.seconds}
        ).raise_for_status()
        t0, samples = time.time(), []
        while time.time() - t0 < a.seconds + a.after:
            samples.append(sample(client, t0))
            s = samples[-1]
            print(
                f"{s['t']:4d}s  ingest {s['ingest']['rate']:7.0f}/s x{s['ingest']['replicas']}  "
                f"inference {s['inference']['rate']:7.0f}/s x{s['inference']['replicas']} "
                f"delay {s['inference']['lag']:5.1f}s  fleet {s['fleet_ms']:.0f} ms",
                flush=True,
            )
            time.sleep(5)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps({"robots": a.robots, "seconds": a.seconds, "samples": samples}, indent=1)
        )


if __name__ == "__main__":
    main()
