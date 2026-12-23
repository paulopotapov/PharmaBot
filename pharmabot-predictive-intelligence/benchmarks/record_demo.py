"""Records a running platform into frontend/public/recording.json for the static demo build.

While recording it acts as an operator (faults, a replacement, a training job, a load test), so
the demo shows how the platform reacts. All values come from the database and the API.

    python benchmarks/record_demo.py --url http://localhost:8080 --db postgresql://... --seconds 900
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import httpx
import psycopg
from load_test import ROOT, sign_in
from pharmabot_sim.spec import CHANNEL_KEYS, COMPONENT_KEYS

OUT = ROOT / "frontend/public/recording.json"


def worst(client: httpx.Client) -> tuple[str, str]:
    """The component closest to failure in a robot that is running."""
    options = [
        (c["rul_h"], r["id"], k)
        for r in client.get("/api/fleet").json()["robots"]
        if r["in_service"]
        for k, c in r["components"].items()
    ]
    return min(options)[1:]


def healthiest(client: httpx.Client) -> str:
    robots = client.get("/api/fleet").json()["robots"]
    return max(
        (min((c["rul_h"] for c in r["components"].values()), default=0), r["id"])
        for r in robots
        if r["in_service"]
    )[1]


def record(client: httpx.Client, seconds: int, load: int) -> list[dict]:
    head = sign_in(client)

    def send(path: str, body: dict) -> None:
        client.post(path, headers=head, json=body).raise_for_status()

    def replace_worst() -> None:
        robot, component = worst(client)
        send(f"/api/robots/{robot}/commands", {"type": "replace", "component": component})

    def fault(name: str) -> None:
        send(f"/api/robots/{healthiest(client)}/commands", {"type": "fault", "fault": name})

    script = [
        (30, lambda: send("/api/training", {"model": "lstm_physics", "robots": 60, "epochs": 8})),
        (60, lambda: fault("battery_cell")),
        (100, replace_worst),
        (150, lambda: send("/api/load-test", {"robots": load, "seconds": 180})),
        (420, lambda: fault("wheel_impact")),
        (470, replace_worst),
    ]
    frames, t0 = [], time.time()
    while time.time() - t0 < seconds:
        while script and time.time() - t0 >= script[0][0]:
            script.pop(0)[1]()
        frames.append(
            {"at": round(time.time() * 1000), "data": client.get("/api/infrastructure").json()}
        )
        time.sleep(10)
    return frames


def export(conn: psycopg.Connection, client: httpx.Client, frames: list[dict]) -> dict:
    cols = ", ".join(CHANNEL_KEYS)
    tracks, times = {}, []
    for (robot,) in conn.execute("SELECT id FROM robots WHERE NOT is_load ORDER BY id").fetchall():
        rows = conn.execute(
            f"SELECT time, hour, in_service, age_h, {cols} FROM telemetry "
            "WHERE robot_id = %s ORDER BY time",
            (robot,),
        ).fetchall()
        times = [r[0] for r in rows]
        where = {t: i for i, t in enumerate(times)}
        score: list = [None] * len(rows)
        channel: list = [None] * len(rows)
        for t, s, c in conn.execute(
            "SELECT time, score, channel FROM anomalies WHERE robot_id = %s", (robot,)
        ):
            score[where[t]], channel[where[t]] = round(s, 2), c
        parts = {c: [[None] * 5 for _ in rows] for c in COMPONENT_KEYS}
        for t, comp, *v in conn.execute(
            "SELECT time, component, rul_h, rul_low_h, rul_high_h, "
            "risk FROM predictions WHERE robot_id = %s",
            (robot,),
        ):
            parts[comp][where[t]][:4] = [round(x) for x in v[:3]] + [round(v[3], 3)]
        for t, damage in conn.execute(
            "SELECT time, damage FROM sim_truth WHERE robot_id = %s", (robot,)
        ):
            for comp, d in zip(COMPONENT_KEYS, damage, strict=True):
                parts[comp][where[t]][4] = round(d, 3)
        tracks[robot] = {
            "hour": [r[1] for r in rows],
            "in_service": [r[2] for r in rows],
            "age_h": [[round(a) for a in r[3]] for r in rows],
            "channels": {k: [round(r[4 + i], 2) for r in rows] for i, k in enumerate(CHANNEL_KEYS)},
            "score": score,
            "channel": channel,
            "components": parts,
        }
    get = lambda path: client.get(f"/api{path}").json()  # noqa: E731
    return {
        "start": round(times[0].timestamp() * 1000),
        "step": (times[-1] - times[0]).total_seconds() / (len(times) - 1),
        "samples": len(times),
        "spec": get("/spec") | {"mlflow_url": None},
        "robots": tracks,
        "alerts": get("/alerts?limit=500"),
        "events": get("/events?limit=500"),
        "models": get("/models"),
        "training": get("/training"),
        "infrastructure": frames,
        "recorded_at": datetime.now().date().isoformat(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--db", required=True)
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--load", type=int, default=1500)
    a = p.parse_args()
    with httpx.Client(base_url=a.url, timeout=30) as client:
        frames = record(client, a.seconds, a.load)
        with psycopg.connect(a.db) as conn:
            data = export(conn, client, frames)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":"), default=str))
    print(f"{data['samples']} samples, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
