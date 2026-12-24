"""Records a running platform into frontend/public/recording.json for the static demo build.

While recording it acts as an operator (work orders, faults, a training job, a load test), so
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


class Operator:
    """Looks after the fleet through the same API as the interface does."""

    def __init__(self, client: httpx.Client):
        self.client = client
        self.head = sign_in(client)

    def get(self, path: str):
        r = self.client.get(f"/api{path}")
        r.raise_for_status()
        return r.json()

    def send(self, path: str, body: dict | None = None, method: str = "POST") -> dict:
        r = self.client.request(method, f"/api{path}", headers=self.head, json=body)
        r.raise_for_status()
        return r.json() if r.content else {}

    def healthiest(self) -> str:
        return max(
            (min((c["rul_h"] for c in r["components"].values()), default=0), r["id"])
            for r in self.get("/fleet")["robots"]
            if r["in_service"]
        )[1]

    def fault(self, name: str) -> None:
        robot = self.healthiest()
        self.send(f"/robots/{robot}/commands", {"type": "fault", "fault": name})

    def service(self) -> None:
        """Orders the most urgent parts, restocks, and starts one repair at a time."""
        robots = self.get("/fleet")["robots"]
        waiting = [o for o in self.get("/work-orders") if o["done_at"] is None]
        known = {(o["robot_id"], o["component"]) for o in waiting}
        urgent = sorted(
            (c["rul_h"], r["id"], k)
            for r in robots
            for k, c in r["components"].items()
            if c["risk"] >= 0.3 and (r["id"], k) not in known
        )
        for _, robot, component in urgent[:1]:
            waiting.append(self.send("/work-orders", {"robot_id": robot, "component": component}))
        for p in self.get("/spare-parts"):
            if p["stock"] < p["reorder_at"]:
                body = {"stock": p["reorder_at"] + 1, "reorder_at": p["reorder_at"]}
                self.send(f"/spare-parts/{p['component']}", body, "PUT")
        busy = {r["id"] for r in robots if not r["in_service"]}
        ready = [o for o in waiting if o["status"] == "open" and o["robot_id"] not in busy]
        if ready and len(busy) < 2:
            first = min(ready, key=lambda o: (o["priority"], o["id"]))
            self.send(f"/work-orders/{first['id']}/start")

    def office(self) -> dict:
        """Everything the interface asks for besides live data."""
        robots = self.get("/fleet")["robots"]
        return {
            "at": round(time.time() * 1000),
            "explanations": [
                e for r in robots for e in self.get(f"/robots/{r['id']}/explanations")
            ],
            "quality": self.get("/quality?minutes=30"),
            "orders": self.get("/work-orders?limit=40"),
            "parts": self.get("/spare-parts"),
            "plan": self.get(f"/maintenance/plan?min_on_duty={max(0, len(robots) - 2)}"),
            "drift": self.get("/drift"),
            "shares": {
                r["id"]: {k: round(c["data_share"], 2) for k, c in r["components"].items()}
                for r in robots
            },
        }


def record(op: Operator, seconds: int, load: int) -> tuple[list[dict], list[dict]]:
    script = [
        (20, lambda: op.send("/training", {"model": "gru", "robots": 60, "epochs": 6})),
        (60, lambda: op.fault("battery_cell")),
        (240, lambda: op.send("/load-test", {"robots": load, "seconds": 180})),
        (330, lambda: op.fault("wheel_impact")),
        (600, lambda: op.fault("fan_obstruction")),
    ]
    frames, office, t0, k = [], [], time.time(), 0
    while (now := time.time() - t0) < seconds:
        while script and now >= script[0][0]:
            script.pop(0)[1]()
        frames.append({"at": round(time.time() * 1000), "data": op.get("/infrastructure")})
        if k % 2 == 0:
            op.service()
        if k % 3 == 0:
            office.append(op.office())
        k += 1
        time.sleep(max(0.0, 10 * k - (time.time() - t0)))
    return frames, office


def number(v: float | None, digits: int = 2) -> float | None:
    return None if v is None else round(v, digits)


def export(conn: psycopg.Connection, op: Operator, frames: list, office: list) -> dict:
    """All robots on one time grid. A robot that was offline keeps its gap."""
    cols = ", ".join(CHANNEL_KEYS)
    robots = [
        r[0] for r in conn.execute("SELECT id FROM robots WHERE NOT is_load ORDER BY id").fetchall()
    ]
    # begin where every part has its first estimate
    begin = conn.execute(
        "SELECT max(first) FROM (SELECT min(time) AS first FROM predictions "
        "WHERE robot_id = ANY(%s) GROUP BY robot_id, component) q",
        (robots,),
    ).fetchone()[0]
    times = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT time FROM telemetry WHERE robot_id = ANY(%s) AND time >= %s "
            "ORDER BY time",
            (robots, begin),
        ).fetchall()
    ]
    where = {t: i for i, t in enumerate(times)}
    n, tracks = len(times), {}
    for robot in robots:
        hour, running, ages = [0] * n, [True] * n, [[0] * len(COMPONENT_KEYS)] * n
        channels: dict[str, list] = {k: [None] * n for k in CHANNEL_KEYS}
        last = -1
        for t, h, on, age, *v in conn.execute(
            f"SELECT time, hour, in_service, age_h, {cols} FROM telemetry "
            "WHERE robot_id = %s AND time >= %s ORDER BY time",
            (robot, begin),
        ):
            i = where[t]
            for gap in range(last + 1, i):  # offline: the clock runs on, the readings are missing
                hour[gap], running[gap], ages[gap] = h - (i - gap), on, [round(a) for a in age]
            hour[i], running[i], ages[i], last = h, on, [round(a) for a in age], i
            for k, x in zip(CHANNEL_KEYS, v, strict=True):
                channels[k][i] = number(x)
        for gap in range(last + 1, n):
            hour[gap], running[gap], ages[gap] = hour[last] + gap - last, running[last], ages[last]
        score: list = [None] * n
        channel: list = [None] * n
        for t, s, c in conn.execute(
            "SELECT time, score, channel FROM anomalies WHERE robot_id = %s AND time >= %s",
            (robot, begin),
        ):
            score[where[t]], channel[where[t]] = round(s, 2), c
        parts = {c: [[None] * 5 for _ in times] for c in COMPONENT_KEYS}
        for t, comp, *v in conn.execute(
            "SELECT time, component, rul_h, rul_low_h, rul_high_h, risk FROM predictions "
            "WHERE robot_id = %s AND time >= %s",
            (robot, begin),
        ):
            parts[comp][where[t]][:4] = [round(x) for x in v[:3]] + [round(v[3], 3)]
        for t, damage in conn.execute(
            "SELECT time, damage FROM sim_truth WHERE robot_id = %s AND time >= %s", (robot, begin)
        ):
            if t in where:
                for comp, d in zip(COMPONENT_KEYS, damage, strict=True):
                    parts[comp][where[t]][4] = round(d, 3)
        # an estimate older than the grid would be needed for a gap at the very start
        for comp in COMPONENT_KEYS:
            if parts[comp][0][0] is None:
                known = next(p for p in parts[comp] if p[0] is not None)
                parts[comp][0][:4] = known[:4]
        tracks[robot] = {
            "hour": hour, "in_service": running, "age_h": ages, "channels": channels,
            "score": score, "channel": channel, "components": parts,
        }  # fmt: skip
    return {
        "start": round(times[0].timestamp() * 1000),
        "step": (times[-1] - times[0]).total_seconds() / (n - 1),
        "samples": n,
        "spec": op.get("/spec") | {"mlflow_url": None},
        "robots": tracks,
        "alerts": op.get("/alerts?limit=500"),
        "events": op.get("/events?limit=500"),
        "models": op.get("/models"),
        "training": op.get("/training"),
        "infrastructure": frames,
        "office": office,
        "evaluation": op.get("/evaluation"),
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
        op = Operator(client)
        frames, office = record(op, a.seconds, a.load)
        with psycopg.connect(a.db) as conn:
            data = export(conn, op, frames, office)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":"), default=str))
    print(f"{data['samples']} samples, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
