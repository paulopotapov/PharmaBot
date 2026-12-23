"""HTTP API used by the interface."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import paho.mqtt.client as mqtt
import psycopg
from fastapi import FastAPI, HTTPException, Path, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse
from pharmabot_sim.spec import (
    CHANNEL_KEYS,
    CHANNELS,
    COMPONENT_KEYS,
    COMPONENTS,
    FAULT_KEYS,
    FAULTS,
)
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field, model_validator

from .cluster import autoscalers
from .heartbeat import Heartbeat
from .levels import wear_level
from .security import Operator, login
from .settings import settings

REQUESTS = Counter("pharmabot_http_requests_total", "HTTP requests", ["method", "route", "status"])
LATENCY = Histogram("pharmabot_http_seconds", "HTTP latency", ["route"])
RobotPath = Annotated[str, Path(pattern=r"^[A-Z]{2,8}-\d{2,6}$")]


class State:
    pool: AsyncConnectionPool
    mqtt: mqtt.Client
    beat: Heartbeat
    changed: asyncio.Condition


S = State()


async def _listen() -> None:
    """Turns the database's `fleet` notification into a wake-up for every open stream."""
    while True:
        try:
            async with await psycopg.AsyncConnection.connect(
                settings().database_url, autocommit=True
            ) as conn:
                await conn.execute("LISTEN fleet")
                async for _ in conn.notifies():
                    async with S.changed:
                        S.changed.notify_all()
        except psycopg.Error:
            await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    cfg = settings()
    S.changed = asyncio.Condition()
    S.pool = AsyncConnectionPool(
        cfg.database_url,
        min_size=1,
        max_size=8,
        open=False,
        kwargs={"row_factory": dict_row, "autocommit": True},
    )
    await S.pool.open()
    S.mqtt = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if cfg.mqtt_username:
        S.mqtt.username_pw_set(cfg.mqtt_username, cfg.mqtt_password)
    S.mqtt.connect_async(cfg.mqtt_host, cfg.mqtt_port)
    S.mqtt.loop_start()
    S.beat = Heartbeat(cfg.database_url, "api")
    S.beat.start()
    listener = asyncio.create_task(_listen())
    yield
    listener.cancel()
    S.beat.stop()
    S.mqtt.disconnect()
    S.mqtt.loop_stop()
    await S.pool.close()


app = FastAPI(
    title="PharmaBot Predictive Intelligence",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)
app.add_middleware(GZipMiddleware, minimum_size=2000)
if settings().allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings().allowed_origins.split(","),
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )


@app.middleware("http")
async def observe(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    route = getattr(request.scope.get("route"), "path", "unmatched")
    REQUESTS.labels(request.method, route, response.status_code).inc()
    LATENCY.labels(route).observe(time.perf_counter() - t0)
    S.beat.processed += 1
    return response


async def fetch(sql: str, args: tuple = ()) -> list[dict]:
    async with S.pool.connection() as conn:
        return await (await conn.execute(sql, args)).fetchall()


# --- health ------------------------------------------------------------------------------------
@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz() -> dict:
    try:
        await asyncio.wait_for(fetch("SELECT 1"), 3)
    except Exception as e:
        raise HTTPException(503, "database unavailable") from e
    return {"status": "ready"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# --- reference data ----------------------------------------------------------------------------
@app.get("/api/spec")
async def spec() -> dict:
    return {
        "channels": [c.__dict__ for c in CHANNELS],
        "components": [c.__dict__ for c in COMPONENTS],
        "faults": [{"key": k, **v} for k, v in FAULTS.items()],
        "step_seconds": settings().step_seconds,
        "mlflow_url": settings().mlflow_public_url or None,
    }


# --- fleet -------------------------------------------------------------------------------------
async def fleet_snapshot() -> dict:
    robots = await fetch(
        "SELECT r.id, r.last_telemetry, t.hour, t.in_service, t.battery_soc, t.payload_kg, "
        "t.speed_mps, a.score AS anomaly_score, a.channel AS anomaly_channel "
        "FROM robots r "
        "JOIN LATERAL (SELECT * FROM telemetry t WHERE t.robot_id = r.id "
        "  ORDER BY time DESC LIMIT 1) t ON true "
        "LEFT JOIN LATERAL (SELECT score, channel FROM anomalies a WHERE a.robot_id = r.id "
        "  AND a.time > r.last_telemetry - INTERVAL '30 seconds' ORDER BY time DESC LIMIT 1) a "
        "  ON true WHERE NOT r.is_load ORDER BY r.id"
    )
    states = await fetch(
        "SELECT s.* FROM component_state s JOIN robots r ON r.id = s.robot_id WHERE NOT r.is_load"
    )
    by_robot: dict[str, dict] = {r["id"]: {} for r in robots}
    for s in states:
        s["level"] = wear_level(s["rul_h"], s["risk"])
        by_robot[s.pop("robot_id")][s.pop("component")] = s
    for r in robots:
        r["components"] = by_robot[r["id"]]
    alerts = await fetch(
        "SELECT * FROM alerts WHERE resolved_at IS NULL ORDER BY severity, opened_at DESC LIMIT 100"
    )
    return {"robots": robots, "alerts": alerts}


@app.get("/api/fleet")
async def fleet() -> dict:
    return await fleet_snapshot()


@app.get("/api/stream")
async def stream(request: Request) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        while not await request.is_disconnected():
            snapshot = await fleet_snapshot()
            yield f"data: {json.dumps(snapshot, default=str)}\n\n"
            await asyncio.sleep(1)  # at most one update per second
            try:
                async with S.changed:
                    await asyncio.wait_for(S.changed.wait(), 15)
            except TimeoutError:
                yield ": keep-alive\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Content-Encoding": "identity",
        },
    )


@app.get("/api/alerts")
async def alerts(limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[dict]:
    return await fetch("SELECT * FROM alerts ORDER BY opened_at DESC, id DESC LIMIT %s", (limit,))


@app.post("/api/alerts/{alert_id}/ack")
async def acknowledge(alert_id: int, _: Operator) -> dict:
    rows = await fetch(
        "UPDATE alerts SET acked_at = now() WHERE id = %s AND acked_at IS NULL "
        "RETURNING id, acked_at",
        (alert_id,),
    )
    if not rows:
        raise HTTPException(404, "No unacknowledged alert with this id")
    return rows[0]


@app.get("/api/events")
async def events(limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[dict]:
    return await fetch("SELECT * FROM events ORDER BY time DESC LIMIT %s", (limit,))


Minutes = Annotated[int, Query(ge=1, le=1440)]


@app.get("/api/robots/{robot_id}/telemetry")
async def telemetry(
    robot_id: RobotPath, minutes: Minutes = 10, format: Literal["json", "csv"] = "json"
) -> Response:
    """At most ~600 points per channel; longer ranges are averaged into time buckets."""
    if format == "csv":
        cols = ", ".join(CHANNEL_KEYS)
        rows = await fetch(
            f"SELECT time, hour, in_service, {cols} FROM telemetry WHERE robot_id = %s "
            "AND time > now() - make_interval(mins => %s) ORDER BY time",
            (robot_id, minutes),
        )
        out = io.StringIO()
        writer = csv.DictWriter(out, ["time", "hour", "in_service", *CHANNEL_KEYS])
        writer.writeheader()
        writer.writerows(rows)
        return Response(
            out.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{robot_id}-telemetry.csv"'},
        )
    bucket = max(settings().step_seconds, minutes * 60 / 600)
    cols = ", ".join(f"avg({k}) AS {k}" for k in CHANNEL_KEYS)
    rows = await fetch(
        f"SELECT time_bucket(make_interval(secs => %s), time) AS time, max(hour) AS hour, {cols} "
        "FROM telemetry WHERE robot_id = %s AND time > now() - make_interval(mins => %s) "
        "GROUP BY 1 ORDER BY 1",
        (bucket, robot_id, minutes),
    )
    anomaly = await fetch(
        "SELECT time_bucket(make_interval(secs => %s), time) AS time, max(score) AS score "
        "FROM anomalies WHERE robot_id = %s AND time > now() - make_interval(mins => %s) "
        "GROUP BY 1 ORDER BY 1",
        (bucket, robot_id, minutes),
    )
    body = {
        "time": [r["time"] for r in rows],
        "hour": [r["hour"] for r in rows],
        "channels": {k: [round(r[k], 3) for r in rows] for k in CHANNEL_KEYS},
        "anomaly": {
            "time": [r["time"] for r in anomaly],
            "score": [round(r["score"], 3) for r in anomaly],
        },
    }
    return Response(json.dumps(body, default=str), media_type="application/json")


@app.get("/api/robots/{robot_id}/predictions/{component}")
async def predictions(
    robot_id: RobotPath,
    component: Literal[COMPONENT_KEYS],  # type: ignore
    minutes: Minutes = 30,
) -> dict:
    """Predicted remaining life with its interval, and the simulator's hidden damage."""
    bucket = max(settings().step_seconds, minutes * 60 / 600)
    pred = await fetch(
        "SELECT time_bucket(make_interval(secs => %s), time) AS time, avg(rul_h) AS rul_h, "
        "avg(rul_low_h) AS low_h, avg(rul_high_h) AS high_h, avg(risk) AS risk "
        "FROM predictions WHERE robot_id = %s AND component = %s "
        "AND time > now() - make_interval(mins => %s) GROUP BY 1 ORDER BY 1",
        (bucket, robot_id, component, minutes),
    )
    truth = await fetch(
        "SELECT time_bucket(make_interval(secs => %s), time) AS time, avg(damage[%s]) AS damage "
        "FROM sim_truth WHERE robot_id = %s AND time > now() - make_interval(mins => %s) "
        "GROUP BY 1 ORDER BY 1",
        (bucket, COMPONENT_KEYS.index(component) + 1, robot_id, minutes),
    )
    return {"predictions": pred, "truth": truth}


# --- operator actions --------------------------------------------------------------------------
class Login(BaseModel):
    password: str = Field(max_length=200)


@app.post("/api/session")
async def session(body: Login, request: Request) -> dict:
    return {"token": login(body.password, request.client.host if request.client else "?")}


class Command(BaseModel):
    type: Literal["replace", "fault", "workload"]
    component: Literal[COMPONENT_KEYS] | None = None  # type: ignore[valid-type]
    fault: Literal[FAULT_KEYS] | None = None  # type: ignore[valid-type]
    hours: int = Field(24, ge=4, le=72)
    value: float = Field(1.0, ge=0.3, le=2.0)

    @model_validator(mode="after")
    def complete(self) -> Command:
        if self.type == "replace" and not self.component:
            raise ValueError("replace needs a component")
        if self.type == "fault" and not self.fault:
            raise ValueError("fault needs a fault name")
        return self


def publish(topic: str, payload: dict) -> None:
    if not S.mqtt.is_connected():
        raise HTTPException(503, "Message broker unavailable, nothing was sent")
    S.mqtt.publish(topic, json.dumps(payload), qos=1)


@app.post("/api/robots/{robot_id}/commands", status_code=202)
async def command(robot_id: RobotPath, body: Command, _: Operator) -> dict:
    if not await fetch("SELECT 1 FROM robots WHERE id = %s AND NOT is_load", (robot_id,)):
        raise HTTPException(404, "Unknown robot")
    publish(f"pharmabot/v1/{robot_id}/cmd", body.model_dump(exclude_none=True))
    return {"sent": True}


# --- models ------------------------------------------------------------------------------------
@app.get("/api/models")
async def models() -> list[dict]:
    return await fetch(
        "SELECT id, task, name, stage, metrics, curve, mlflow_run_id, created_at, "
        "meta - 'normaliser' AS meta FROM model_versions ORDER BY task, id"
    )


@app.post("/api/models/{model_id}/promote")
async def promote(model_id: int, _: Operator) -> dict:
    """Make a model the champion. Inference replicas pick it up within a few seconds."""
    async with S.pool.connection() as conn, conn.transaction():
        # lock the task's rows so that two promotions cannot interleave
        row = await (
            await conn.execute(
                "SELECT task, meta->'gate'->>'passed' AS passed FROM model_versions "
                "WHERE id = %s AND onnx IS NOT NULL",
                (model_id,),
            )
        ).fetchone()
        if not row:
            raise HTTPException(404, "No deployable model with this id")
        if row["passed"] == "false":
            raise HTTPException(409, "This model did worse than the champion and stays out")
        await conn.execute(
            "SELECT 1 FROM model_versions WHERE task = %s FOR UPDATE", (row["task"],)
        )
        await conn.execute(
            "UPDATE model_versions SET stage = 'archived' WHERE task = %s AND stage = 'champion'",
            (row["task"],),
        )
        await conn.execute(
            "UPDATE model_versions SET stage = 'champion' WHERE id = %s", (model_id,)
        )
    return {"champion": model_id}


class TrainingRequest(BaseModel):
    model: Literal["lstm", "lstm_physics", "transformer", "autoencoder"]
    robots: int = Field(60, ge=20, le=400)
    epochs: int = Field(6, ge=1, le=40)
    learning_rate: float = Field(2e-3, ge=1e-5, le=1e-1)
    seed: int = Field(0, ge=0, le=10_000)


@app.get("/api/training")
async def training() -> list[dict]:
    return await fetch("SELECT * FROM training_jobs ORDER BY id DESC LIMIT 20")


@app.post("/api/training", status_code=202)
async def start_training(body: TrainingRequest, _: Operator) -> dict:
    waiting = await fetch(
        "SELECT count(*) AS n FROM training_jobs WHERE status IN ('queued', 'running')"
    )
    if waiting[0]["n"] >= 5:
        raise HTTPException(429, "Five training jobs are already waiting")
    return (
        await fetch(
            "INSERT INTO training_jobs (config) VALUES (%s) RETURNING id",
            (Jsonb(body.model_dump()),),
        )
    )[0]


# --- infrastructure ----------------------------------------------------------------------------
@app.get("/api/infrastructure")
async def infrastructure() -> dict:
    replicas = await fetch(
        "SELECT DISTINCT ON (service, instance) * FROM service_samples "
        "WHERE time > now() - INTERVAL '20 seconds' ORDER BY service, instance, time DESC"
    )
    history = await fetch(
        "SELECT time, service, count(*) AS replicas, sum(rate) AS rate, sum(cpu_pct) AS cpu_pct, "
        "max(lag) AS lag FROM (SELECT time_bucket(INTERVAL '10 seconds', time) AS time, service, "
        "  instance, avg(rate) AS rate, avg(cpu_pct) AS cpu_pct, max(lag) AS lag "
        "  FROM service_samples WHERE time > now() - INTERVAL '15 minutes' GROUP BY 1, 2, 3) s "
        "GROUP BY 1, 2 ORDER BY 1"
    )
    db = (
        await fetch(
            "SELECT approximate_row_count('telemetry') AS telemetry_rows, "
            "hypertable_size('telemetry') AS telemetry_bytes, "
            "pg_database_size(current_database()) AS database_bytes, "
            "(SELECT count(*) FROM timescaledb_information.chunks "
            "WHERE hypertable_name = 'telemetry') "
            "  AS chunks, "
            "(SELECT count(*) FROM timescaledb_information.chunks "
            "WHERE hypertable_name = 'telemetry' "
            "  AND is_compressed) AS compressed_chunks, "
            "(SELECT count(*) FROM robots WHERE is_load "
            "  AND last_telemetry > now() - INTERVAL '5 seconds') AS load_robots"
        )
    )[0]
    return {
        "replicas": replicas,
        "history": history,
        "database": db,
        "broker_connected": S.mqtt.is_connected(),
        "autoscalers": await autoscalers(),
    }


class LoadTest(BaseModel):
    robots: int = Field(300, ge=10, le=2000)
    seconds: int = Field(120, ge=10, le=900)


@app.post("/api/load-test", status_code=202)
async def load_test(body: LoadTest, _: Operator) -> dict:
    publish("pharmabot/v1/fleet/cmd", {"type": "load", **body.model_dump()})
    return {"sent": True}
