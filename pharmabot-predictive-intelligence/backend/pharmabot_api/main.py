"""HTTP API used by the interface."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path as FilePath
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
from .explain import players
from .heartbeat import Heartbeat
from .levels import wear_level
from .maintenance import SHIFT_H, Candidate, Rules, plan
from .observability import start_tracing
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
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)
app.add_middleware(GZipMiddleware, minimum_size=2000)
if start_tracing("api"):
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,readyz,metrics,api/stream")
if settings().allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings().allowed_origins.split(","),
        allow_methods=["GET", "POST", "PUT"],
        allow_headers=["Authorization", "Content-Type"],
    )


@app.middleware("http")
async def observe(request: Request, call_next):
    t0, status = time.perf_counter(), 500  # what the client gets when the handler raises
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")
        REQUESTS.labels(request.method, route, status).inc()
        LATENCY.labels(route).observe(time.perf_counter() - t0)
        S.beat.processed += 1


async def fetch(sql: str, args: tuple = ()) -> list[dict]:
    async with S.pool.connection() as conn:
        return await (await conn.execute(sql, args)).fetchall()


async def audit(action: str, target: str | None = None, **detail: object) -> None:
    """Every operator action leaves a line that the interface cannot change."""
    async with S.pool.connection() as conn:
        await conn.execute(
            "INSERT INTO audit_log (action, target, detail) VALUES (%s, %s, %s)",
            (action, target, Jsonb(detail)),
        )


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
        "channels": [asdict(c) for c in CHANNELS],
        "components": [asdict(c) for c in COMPONENTS],
        "faults": [{"key": k, **asdict(v)} for k, v in FAULTS.items()],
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
    await audit("acknowledge alert", str(alert_id))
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
        "channels": {
            k: [None if r[k] is None else round(r[k], 3) for r in rows] for k in CHANNEL_KEYS
        },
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


@app.get("/api/robots/{robot_id}/timeline")
async def timeline(robot_id: RobotPath, minutes: Minutes = 30) -> dict:
    """State of every part over time, so that the twin can be moved back to an earlier hour."""
    bucket = max(settings().step_seconds, minutes * 60 / 240)
    rows = await fetch(
        "SELECT time_bucket(make_interval(secs => %s), time) AS time, component, "
        "avg(rul_h) AS rul_h, avg(risk) AS risk FROM predictions WHERE robot_id = %s "
        "AND time > now() - make_interval(mins => %s) GROUP BY 1, 2 ORDER BY 1",
        (bucket, robot_id, minutes),
    )
    use = await fetch(
        "SELECT time_bucket(make_interval(secs => %s), time) AS time, max(hour) AS hour, "
        "bool_and(in_service) AS in_service, avg(speed_mps) AS speed_mps, "
        "avg(battery_soc) AS battery_soc FROM telemetry WHERE robot_id = %s "
        "AND time > now() - make_interval(mins => %s) GROUP BY 1 ORDER BY 1",
        (bucket, robot_id, minutes),
    )
    at: dict[str, dict] = {}
    for row in rows:
        level = wear_level(row["rul_h"], row["risk"])
        part = {"rul_h": round(row["rul_h"], 1), "risk": round(row["risk"], 4), "level": level}
        at.setdefault(row["time"], {})[row["component"]] = part
    moments = [u | {"components": at.get(u["time"], {})} for u in use]
    done = await fetch(
        "SELECT * FROM events WHERE robot_id = %s ORDER BY time DESC LIMIT 100", (robot_id,)
    )
    return {"moments": moments, "events": done}


@app.get("/api/robots/{robot_id}/explanations")
async def explanations(robot_id: RobotPath) -> list[dict]:
    """Which readings took life away from the parts at risk. Associations, not causes."""
    rows = await fetch(
        "SELECT e.* FROM explanations e JOIN model_versions m ON m.id = e.model_id "
        "WHERE e.robot_id = %s AND m.stage = 'champion'",
        (robot_id,),
    )
    inspect = {c.key: c.inspect for c in COMPONENTS}
    label = {c.key: c.label for c in CHANNELS} | {
        "age": "Age of the part",
        "operation": "How the robot is used",
        "other": "Readings of other parts",
    }
    for r in rows:
        taken = {k: max(-v, 0) for k, v in r["parts"].items()}
        total = sum(taken.values()) or 1
        r["parts"] = [
            {"key": k, "label": label[k], "hours": round(r["parts"][k], 1), "share": v / total}
            for k, v in sorted(taken.items(), key=lambda kv: -kv[1])
            if k in players(r["component"])
        ]
        r["inspect"] = inspect[r["component"]]
    return rows


@app.get("/api/quality")
async def quality(minutes: Minutes = 30) -> list[dict]:
    """Per robot: hours received out of hours lived, and readings missing or refused."""
    present = " + ".join(f"count({k})" for k in CHANNEL_KEYS)
    lost = ", ".join(f"'{k}', count(*) - count({k})" for k in CHANNEL_KEYS)
    return await fetch(
        "SELECT t.robot_id, count(*) AS samples, max(hour) - min(hour) + 1 AS hours, "
        f"1 - ({present})::float / (count(*) * {len(CHANNEL_KEYS)}) AS missing_share, "
        "sum(cardinality(rejected)) AS impossible, "
        f"jsonb_build_object({lost}) AS missing FROM telemetry t "
        "JOIN robots r ON r.id = t.robot_id WHERE NOT r.is_load "
        "AND time > now() - make_interval(mins => %s) GROUP BY 1 ORDER BY 1",
        (minutes,),
    )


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
    await audit(body.type, robot_id, **body.model_dump(exclude_none=True, exclude={"type"}))
    return {"sent": True}


@app.get("/api/audit")
async def audit_log(_: Operator, limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[dict]:
    return await fetch("SELECT * FROM audit_log ORDER BY id DESC LIMIT %s", (limit,))


# --- maintenance -------------------------------------------------------------------------------
Component = Literal[COMPONENT_KEYS]  # type: ignore[valid-type]


@app.get("/api/work-orders")
async def work_orders(limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[dict]:
    return await fetch(
        "SELECT * FROM work_orders ORDER BY status IN ('done', 'cancelled'), "
        "CASE WHEN status IN ('open', 'started') THEN priority END, id DESC LIMIT %s",
        (limit,),
    )


class WorkOrder(BaseModel):
    robot_id: str = Field(pattern=r"^[A-Z]{2,8}-\d{2,6}$")
    component: Component
    kind: Literal["predictive", "preventive"] = "predictive"


@app.post("/api/work-orders", status_code=201)
async def create_order(body: WorkOrder, _: Operator) -> dict:
    state = await fetch(
        "SELECT s.* FROM component_state s JOIN robots r ON r.id = s.robot_id "
        "WHERE s.robot_id = %s AND s.component = %s AND NOT r.is_load",
        (body.robot_id, body.component),
    )
    if not state:
        raise HTTPException(404, "Unknown robot")
    rul, risk = state[0]["rul_h"], state[0]["risk"]
    priority = {"critical": 1, "warning": 2, None: 3}[wear_level(rul, risk)]
    rows = await fetch(
        "INSERT INTO work_orders (robot_id, component, kind, priority, reason) "
        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING *",
        (
            body.robot_id,
            body.component,
            body.kind,
            priority,
            f"About {rul:.0f} h of life left, {100 * risk:.0f}% risk within 7 days",
        ),
    )
    if not rows:
        raise HTTPException(409, "This part already has an open work order")
    await audit("create work order", body.robot_id, component=body.component)
    return rows[0]


@app.post("/api/work-orders/{order_id}/{step}")
async def move_order(order_id: int, step: Literal["start", "cancel"], _: Operator) -> dict:
    """Starting an order stops the robot and swaps the part. The robot's own replacement event
    closes the order, so an order is never "done" on paper only."""
    async with S.pool.connection() as conn, conn.transaction():
        order = await (
            await conn.execute(
                "SELECT o.*, p.stock FROM work_orders o JOIN spare_parts p USING (component) "
                "WHERE o.id = %s FOR UPDATE",
                (order_id,),
            )
        ).fetchone()
        if not order or order["status"] not in ("open", "started"):
            raise HTTPException(404, "No open work order with this id")
        if step == "start":
            if order["status"] == "started":
                raise HTTPException(409, "This work order has already started")
            if order["stock"] == 0:
                raise HTTPException(409, "No spare part in stock")
            publish(
                f"pharmabot/v1/{order['robot_id']}/cmd",
                {"type": "replace", "component": order["component"]},
            )
            sql = "UPDATE work_orders SET status = 'started', started_at = now() WHERE id = %s"
        else:
            sql = "UPDATE work_orders SET status = 'cancelled', done_at = now() WHERE id = %s"
        await conn.execute(sql, (order_id,))
    await audit(f"{step} work order", order["robot_id"], component=order["component"])
    return {"id": order_id, "status": "started" if step == "start" else "cancelled"}


@app.get("/api/spare-parts")
async def spare_parts() -> list[dict]:
    return await fetch("SELECT * FROM spare_parts ORDER BY component")


class Stock(BaseModel):
    stock: int = Field(ge=0, le=999)
    reorder_at: int = Field(1, ge=0, le=999)


@app.put("/api/spare-parts/{component}")
async def set_stock(component: Component, body: Stock, _: Operator) -> dict:
    rows = await fetch(
        "UPDATE spare_parts SET stock = %s, reorder_at = %s WHERE component = %s RETURNING *",
        (body.stock, body.reorder_at, component),
    )
    await audit("set stock", component, stock=body.stock, reorder_at=body.reorder_at)
    return rows[0]


@app.get("/api/maintenance/plan")
async def maintenance_plan(
    technicians: Annotated[int, Query(ge=1, le=10)] = 1,
    min_on_duty: Annotated[int, Query(ge=0, le=2000)] = 6,
    downtime_cost_h: Annotated[float, Query(ge=0, le=1e5)] = 40,
    failure_stop_h: Annotated[float, Query(ge=0, le=1000)] = 24,
    part_cost: Annotated[float, Query(ge=0, le=1e6)] = 300,
) -> dict:
    """Best shift for every part at risk over the next two weeks of operation."""
    states = await fetch(
        "SELECT s.*, (SELECT count(*) FROM robots WHERE NOT is_load) AS robots "
        "FROM component_state s JOIN robots r ON r.id = s.robot_id WHERE NOT r.is_load"
    )
    at_risk = [s for s in states if wear_level(s["rul_h"], s["risk"])]
    at_risk = sorted(at_risk, key=lambda s: s["rul_h"])[:60]
    rules = Rules(
        technicians=technicians,
        min_on_duty=min_on_duty,
        robots=states[0]["robots"] if states else 0,
        downtime_cost_h=downtime_cost_h,
        failure_stop_h=failure_stop_h,
        part_cost=part_cost,
        stock={p["component"]: p["stock"] for p in await spare_parts()},
    )
    candidates = [
        Candidate(s["robot_id"], s["component"], s["rul_h"], s["rul_low_h"], s["rul_high_h"])
        for s in at_risk
    ]
    visits = await asyncio.to_thread(plan, candidates, rules)
    return {"shift_hours": SHIFT_H, "shifts": rules.shifts, "visits": [asdict(v) for v in visits]}


# --- models ------------------------------------------------------------------------------------
@app.get("/api/models")
async def models() -> list[dict]:
    return await fetch(
        "SELECT id, task, name, stage, metrics, curve, mlflow_run_id, created_at, "
        "promoted_at, meta - 'normaliser' - 'reference' AS meta FROM model_versions "
        "ORDER BY task, id"
    )


@app.get("/api/evaluation")
async def evaluation() -> dict:
    """Benchmarks of the shipped models: other conditions, explanations, maintenance policies."""
    file = FilePath(settings().seed_models_dir) / "evaluation.json"
    if not file.exists():
        raise HTTPException(404, "The models have not been benchmarked yet: make benchmarks")
    return json.loads(await asyncio.to_thread(file.read_text))


@app.get("/api/drift")
async def drift() -> list[dict]:
    return await fetch("SELECT * FROM drift ORDER BY psi / psi_limit DESC")


async def make_champion(find: str, args: tuple) -> dict:
    async with S.pool.connection() as conn, conn.transaction():
        # one lock for all promotions, so that two of them cannot interleave
        await conn.execute("SELECT pg_advisory_xact_lock(727276)")
        row = await (await conn.execute(find, args)).fetchone()
        if not row:
            raise HTTPException(404, "No deployable model to switch to")
        if not (row["passed"] or row["promoted_at"]):
            raise HTTPException(409, "This model has not passed the acceptance checks")
        await conn.execute(
            "UPDATE model_versions SET stage = 'archived' WHERE task = %s AND stage = 'champion'",
            (row["task"],),
        )
        await conn.execute(
            "UPDATE model_versions SET stage = 'champion', promoted_at = now() WHERE id = %s",
            (row["id"],),
        )
    return row


# Ready for production: passed every acceptance check, or has served before. Models trained here
# carry the verdict of the gate, shipped ones that of their final evaluation. A verdict without a
# list of checks comes from the weaker gate of release 2.0 and does not count.
VERDICT = "coalesce(meta->'gate', meta->'final_evaluation')"
DEPLOYABLE = (
    f"SELECT id, task, name, promoted_at, ({VERDICT}->>'passed') = 'true' "
    f"AND {VERDICT}->'checks' IS NOT NULL AS passed FROM model_versions "
)


@app.post("/api/models/{model_id}/promote")
async def promote(model_id: int, _: Operator) -> dict:
    """Make a model the champion. Inference replicas pick it up within a few seconds."""
    row = await make_champion(DEPLOYABLE + "WHERE id = %s AND onnx IS NOT NULL", (model_id,))
    await audit("promote model", str(model_id), name=row["name"], task=row["task"])
    return {"champion": row["id"]}


@app.post("/api/models/{task}/rollback")
async def rollback(task: Literal["prognosis", "anomaly"], _: Operator) -> dict:
    """Back to the model that was serving before the current champion."""
    row = await make_champion(
        DEPLOYABLE + "WHERE task = %s AND stage <> 'champion' AND promoted_at IS NOT NULL "
        "ORDER BY promoted_at DESC LIMIT 1",
        (task,),
    )
    await audit("roll back model", str(row["id"]), name=row["name"], task=task)
    return {"champion": row["id"]}


class TrainingRequest(BaseModel):
    model: Literal[
        "gbm", "lstm", "lstm_physics", "gru", "tcn", "transformer", "survival", "autoencoder"
    ]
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
    await audit("train model", body.model, **body.model_dump(exclude={"model"}))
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
    await audit("load test", None, **body.model_dump())
    return {"sent": True}
