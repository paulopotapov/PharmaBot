# Architecture

## From sensor to screen

```mermaid
sequenceDiagram
  participant R as Robot (simulated)
  participant B as Mosquitto
  participant I as Ingest
  participant D as TimescaleDB
  participant P as Inference
  participant A as API
  participant U as Browser
  R->>B: telemetry, one sample per operating hour
  B->>I: shared subscription
  I->>D: batch insert
  I-->>B: acknowledge after commit
  P->>D: claim robots with new samples
  P->>P: score 48-hour windows with ONNX
  P->>D: remaining life, risk, anomalies, alerts
  D-->>A: NOTIFY
  A-->>U: server-sent event
```

One sample summarises one operating hour. The simulator publishes one every 2 seconds, so an hour in the interface is a wear hour, not wall-clock time. On first start it also publishes 400 hours of history, which lets the models work immediately.

## Decisions

| Decision | Reason | Cost |
|---|---|---|
| MQTT with shared subscriptions | Any number of ingest replicas split the stream without coordination. A message is acknowledged only after its commit, so a crash repeats messages instead of losing them. | Inserts must tolerate duplicates |
| PostgreSQL as queue and event bus (`SKIP LOCKED`, `NOTIFY`) | One stateful system less to run | Throughput is bounded by one database |
| Inference is a worker, not an endpoint | It batches windows across robots, and a slow model delays predictions without blocking the interface | Predictions arrive a little after the data |
| ONNX for serving, PyTorch only for training | The serving image has no PyTorch, and every model has the same inputs and outputs | Export has to be tested for each architecture |
| Models are stored in the database | A promotion is one transaction, and every inference replica picks it up without a restart | Only suits small files (13.7 MB for all) |
| Champion chosen by a person | The gate can only reject a model. It never deploys one. | Needs somebody to click |

## Training and promotion

```mermaid
flowchart LR
  J[Training job<br>from the interface] --> T[Trainer] --> E[Scored on robots<br>it never saw]
  E --> M[MLflow run]
  E --> G{Gate: as good as<br>the champion?}
  G -->|no| X[Kept out of production]
  G -->|yes| C[Candidate] --> H{Operator<br>promotes} --> P[Champion]
  P --> I[Inference replicas<br>swap model]
```

New and current champion are scored on the same test robots of that job.

## Kubernetes

```mermaid
flowchart TB
  FE[frontend] --> API
  subgraph Autoscaled
    API[api 1-4]
    ING[ingest 1-3]
    INF[inference 1-4]
  end
  HPA[HorizontalPodAutoscalers] -.-> API & ING & INF
  MS[metrics-server] --> HPA
  ING & INF & API --> DB[(db)]
  BR[broker] --> ING
  SIM[simulator] --> BR
  TR[trainer] --> DB
  TR --> MF[mlflow]
```

`db`, `broker` and `mlflow` run as single replicas with a volume each. That is enough for a demonstration. For production, replace the database with a managed or replicated one and add backups.

The Infrastructure page reads replica counts from the Kubernetes API through a service account that can only list autoscalers in its own namespace.

## Data model

| Table | Contents | Kept for |
|---|---|---|
| `telemetry` | 19 channels and part ages per robot and hour | 7 days |
| `predictions` | Remaining life, 80% interval and failure risk per part | 7 days |
| `anomalies` | Anomaly score and the channel that explains most of it | 7 days |
| `sim_truth` | Hidden wear from the simulator | 7 days |
| `service_samples` | Load, rate and delay of every service replica | 1 day |
| `alerts`, `events`, `model_versions`, `training_jobs` | State of the platform | No limit |

Telemetry older than two hours is compressed. The tables are created by [`migrate.py`](../backend/pharmabot_api/migrate.py), which runs before any other service.

`sim_truth` holds the simulator's hidden wear. The interface can draw it next to a forecast to show how far off it was. The models never read it. A real robot would not have this table.
