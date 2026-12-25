# Architecture

```mermaid
flowchart LR
  subgraph Sources
    SIM[Simulator] ; ROS[ROS 2 adapter] ; VDA[VDA 5050 adapter]
  end
  SIM & ROS & VDA -->|telemetry contract| BR[Mosquitto]
  BR --> ING[Ingest<br>validation]
  ING --> DB[(TimescaleDB)]
  DB --> INF[Inference<br>cleaning, ONNX, explanations, drift]
  INF --> DB
  DB --> API[FastAPI<br>planner, work orders]
  API -->|SSE, REST| UI[React, Three.js]
  DB --> TR[Trainer] --> ML[MLflow]
  API & ING & INF -.->|metrics, traces| OBS[Prometheus, Grafana, Jaeger]
```

The adapters and the last box are optional. Reasons behind the choices are in [Technical decisions](decisions.md).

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
  R->>B: telemetry, one message per operating hour
  B->>I: shared subscription
  I->>I: check the contract, drop impossible values
  I->>D: batch insert
  I-->>B: acknowledge after commit
  P->>D: claim robots with new samples
  P->>P: put samples on an hourly grid and clean them
  P->>P: score 48-hour windows with ONNX
  P->>P: explain the parts at risk
  P->>D: remaining life, risk, anomalies, alerts
  D-->>A: NOTIFY
  A-->>U: server-sent event
```

One sample summarises one operating hour. The simulator publishes one every 2 seconds, so an hour in the interface is a wear hour, not wall-clock time. On first start it also publishes 400 hours of history, which lets the models work immediately.

## Data quality

| Step | Rule |
|---|---|
| Contract | Unknown robots, wrong versions and timestamps more than 60 s ahead are refused and counted |
| Impossible values | Outside the physical range of the channel: stored as missing, and listed with the sample |
| Hourly grid | Samples are placed by operating hour, so a gap stays a gap |
| Stuck sensor | A continuous signal that repeats exactly counts as missing |
| Short gaps | The last good value is held for at most 12 hours. The share of missing readings is a model input. |
| Longer gaps | The training mean takes over, and the interface shows how much of the data was real |

`data-pipeline` holds these rules once. Training and inference both import it, and a test compares their output.

## Training and promotion

```mermaid
flowchart LR
  J[Training job<br>from the interface] --> T[Trainer] --> E[Scored on robots<br>made for this model]
  E --> M[MLflow run]
  E --> G{Gate: passes<br>every check?}
  G -->|no| X[Kept out of production]
  G -->|yes| C[Candidate] --> H{Operator<br>promotes} --> P[Champion]
  P --> I[Inference replicas<br>swap model]
```

**Every model is judged on its own robots.** Their seed is the hash of the finished model, so no training can aim at them, and judging the same model twice gives the same answer. The champion is scored on the same robots.

**The gate checks six things:** ranges for every component, optimism close to a failure, failure detection, the width of the ranges, four changed fleets, and what the model costs to run. All limits are in [`gates.json`](../mlops/pharmabot_mlops/gates.json). One failed check keeps a model out, and so does missing evidence.

**A person promotes.** Only models that passed can be put into production, or models that have served before. The previous champion is one button away. When a new release brings a new champion, an installation that already has one keeps it and offers the new one as a candidate.

[Why the gate looks like this](validation/model-decision.md)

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

`OBSERVABILITY=1 make k8s-up` adds Prometheus, Grafana and Jaeger from [`k8s-observability`](../infrastructure/k8s-observability). Prometheus finds replicas through headless services, so its settings are the same file as in Compose.

## Data model

| Table | Contents | Kept for |
|---|---|---|
| `telemetry` | 29 channels and part ages per robot and hour, plus refused readings | 7 days |
| `predictions` | Remaining life, 80% interval and failure risk per part | 7 days |
| `anomalies` | Anomaly score and the channel that explains most of it | 7 days |
| `sim_truth` | Hidden wear from the simulator | 7 days |
| `service_samples` | Load, rate and delay of every service replica | 1 day |
| `component_state`, `explanations`, `drift` | Latest estimate, its reasons, and distance from the training data | Latest only |
| `work_orders`, `spare_parts`, `audit_log` | Maintenance and what operators did | No limit |
| `alerts`, `events`, `model_versions`, `training_jobs` | State of the platform | No limit |

Telemetry older than two hours is compressed. The tables are created by [`migrate.py`](../backend/pharmabot_api/migrate.py), which runs before any other service.

`sim_truth` holds the simulator's hidden wear. The interface can draw it next to a forecast to show how far off it was. The models never read it. A real robot would not have this table.
