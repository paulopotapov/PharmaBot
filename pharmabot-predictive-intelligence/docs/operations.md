# Operations

## Settings

Set these in `infrastructure/.env`, then run `make up` again.

| Variable | Default | Meaning |
|---|---|---|
| `OPERATOR_PASSWORD` | random | Password for actions in the interface |
| `WEB_PORT` | 8080 | Port of the interface |
| `MLFLOW_PORT` | 5050 | Port of MLflow |
| `SIM_ROBOTS` | 8 | Simulated robots |
| `SIM_STEP_SECONDS` | 2 | Seconds between samples. Each sample is one operating hour. |
| `TRAIN_THREADS` | 2 | CPU threads for training |

## Common tasks

**Train and promote a model.** Sign in, open AI Models, choose an architecture and start. The trainer scores the result against the current champion on robots neither has seen. A model that is clearly worse is archived. Otherwise it becomes a candidate and waits for somebody to press Promote. Inference switches without a restart.

**Go back to an earlier model.** Promote it from the same table.

**Connect real robots.** Publish the JSON that [`publisher.py`](../telemetry-simulator/pharmabot_sim/publisher.py) sends to `pharmabot/v1/<robot>/telemetry`, and stop the simulator service. Read [the limits](model-card.md#limits) first.

**Start from zero.** `docker compose -f infrastructure/compose.yaml down --volumes` deletes all telemetry, models trained in the interface and MLflow runs.

## When something looks wrong

| Symptom | Check |
|---|---|
| The interface says it is offline | `make logs`. The API answers `/readyz` only when it reaches the database. |
| Data stops arriving | The delay of `ingest` on the Infrastructure page, then the broker's log |
| Forecasts lag behind | The delay of `inference`. In Kubernetes it adds replicas; in Compose run `docker compose -f infrastructure/compose.yaml up -d --scale inference=3`. |
| Replica counts do not change in Kubernetes | `kubectl -n pharmabot get hpa`. Unknown CPU means metrics-server is not ready. |
| A training job hangs | A job whose worker stopped reporting is picked up again by the next free trainer |

Every service exposes its load, rate and delay through the database, and the API also serves Prometheus metrics at `/metrics` inside the network.

## Publishing images

GitHub Actions runs the checks on every change. On `main` it then publishes the four images to the repository's container registry, tagged with the commit. The workflow is in [`.github/workflows/pharmabot-predictive-intelligence.yml`](../../.github/workflows/pharmabot-predictive-intelligence.yml).
