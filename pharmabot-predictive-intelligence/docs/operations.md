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
| `GRAFANA_PORT`, `PROMETHEUS_PORT`, `JAEGER_PORT` | 3000, 9090, 16686 | Only used by `make up-observability` |

## Common tasks

**Train and promote a model.** Sign in, open AI Models, choose an architecture and start. The trainer scores the result and the current champion on robots that neither has seen. A model that fails a check is archived, with the reason. Otherwise it becomes a candidate and waits for somebody to press "Put in production". Inference switches without a restart. A small training fleet is not enough: in a trial, boosting trained on 60 robots failed 8 checks. The shipped model learned from 480 robots.

**Change what a model must pass.** Edit [`gates.json`](../mlops/pharmabot_mlops/gates.json) in a pull request, or set `PHARMABOT_GATES` to the path of another file for one installation.

**Go back to the previous model.** AI Models shows a "Go back" button as soon as there is one.

**Repair a robot.** Create a work order from the forecast, the plan or the digital twin, then start it under Maintenance, Work orders. Starting needs a part in stock and stops the robot for eight operating hours. The order closes when the robot reports the new part.

**Watch the platform itself.** `make up-observability` adds Grafana on <http://localhost:3000>, Prometheus on port 9090 and Jaeger on port 16686. Alert rules are in [`alerts.yml`](../infrastructure/observability/alerts.yml); Prometheus shows them, and sending them somewhere needs an Alertmanager.

**Connect real robots.** See [Connecting robots](robot-integration.md).

**Come from version 2.0.** Nothing has to be deleted. The model in production stays, and the new one appears under AI Models, ready to promote.

**Come from version 1.** The telemetry contract and the tables changed. The migration stops with a message instead of guessing. `make reset` deletes the old data, then `make up` starts again.

**Start from zero.** `make reset` deletes all telemetry, models trained in the interface and MLflow runs.

## When something looks wrong

| Symptom | Check |
|---|---|
| The interface says it is offline | `make logs`. The API answers `/readyz` only when it reaches the database. |
| Data stops arriving | The delay of `ingest` on the Infrastructure page, then the broker's log |
| Forecasts lag behind | The delay of `inference`. In Kubernetes it adds replicas; in Compose run `docker compose -f infrastructure/compose.yaml up -d --scale inference=3`. |
| Replica counts do not change in Kubernetes | `kubectl -n pharmabot get hpa`. Unknown CPU means metrics-server is not ready. |
| A training job hangs | A job whose worker stopped reporting is picked up again by the next free trainer |
| An estimate says it rests on few readings | Telemetry, Data quality: it names the weakest sensor |
| A channel is marked as drifting | The live fleet differs from the training data. Check the sensors first, then consider retraining on data of this site. |

Every service writes its load, rate and delay to the database for the Infrastructure page, and serves Prometheus metrics inside the network.

## Publishing images

GitHub Actions runs the checks on every change. On `main` it then publishes the four images to the repository's container registry, tagged with the commit. The workflow is in [`.github/workflows/pharmabot-predictive-intelligence.yml`](../../.github/workflows/pharmabot-predictive-intelligence.yml).
