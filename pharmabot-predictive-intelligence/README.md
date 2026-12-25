# PharmaBot Predictive Intelligence

Digital twin and predictive maintenance platform for a fleet of delivery robots. It receives telemetry over MQTT, estimates how many operating hours each component has left, explains why, flags unusual behaviour, and turns the forecasts into a maintenance plan. All of it is shown on a 3D model of the robot.

![Fleet overview](docs/images/overview.png)
![Digital twin](docs/images/twin.png)

> **The data is simulated.** Sensor values, wear and failures come from a physics-based simulator, and the CAD model was rebuilt from a photo, so its dimensions are estimates. The scores below show how the models do on simulated robots. They say nothing about a real robot until the models are validated on physical data. See [what a real deployment needs](docs/cards/prognosis-model.md#before-using-it-on-real-robots).

## Run it

Needs Docker with Compose. No account or API key is required.

```sh
make up          # builds the images, creates random passwords and starts everything
```

Coming from version 1? Run `make reset` first: it deletes the old simulated data, which has fewer channels.

Open <http://localhost:8080>. Reading needs no login. Actions (open a work order, inject a fault, train or promote a model, start a load test) ask for the operator password that `make up` prints; it is stored in `infrastructure/.env`.

| Command | What it does |
|---|---|
| `make test` | Unit tests and model quality tests |
| `make up-observability` | The same platform with Grafana, Prometheus and Jaeger |
| `make test-integration` | End-to-end tests against the running platform |
| `make k8s-up`, `make k8s-open` | Installs the platform on a local [kind](https://kind.sigs.k8s.io) cluster with autoscaling, then opens it |
| `make gcp-up`, `make gcp-down` | Installs the platform on [Google Kubernetes Engine](docs/google-cloud.md) with a public HTTPS address, or removes it |
| `make train`, `make benchmarks`, `make docs` | Retrains the model for remaining life, measures the shipped models again and refreshes the tables in the documents |
| `make demo` | Builds the static demo, also as one HTML file that opens without a server |
| `make cad` | Rebuilds the STEP and GLB files |
| `make app` | Builds the [Mac application](desktop), which starts the platform by itself |
| `make down` | Stops everything and keeps the data |

## The six areas

| Area | What you can do there |
|---|---|
| Overview | See the fleet in 3D, open alerts and the parts that need work first |
| Digital Twin | Turn the robot, open its shell, explode it, select a part, read its sensors, forecast and reasons, and go back in time |
| Maintenance | Rank parts by remaining life, open work orders, manage spare parts, plan two weeks and compare costs |
| Telemetry | Follow 29 channels per robot, look for patterns and check how complete the data is |
| AI Models | Compare models with simple baselines and in harder conditions, train a new one, promote it or roll back |
| Infrastructure | Watch services, queues and replicas, start a load test, and read who did what |

## Results on simulated robots the models never saw

<!-- table:summary -->
| Model | Mean error, last 30 days | Failure within 7 days, PR-AUC |
|---|---:|---:|
| **GRU and boosting, weighted by component, varied robots** | 67.6 h | 0.949 |
| Networks and boosting averaged | 71.8 h | 0.941 |
| Networks averaged | 73.0 h | 0.937 |
| GRU | 76.3 h | 0.924 |
| Gradient boosting | 76.5 h | 0.933 |
| LSTM with physics loss | 77.4 h | 0.918 |
| LSTM | 78.0 h | 0.916 |
| Transformer | 78.3 h | 0.926 |
| Temporal convolutional network | 80.0 h | 0.923 |
| Random forest | 81.6 h | 0.926 |
| Weibull survival network | 84.0 h | 0.923 |
| Linear (ridge) regression | 97.0 h | 0.892 |
| Replacement by age | 233.6 h | 0.161 |
| Weibull by age | 318.3 h | 0.179 |
<!-- end -->

Averages of different models win, and no network on its own is clearly better than gradient boosting. Release 2.0.0 averaged seven models and promised 19 hours too much shortly before a failure. The new model needs two, learned from more varied robots, and leans to the careful side near a failure. On 1,000 robots made after it was finished, its 80% range held between 78.9% and 82.5% of the time for every component ([scientific report](docs/validation/scientific-report.md)).

## Architecture

```mermaid
flowchart LR
  SIM[Robot simulator] -->|MQTT| BROKER[Mosquitto]
  ROB[ROS 2 and VDA 5050<br>adapters] -.->|MQTT| BROKER
  BROKER --> ING[Ingest]
  ING --> DB[(TimescaleDB)]
  DB --> INF[Inference<br>ONNX Runtime]
  INF --> DB
  DB --> API[FastAPI]
  API -->|SSE and REST| UI[React and Three.js]
  API -->|commands to the simulator| BROKER
  DB --> TR[Trainer<br>PyTorch]
  TR --> ML[MLflow]
```

The adapters only read. Nothing in this repository can move a robot.

## Documents

| | |
|---|---|
| How it works | [Architecture](docs/architecture.md) · [Technical decisions](docs/decisions.md) · [API](docs/api.md) |
| Results | [Benchmark report](docs/reports/benchmark-report.md) · [White paper](docs/reports/white-paper.md) · [Test report](docs/reports/test-report.md) · [Performance](docs/performance.md) · [Case study](docs/reports/case-study.md) |
| Validation | [Verification of release 2.0.0](docs/validation/verification-report.md) · [Protocol](docs/validation/protocol.md) · [Scientific report](docs/validation/scientific-report.md) · [Decision record](docs/validation/model-decision.md) · [Technical debt](docs/technical-debt.md) |
| Cards | [Remaining life](docs/cards/prognosis-model.md) · [Unusual behaviour](docs/cards/anomaly-model.md) · [Dataset](docs/cards/dataset.md) |
| Running it | [Operations](docs/operations.md) · [Security](docs/security.md) · [Connecting real robots](docs/robot-integration.md) · [Google Cloud](docs/google-cloud.md) |
| Also | [Technical audit](docs/audit/PPI-000-technical-audit.md) · [Demo video](docs/demo.mp4) |

## Folders

| Folder | Contents |
|---|---|
| `frontend` | The interface |
| `backend` | API, ingest and inference services |
| `digital-twin` | Which CAD part belongs to which monitored component |
| `cad-models` | Parametric robot in CadQuery, exported to STEP and GLB |
| `telemetry-simulator` | Wear physics, sensors, faults and the MQTT publisher |
| `data-pipeline` | Cleaning and features, shared by training and inference |
| `robot-adapters` | The telemetry contract, and read-only adapters for ROS 2 and VDA 5050 |
| `machine-learning` | Datasets, models, evaluation and the shipped ONNX files |
| `mlops` | Training worker, promotion gate and MLflow tracking |
| `infrastructure` | Compose, Dockerfiles, Kubernetes manifests, dashboards and alerts |
| `benchmarks` | Model benchmarks, load test, demo recording, and their results |
| `tests` | Contract, simulator, model, API and integration tests |
| `desktop` | The Mac application |
| `docs` | The documents linked above |
