# PharmaBot Predictive Intelligence

Digital twin and predictive maintenance platform for a fleet of delivery robots. It receives telemetry over MQTT, estimates how many operating hours each component has left, flags unusual behaviour, and shows both on a 3D model of the robot.

![Fleet overview](docs/images/overview.png)
![Digital twin](docs/images/twin.png)

> **The data is simulated.** Sensor values, wear and failures come from a physics-based simulator, and the CAD model was rebuilt from a photo, so its dimensions are estimates. The scores below show how the models do on simulated robots. They say nothing about a real robot until the models are validated on physical data. See [what a real deployment needs](docs/model-card.md#before-using-it-on-real-robots).

## Run it

Needs Docker with Compose. No account or API key is required.

```sh
make up          # builds the images, creates random passwords and starts everything
```

Open <http://localhost:8080>. Reading needs no login. Actions (replace a part, inject a fault, train or promote a model, start a load test) ask for the operator password that `make up` prints; it is stored in `infrastructure/.env`.

| Command | What it does |
|---|---|
| `make test` | Unit tests and model quality tests |
| `make test-integration` | End-to-end tests against the running platform |
| `make k8s-up`, `make k8s-open` | Installs the platform on a local [kind](https://kind.sigs.k8s.io) cluster with autoscaling, then opens it |
| `make gcp-up`, `make gcp-down` | Installs the platform on [Google Kubernetes Engine](docs/google-cloud.md) with a public HTTPS address, or removes it |
| `make train` | Retrains every shipped model |
| `make cad` | Rebuilds the STEP and GLB files |
| `make app` | Builds the [Mac application](desktop), which starts the platform by itself |
| `make down` | Stops everything and keeps the data |

## The six areas

| Area | What you can do there |
|---|---|
| Overview | See the fleet in 3D, open alerts and the parts that need work first |
| Digital Twin | Turn the robot, open its shell, explode it, select a part and read its sensors and forecast |
| Predictive Maintenance | Rank parts by remaining life, group replacements into visits, record a replacement |
| Live Telemetry | Follow 19 channels per robot as they arrive, with unusual hours marked |
| AI Models | Compare models with simple baselines, train a new one, promote it to production |
| Infrastructure | Watch services, queues and replicas, and start a load test that triggers autoscaling |

## Results on simulated robots the models never saw

| Model | Error in the last 30 days of life | Failure within 7 days (PR-AUC) |
|---|---:|---:|
| **Hybrid**: networks and gradient boosting averaged (in production) | 70.2 h | 0.942 |
| Gradient boosting | 70.1 h | 0.937 |
| Ensemble of the three networks | 73.5 h | 0.937 |
| LSTM with physics-informed loss | 74.9 h | 0.930 |
| LSTM | 76.2 h | 0.931 |
| Time-series Transformer | 78.5 h | 0.927 |
| Ridge regression | 91.3 h | 0.891 |
| Replacement by age | 230.6 h | 0.201 |

Deep learning on its own did not beat gradient boosting here. The hybrid was chosen on validation robots, and on the test robots it is practically level with gradient boosting. [Full model card](docs/model-card.md)

## Architecture

```mermaid
flowchart LR
  SIM[Robot simulator] -->|MQTT| BROKER[Mosquitto]
  BROKER --> ING[Ingest]
  ING --> DB[(TimescaleDB)]
  DB --> INF[Inference<br>ONNX Runtime]
  INF --> DB
  DB --> API[FastAPI]
  API -->|SSE and REST| UI[React and Three.js]
  API -->|commands| BROKER
  API -->|training jobs| DB
  DB --> TR[Trainer<br>PyTorch]
  TR --> DB
  TR --> ML[MLflow]
```

[Architecture](docs/architecture.md) · [Model card](docs/model-card.md) · [Performance](docs/performance.md) · [Security](docs/security.md) · [Operations](docs/operations.md) · [Google Cloud](docs/google-cloud.md) · [Demo video](docs/demo.mp4)

## Folders

| Folder | Contents |
|---|---|
| `frontend` | The interface |
| `backend` | API, ingest and inference services |
| `digital-twin` | Which CAD part belongs to which monitored component |
| `cad-models` | Parametric robot in CadQuery, exported to STEP and GLB |
| `telemetry-simulator` | Wear physics, sensors, faults and the MQTT publisher |
| `machine-learning` | Datasets, models, evaluation and the shipped ONNX files |
| `mlops` | Training worker, promotion gate and MLflow tracking |
| `infrastructure` | Compose, Dockerfiles, Kubernetes manifests |
| `benchmarks` | Load test and recording scripts |
| `tests` | Contract, simulator, model, API and integration tests |
| `desktop` | The Mac application |
| `docs` | The documents linked above |
