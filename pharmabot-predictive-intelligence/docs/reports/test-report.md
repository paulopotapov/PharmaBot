# Test report

Run on 2026-12-24 on Linux with 4 CPU cores, before release 2.0.0. GitHub Actions repeats the automatic checks on every change to `main`.

## Automatic checks

| Check | Command | Result |
|---|---|---|
| Simulator | `pytest tests/test_simulator.py` | 23 passed |
| Cleaning and features | `pytest tests/test_features.py` | 8 passed |
| Models | `pytest tests/test_machine_learning.py` | 19 passed |
| Maintenance planner | `pytest tests/test_maintenance.py` | 8 passed |
| Robot adapters | `pytest tests/test_adapters.py` | 7 passed |
| API, ingest and inference | `pytest tests/test_backend.py` | 34 passed |
| CAD, component map, registry and documents agree | `pytest tests/test_contracts.py` | 6 passed |
| Whole platform, in Docker Compose | `pytest -m integration tests/test_integration.py` | 7 passed |
| Interface | `npm test` | 11 passed |
| Types | `npm run typecheck` | No errors |
| Python style | `ruff check .`, `ruff format --check .` | Clean |
| Known vulnerabilities | `npm audit` in `frontend` and `desktop` | 0 |

## Checked by hand

| What | Result |
|---|---|
| Kubernetes on a local kind cluster | All services started. Prometheus found every replica. |
| Autoscaling under load | Inference went from 1 to 4 replicas and ingest from 1 to 2 ([performance](../performance.md)) |
| Training job in Compose | Started from the API, scored, logged in MLflow |
| Grafana and Jaeger in Compose | Dashboard showed data, traces came from three services |
| Interface at 1440 px and 390 px wide | No sideways scrolling, no page errors |

## Not tested

| What | Why |
|---|---|
| Google Cloud installation | Needs an account. The manifests render, nothing more is known. |
| Trainer inside Kubernetes | Its image did not fit on the test machine next to the cluster. It uses the same image as in Compose. |
| Network policies | The test cluster's kernel cannot enforce them ([security](../security.md)) |
| A physical robot | There was none. The ROS 2 and VDA 5050 adapters were only tested on example messages. |
| Several days of continuous running | The longest run was well under an hour |
