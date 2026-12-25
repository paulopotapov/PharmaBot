# Test report

Run on 25 December 2026 for PPI-1100 and PPI-1200, on Linux with 4 processor cores. All data is simulated. GitHub Actions repeats the automatic checks for every pull request. The report of [release 2.0.0](../../benchmarks/archive/v2.0.0/test-report.md) is archived, and its tests were [repeated first](../validation/verification-report.md#1-test-suite).

## Automatic checks

| Check | Command | Result |
|---|---|---|
| Simulator | `pytest tests/test_simulator.py` | 23 passed |
| Cleaning and features | `pytest tests/test_features.py` | 8 passed |
| Models | `pytest tests/test_machine_learning.py` | 23 passed |
| Correction, ranges and their statistics | `pytest tests/test_calibration.py` | 11 passed |
| Promotion gate | `pytest tests/test_gates.py` | 31 passed |
| Maintenance planner | `pytest tests/test_maintenance.py` | 8 passed |
| Robot adapters | `pytest tests/test_adapters.py` | 7 passed |
| API, ingest and inference | `pytest tests/test_backend.py` | 35 passed |
| CAD, component map, registry, frozen files and documents agree | `pytest tests/test_contracts.py` | 7 passed |
| Whole platform in Docker Compose, installed from nothing | `pytest -m integration tests/test_integration.py` | 8 passed |
| The same after an upgrade from release 2.0.0 | the same | 8 passed |
| Interface | `npm test` | 11 passed |
| Types | `npm run typecheck` | No errors |
| Python style | `ruff check .`, `ruff format --check .` | Clean |
| Known vulnerabilities | `npm audit` in `frontend` and `desktop`, `pip-audit` on `constraints.txt` | 0 |

### Regression tests for the findings

| Finding | What fails if it comes back |
|---|---|
| F-01, F-02 | The table must remove the bias near a failure and hold 80% for every component on simulated errors |
| F-20, F-21 | The robots of a verdict must come from the hash of the model, and may not be robots that train or calibrate |
| F-22 | The ONNX file of a boosting model must answer like scikit-learn |
| F-24 | The API must refuse to promote a model that failed or was never judged |
| Every gate | One value beyond a limit, or missing evidence, must stop the model |
| Release 2.0.0 | Its files must keep their published hashes, and the champion must be the model that was frozen |

## Checked by hand

| What | Result |
|---|---|
| Upgrade of an installation of release 2.0.0 | Its model stayed in production and the new one arrived as a candidate. Promoting it, going back and promoting it again worked. A model that was never judged was refused |
| Training the new model from nothing in a second checkout | Same structure, weights, trees, tables and metrics |
| Training job in Compose, boosting on 60 robots | Started from the API, trained, judged and kept out in 5 minutes with 8 failed checks. It is in MLflow, and the interface shows the reason |
| AI Models page, 1440 px and 390 px wide | No sideways scrolling, no page errors |
| Demo page and Mac application | Both were built. The application holds the new model, registry and limits |

Kubernetes, autoscaling, Grafana and Jaeger were checked by hand for release 2.0.0 and not again. GitHub Actions renders the manifests.

## Not tested

| What | Why |
|---|---|
| Trainer image with its default package source | The network here blocks `download.pytorch.org`, so the image was built from PyPI. GitHub Actions builds it the usual way after a merge |
| Starting the Mac application | There was no Mac |
| Google Cloud installation | Needs an account. The manifests render, nothing more is known |
| Trainer inside Kubernetes | Its image did not fit on the test machine next to the cluster |
| Network policies | The test cluster's kernel cannot enforce them ([security](../security.md)) |
| A physical robot | There was none. The ROS 2 and VDA 5050 adapters were only tested on example messages |
| Several days of continuous running | The longest run was well under an hour |
