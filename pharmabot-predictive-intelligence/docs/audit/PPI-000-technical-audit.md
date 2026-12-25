# PPI-000 Technical audit

| | |
|---|---|
| Inspected commit | `0a6209f5b5c9915a35cb091d8dee90dda7935e69` on `main`, repository `paulopotapov/PharmaBot` |
| Date | 2026-12-24 |
| Scope | `pharmabot-predictive-intelligence/` and its GitHub Actions workflow |
| Method | Read the source, ran every existing check, scored the shipped models again |

No application code was changed for this audit. Line numbers refer to the inspected commit.

## Executive summary

The platform is a working end-to-end system, not a mock-up. Telemetry travels over MQTT into TimescaleDB, ONNX models score it, and the interface reads the result. Every check passes and the published model errors reproduce to three decimals.

Four things need correcting before anything is built on top:

1. **The 80% interval does not hold where it matters.** It covers 82.8% of all cases, but only 65.1% of parts that really have less than 30 days left, and 55.5% for batteries. Healthy parts at the 720 h cap hide the problem.
2. **Forecasts are optimistic.** For parts with less than 72 h left, the model says 30 h too many on average.
3. **The approved visual redesign was never implemented.** Screens, faces and the floor still carry state or brand colour.
4. **The data path assumes perfect data.** There are no missing values, sensor faults or gaps in the simulator, in training or in ingestion.

## Architecture as found

| Layer | Implementation | State |
|---|---|---|
| Simulator | NumPy, 6 components, 19 channels, 5 transient faults | Working |
| Transport | Mosquitto, one account for robots and one for the platform | Working |
| Storage | TimescaleDB, compression and 7-day retention | Working |
| Inference | ONNX Runtime worker, `SKIP LOCKED` queue | Working |
| API | FastAPI, server-sent events, one operator role | Working |
| Training | PyTorch and scikit-learn, worker, gate, MLflow | Working in Compose, untested in Kubernetes |
| Interface | React, Three.js, six pages, static demo from a recording | Working |
| Kubernetes | kind overlay with autoscaling | Tested on 2026-12-23 |
| Google Cloud | GKE overlay and scripts | **Never run on a real account** |

Nothing in the API returns hardcoded predictions. The static demo replays a recording of the real stack and says so. The simulator's hidden wear (`sim_truth`) is shown next to forecasts and never read by a model.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `pytest -q tests/test_simulator.py` | 0 | 11 passed |
| `pytest -q tests/test_machine_learning.py` | 0 | 10 passed |
| `pytest -q tests/test_backend.py tests/test_contracts.py` | 0 | 25 passed |
| `ruff check .` and `ruff format --check .` | 0 | 45 files clean |
| `npx tsc --noEmit` | 0 | No errors |
| `npx vitest run` | 0 | 3 passed |
| `npm run build` | 0 | One chunk-size warning |
| `npm run build:demo` | 0 | One chunk-size warning |
| `npm audit` (frontend) | 0 | 0 vulnerabilities |
| `pytest -q -m integration tests/test_integration.py` | 0 | 5 passed, in [GitHub Actions run 51377803203](https://github.com/paulopotapov/PharmaBot/actions/runs/51377803203) for this commit. Not repeated locally. |

Not verified: the GKE installation (no account was used) and the trainer inside Kubernetes.

## AI validity

### Reproduction

The shipped ONNX files were scored again on the regenerated test fleet (36 unseen robots). Gradient boosting was also trained again from nothing.

| Model | MAE stored (h) | MAE reproduced (h) | Brier | ECE | Coverage, all | Coverage, under 30 days |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 70.226 | 70.226 | 0.0123 | 0.0017 | 82.8% | **65.1%** |
| Gradient boosting | 70.089 | 70.089 | 0.0135 | 0.0072 | 83.8% | 68.1% |
| Ensemble | 73.454 | 73.454 | 0.0129 | 0.0018 | 82.7% | 64.0% |
| LSTM, physics loss | 74.896 | 74.896 | 0.0138 | 0.0040 | 82.7% | 65.1% |
| LSTM | 76.203 | 76.203 | 0.0136 | 0.0037 | 82.1% | 63.2% |
| Transformer | 78.467 | 78.467 | 0.0141 | 0.0037 | 83.0% | 63.8% |

MAE is over parts with less than 720 h left. ECE is over ten equal-width bins; most cases have a risk near zero, which flatters it.

### Hybrid by true remaining life

| True life left | Windows | MAE (h) | Bias (h) | Interval coverage |
|---|---:|---:|---:|---:|
| 0 to 72 h | 4,073 | 35.7 | +30.5 | 75.3% |
| 72 to 168 h | 5,514 | 47.7 | +30.8 | 75.2% |
| 168 to 336 h | 9,771 | 70.3 | +41.5 | 72.0% |
| 336 to 720 h | 23,182 | 81.6 | +20.4 | 57.9% |

Interval coverage under 30 days by part: battery 55.5%, casters 58.0%, left motor 64.2%, right motor 65.4%, fan 72.4%, LiDAR 84.7%.

### Leakage and design

- **No leakage found.** Robots are split, not windows (`dataset.py`, `split_robots`), and normalisation uses training robots only.
- **Same generator everywhere.** Training, validation and test share one simulator configuration (`train.py:42`), so the test measures new robots, not new conditions.
- **Age matters a lot.** Hiding part ages raises the hybrid's error from 70.2 h to 106.2 h. A real fleet needs a reliable parts register.
- **One training seed.** Differences between networks of 1 to 3 h cannot be told from chance.
- **The promotion gate reuses one evaluation fleet** (`trainer.py:40`). Many attempts would slowly fit it.
- **Risk is a separate network output**, not derived from the life estimate, so the two can disagree.

## Simulation validity

| Aspect | Finding |
|---|---|
| Wear laws | Physically motivated: Arrhenius, Lundberg-Palmgren cubic load, Archard, a gamma process for randomness |
| Constants | Plausible, chosen by hand, not measured |
| Battery | One damage number. No state of health, cycle count or resistance channel |
| Usage | One workload distribution. No shifts, profiles or rest days beyond a daily curve |
| Faults | Continuous for 8 to 36 h. No intermittent faults, and none on the right motor |
| Sensors | Noise and offset only. No stuck, drifting or missing readings |
| Maintenance | Run to failure only, so no censored lives |
| Seeds | Reproducible, covered by a test |

## Interface against the approved redesign

| Requirement | Found | Evidence |
|---|---|---|
| Identical robot appearance | No, faces change with state | `frontend/src/twin/robot.ts:116` |
| Neutral front screens | No, coloured by state | `frontend/src/twin/robot.ts:155-159` |
| Status colours on overhead badges | Partly, healthy badges are white | `frontend/src/styles.css`, `.fleet-tags .tag` |
| Green healthy indicators | No, cyan | `frontend/src/twin/robot.ts:11` |
| Neutral hospital environment | No, green epoxy floor on an empty plane | `frontend/src/twin/FleetView.tsx:27` |
| Custom dropdowns | No, native `<select>` | `frontend/src/ui.tsx:39`, `pages/Models.tsx:72` and `:151` |

There is no difference between source and generated HTML: both builds come from the same source.

## Findings

| ID | Class | Finding | Evidence |
|---|---|---|---|
| F-01 | P1 | Intervals are too narrow for parts that are really wearing out, and only the flattering overall coverage is reported | `machine-learning/pharmabot_ml/evaluate.py:31`, `train.py:148`, `docs/model-card.md:22` |
| F-02 | P1 | Life estimates are biased upwards near failure | Table above |
| F-03 | P1 | A sample with one missing or invalid channel is dropped whole | `backend/pharmabot_api/ingest.py:89` |
| F-04 | P1 | Models read the last 48 rows, not the last 48 hours, so a gap in the data silently changes the time scale | `backend/pharmabot_api/inference.py:108-115` |
| F-05 | P1 | The approved redesign is missing | Section above |
| F-06 | P1 | The load-test file that `docs/performance.md:20` cites is not in the repository, so that result cannot be checked | `benchmarks/results/` |
| F-07 | P2 | Timestamps are not checked: a robot with a wrong clock can write into the future and block its own later predictions | `ingest.py:35`, `prediction_cursor` |
| F-08 | P2 | No physical range check on channels | `ingest.py:33` |
| F-09 | P2 | No drift detection, and no alarm when live data stops looking like training data | Absent |
| F-10 | P2 | Operator actions are not recorded: nobody can tell who promoted a model | `main.py:225`, `main.py:365` |
| F-11 | P2 | Only the API exposes metrics. No dashboards, alerts or traces | `main.py:146` |
| F-12 | P2 | Three frontend tests, none for a page or a component | `frontend/src/*.test.ts` |
| F-13 | P2 | No explanation of why a part is at risk | Absent |
| F-14 | P2 | Maintenance stops at a list of suggestions: no orders, stock or plan | `frontend/src/pages/Maintenance.tsx` |
| F-15 | P2 | Real robots can only connect by imitating the simulator's message | `docs/operations.md` |
| F-16 | P3 | The login limiter lives in memory per replica and keeps every client address for ever | `security.py:18` |
| F-17 | P3 | The simulator saves its state as a pickle file. Safe while nobody else can write the volume | `publisher.py:88` |
| F-18 | P3 | Base images are pinned by tag, not by digest | `infrastructure/docker/` |
| F-19 | P3 | The desktop build tool depends on a package with 3 high advisories. It is not part of the shipped application | `desktop/package-lock.json` |

No P0 was found. No secret is in the repository or its history.

## Risks

| Risk | Likelihood | Impact | Response |
|---|---|---|---|
| Somebody reads simulated results as proof on real robots | Medium | High | Say it in the interface, README and every model card |
| Models fail outside the simulated conditions | High | High | Test on shifted fleets and publish the loss |
| Complexity grows faster than tests | Medium | Medium | No phase closes without tests |
| Database is a single point of failure | Medium | High | Backups and a managed database before production |
| Vendor interfaces differ from assumptions | High | Medium | Adapters behind one contract, tested on recorded messages |

## Backlog and sequence

Simulator and data come first because every model result depends on them. The interface follows the data it has to show.

| Order | Epic | Work | Closes |
|---:|---|---|---|
| 1 | PPI-300 | Usage profiles, intermittent and sensor faults, missing data, preventive replacement, two more components | Simulation gaps |
| 2 | PPI-400 | Versioned contract, range and time checks, hourly grid, one feature pipeline for training and serving, dataset versions | F-03, F-04, F-07, F-08 |
| 3 | PPI-500 | Model zoo, several seeds, shifted test fleets, intervals judged where they matter | F-01, F-02 |
| 4 | PPI-600 | Explanations with a faithfulness test | F-13 |
| 5 | PPI-700 | Work orders, stock, planner, policy comparison | F-14 |
| 6 | PPI-100, PPI-200 | Redesign, custom controls, twin history | F-05, F-12 |
| 7 | PPI-800 | Drift, audit trail, metrics, dashboards, traces, rollback | F-06, F-09, F-10, F-11, F-16 |
| 8 | PPI-900 | Adapter layer | F-15 |
| 9 | PPI-1000 | Reports, cards, white paper, demo | Documentation |

## Acceptance criteria

| Phase | Accepted when |
|---|---|
| 01 Interface | All six redesign rows above pass, no native `<select>` is left, and the demo opens from one HTML file without a server |
| 02 Digital twin | Every monitored component maps to CAD parts, channels and forecasts, enforced by a test |
| 03 Simulator | Same seed gives the same fleet, component lives match the specification within 12%, and each fault is visible in its own channel |
| 04 Data | Training and serving produce identical features for the same telemetry, including gaps, enforced by a test |
| 05 AI | Every model is scored on unseen robots and on shifted fleets. Coverage under 30 days is within 5 points of its target |
| 06 Explanations | Shares add up to the prediction, and removing the top factor changes it more than removing a random one |
| 07 Maintenance | The plan respects technicians, stock and minimum fleet availability, enforced by tests |
| 08 Operations | A bad model is blocked, a good one can be rolled back, and drift is raised on a shifted fleet |
| 09 Robotics | Each adapter turns a recorded message into the contract, and none can send motion commands |
| 10 Release | Every number in the documents comes from a file in `benchmarks/results` |

## Follow-up

Added after version 2 was finished, and amended for PPI-1200. The text above is unchanged. The [debt register](../technical-debt.md) continues this list with everything found since.

| ID | State | What was done |
|---|---|---|
| F-01 | Closed | Reopened after release 2.0.0, where the battery range held 70.2%. Every component now has its own table, and on 1,000 new robots the 80% range holds 78.9% to 82.5% ([report](../validation/scientific-report.md)) |
| F-02 | Closed | The forecast leans to the careful side near a failure. In the final 72 hours the mean error falls from +18.9 h to -0.9 h on the same robots |
| F-03 | Closed | A bad reading becomes missing and the rest of the sample is kept |
| F-04 | Closed | Samples are placed on an hourly grid, so a gap stays a gap |
| F-05 | Closed | Identical neutral robots, colour only on the badges, custom dropdowns, new hospital floor |
| F-06 | Closed | The load test was repeated and its raw file is in `benchmarks/results` |
| F-07, F-08 | Closed | Samples from the future are refused, impossible values are treated as missing |
| F-09 | Closed | Live data is compared with training data, channel by channel |
| F-10 | Closed | Audit log on the Infrastructure page. It cannot name a person, because there is one operator role. |
| F-11 | Closed | Metrics, alert rules, a dashboard and traces |
| F-12 | Closed | Component tests for the interface |
| F-13 | Closed | Exact Shapley values, tested for faithfulness |
| F-14 | Closed | Work orders, stock, planner and policy comparison |
| F-15 | Closed | Contract with ROS 2 and VDA 5050 adapters, tested on example messages, not on a robot |
| F-16 | **Partly** | Old addresses are forgotten. The count is still per replica. |
| F-17 | Closed | State is a NumPy archive with pickling off |
| F-18 | Closed | Base images are pinned by digest |
| F-19 | Closed | `npm audit` reports no advisories for the desktop build |

Still not verified: the Google Cloud installation, the trainer inside Kubernetes, and the enforcement of network policies.
