# Technical debt register

What is known to be weak, unproven or missing. Findings F-01 to F-19 come from the [version 1 audit](audit/PPI-000-technical-audit.md), F-20 to F-26 from the [verification of release 2.0.0](validation/verification-report.md), the rest from the work of PPI-1200 and from limits that were already documented.

P1 blocks use on real robots. P2 should be settled before a pilot. P3 can wait.

## Open

| ID | Priority | Debt | Consequence | Next step |
|---|---|---|---|---|
| F-27 | P1 | Every number comes from simulated robots | Models and tests share the same equations. Errors on real robots will be larger, by an unknown amount | Log a real fleet, run silently beside normal maintenance, validate again |
| F-28 | P1 | The calibration needs hundreds of failures per component | 960 simulated robots provide them. A real fleet will not for years, and with 480 robots rare failures were up to 4 points off | Decide how to calibrate on few real failures, and widen the gate limits until then |
| F-29 | P2 | Parts that have worked more than 6,000 hours are forecast 29 h too optimistically in their final 72 hours, and 92% of their failures are announced a day ahead instead of 98% or more | Old robots get less warning than the figures for the whole fleet promise | Give old parts a correction table of their own. In a test it cut the bias to 7 h. The platform needs the age where it reads the table, and the calibration needs more old robots ([details](validation/scientific-report.md#old-parts)) |
| F-30 | P2 | Outside the training range the limits do not hold. With 70% more work at 35 °C the 80% range holds 72%, the forecast is 9 h too optimistic near a failure, and 96.8% of the failures are announced a day ahead | The drift check warns, but the numbers on the screen stay as they are | Widen the ranges while drift is reported, or train on a wider range of conditions |
| F-38 | P2 | The gate limits the bias of a changed fleet, not of each component in it. The computer is 18 h too optimistic in an older fleet, the battery 12 h too careful at 30 °C | A weak component can hide behind the average of the fleet | Agree on a limit. It needs larger changed fleets than the 150 robots of today |
| F-31 | P2 | Three limits in `gates.json` come from the directive. The others were proposed here, and the project owner accepted them on 25 December 2026 | Nobody independent has checked yet whether they are strict enough | Review by the Technical Lead |
| F-32 | P2 | The trainer was never run inside Kubernetes | Its limit there is 4 GiB. The largest job the interface accepts, 400 robots, needed 3.2 GiB on the test machine, so there is little room | Run it once on a cluster with room for its image |
| F-33 | P2 | The Google Cloud installation was never run | The manifests render, nothing more is known | Run it when a deployment is wanted |
| F-34 | P2 | Network policies were never seen to block anything | The test cluster's kernel cannot enforce them ([security](security.md)) | Test on a cluster that does |
| F-35 | P2 | The ROS 2 and VDA 5050 adapters only know example messages | A real robot may send something else | Record messages of a real robot |
| F-36 | P3 | The demo recording, the video and the screenshots show the version 2 model | The demo is still optimistic near a failure | Record again after the merge |
| F-16 | P3 | Failed logins are counted by each API replica | Four replicas allow four times as many attempts | Count in the database |
| F-25 | P3 | The single runs behind the three-seed table of version 2 were not kept | Mean and spread cannot be checked | Train them again if the table is still needed |
| F-39 | P3 | Between 168 and 336 hours before a failure the forecast is still 20 h too optimistic | A plan for next week starts a little late | Decide whether the correction should cover this span too. It costs accuracy |
| F-40 | P3 | The interface trains single models. The mixture in production comes from `make train` | The champion cannot be renewed from the interface | Let a training job train both members and mix them |
| F-41 | P3 | In the raw results the false alarms of a single component count an eighth of the robot's time, so they read eight times too high | No gate or published table uses them that way. The rate of the whole robot is right | Correct the unit after the review. Until then the code that ran the final evaluation stays as it was |
| F-42 | P3 | Nothing limits how often a model may be trained and judged | New robots for every model stop anybody from aiming at them, but a model close to a limit can still meet a lucky fleet after many tries. Every try is stored with its verdict | Show the number of tries next to a candidate, and ask for more evidence as it grows |
| F-37 | P3 | One operator role with one password | The audit log says what was done, not by whom | Single sign-on when several people operate the fleet |

## Closed by this change

| ID | Finding | How |
|---|---|---|
| F-01 | The 80% range did not hold for every component | A table for every component, fitted on 960 robots. On 1,000 new robots it holds 78.9% to 82.5%, with narrower ranges than before |
| F-02 | Forecasts too optimistic in the final 72 hours | The same table leans to the careful side near a failure. On the same robots the bias falls from +18.9 h to -0.9 h |
| F-20 | The gate tested every model on the same 40 robots | Every model gets its own robots, with a seed taken from its hash ([decision record](validation/model-decision.md)) |
| F-21 | One group of 36 robots stopped the training, set ranges and risk, and chose the champion | Calibration, development and final robots are separate |
| F-22 | Gradient boosting answered differently in ONNX for about 1% of the windows | Statistics are rounded before the trees see them. A test compares both |
| F-23 | Latency and throughput were measured in different ways without saying so | The gate names the batch size and measures on real windows |
| F-24 | An operator could promote a model that was never judged | Only models that passed, or that served before, can be promoted |
| F-26 | Numbers by component without uncertainty | Every interval in the [scientific report](validation/scientific-report.md) resamples robots |

Everything else from the version 1 audit is closed. Its [follow-up table](audit/PPI-000-technical-audit.md#follow-up) says how.
