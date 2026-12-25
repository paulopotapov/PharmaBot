# Model card: remaining life

Everything here is measured on simulated robots.

| | |
|---|---|
| Task | How many operating hours each of 8 components has left, with an 80% range, and the chance that it fails within 7 days |
| Input | Last 48 operating hours: 29 channels, the age of the 8 components and the share of missing readings |
| In production | `mixture_varied`: a GRU and gradient boosting in one ONNX file, with [weights for every component](../validation/model-decision.md#the-choice) |
| Status | Passed its [final evaluation](../validation/scientific-report.md#5-final-evaluation). [Accepted](../validation/model-decision.md) by the project owner on 25 December 2026. The Technical Lead has not reviewed it yet |
| Longest answer | 720 hours. Above that the interface says "30+ days" |
| Data | [Dataset card](dataset.md) |
| Not for | Safety decisions, robots without a parts register, or real robots before validation |

## Results on robots no model has seen

1,000 robots under normal conditions, made after the model was frozen:

<!-- table:final-components -->
| Component | Failures | MAE, last 30 days (h) | 95% interval | Bias under 72 h (h) | 95% interval | 80% range holds | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Battery pack | 1,405 | 67.6 | 65.6 to 69.7 | -0.5 | -3.1 to +2.1 | 81.1% | 79.7% to 82.4% |
| Left drive motor | 2,751 | 68.7 | 67.1 to 70.3 | +0.9 | -0.1 to +2.0 | 79.4% | 78.5% to 80.4% |
| Right drive motor | 2,762 | 68.0 | 66.5 to 69.4 | -0.7 | -1.7 to +0.2 | 80.8% | 79.9% to 81.7% |
| Caster wheels | 3,509 | 72.1 | 70.4 to 73.9 | -2.0 | -3.4 to -0.3 | 81.0% | 79.9% to 82.1% |
| LiDAR spindle | 894 | 49.2 | 47.0 to 51.6 | -4.7 | -6.7 to -2.4 | 82.5% | 80.8% to 84.0% |
| Cooling fan | 2,853 | 67.0 | 65.0 to 69.0 | -0.9 | -2.2 to +0.4 | 78.9% | 77.7% to 80.2% |
| Motor controller | 1,022 | 42.4 | 40.8 to 44.0 | +0.8 | -1.1 to +2.7 | 79.3% | 77.6% to 81.1% |
| Onboard computer | 742 | 66.4 | 63.7 to 69.0 | -2.5 | -4.7 to -0.1 | 79.0% | 77.1% to 80.8% |
| **All** | 15,938 | 66.0 | 65.3 to 66.7 | -0.9 | -1.5 to -0.3 | 80.2% | 79.8% to 80.7% |
<!-- end -->

- *Error* and *range* count parts that really have less than 30 days left. That is when somebody has to decide, and averaging over healthy parts would hide mistakes.
- *Bias* is the mean error in the final 72 hours. Positive means the model promises more life than there is.
- The intervals resample whole robots.

## On other fleets

The first fleet has 1,000 new robots, the others 400 each. The promotion gate judges the first five. The last one lies outside everything the model has learned from:

<!-- table:final-conditions -->
| Fleet | MAE, last 30 days (h) | Bias under 72 h (h) | 80% range holds (weakest to strongest component) | PR-AUC | Warned a day ahead | False alarms per robot and month |
|---|---:|---:|---:|---:|---:|---:|
| New robots | 66.0 | -0.9 | 80% (79% to 82%) | 0.952 | 99.6% | 0.02 |
| Months later | 66.5 | +4.3 | 78% (73% to 81%) | 0.945 | 98.7% | 0.03 |
| 35% more work | 69.4 | +0.1 | 77% (73% to 83%) | 0.951 | 99.7% | 0.04 |
| 8 °C warmer | 66.6 | -2.9 | 80% (78% to 82%) | 0.954 | 99.6% | 0.04 |
| Sensor trouble | 67.2 | +0.5 | 80% (76% to 81%) | 0.950 | 99.5% | 0.03 |
| 70% more work, 13 °C warmer | 66.2 | +8.9 | 72% (65% to 80%) | 0.958 | 96.8% | 0.07 |
<!-- end -->

"Warned a day ahead" is the share of failures with a critical alert at least 24 operating hours before. An alert is false when the part then lives longer than two weeks.

The first five fleets pass every limit of the gate. Single components are worse than the average: in the older fleet the computer is 17.6 h too optimistic.

## How it was made

- **Split by robot.** Training, early stopping, calibration, development and final evaluation use different robots ([protocol](../validation/protocol.md)). Normalisation uses training robots only.
- **Varied robots.** Half of the training robots work less or more than usual, on colder or warmer sites, and half of those start with old parts.
- **Early replacements** give a lower bound for the life, not a label. The network is only corrected when it predicts less than that bound, and the trees leave these windows out.
- **Correction.** The raw forecast is read through one table per component, fitted on 960 calibration robots. Near a failure it leans to the careful side, just enough to remove the optimism that every average has there.
- **Ranges** come from the same table: the 10% and 90% quantiles of the true lives behind the same raw forecast.
- **Risk** is rescaled on the calibration robots (Platt scaling).
- **Choice.** A written rule picked it among all candidates on development robots, before the final robots existed.

## Known weaknesses

- **It knows the simulator.** Training and test robots share the same equations. Expect larger errors on real robots.
- **Close to a failure it is careful.** Parts that are told "less than 72 hours" last 21 hours longer than told, on average.
- **The computer is forecast less accurately than by version 2**, 66.4 h instead of 61.4 h ([everything that got worse](../validation/scientific-report.md#what-got-worse)).
- **Old parts are forecast too optimistically.** Beyond 6,000 hours of work the bias in the final 72 hours was +29 h on development robots.
- **Outside the training range the promises break.** See the last row of the fleets. The [drift check](../operations.md) exists for this case.
- **It needs correct part ages.** A replacement that nobody records misleads it.

## Before using it on real robots

1. Log the channels the robot really has, with every replacement and its reason.
2. Run the model silently next to normal maintenance and compare forecasts with real failures.
3. Calibrate and retrain on that data. Compare again with replacement by age and with gradient boosting alone.
4. Only then let a forecast change a maintenance decision.
