# Model card: remaining life

Everything here is measured on simulated robots.

| | |
|---|---|
| Task | How many operating hours each of 8 components has left, with an 80% range, and the chance that it fails within 7 days |
| Input | Last 48 operating hours: 29 channels, the age of the 8 components and the share of missing readings |
| In production | Average of six neural networks and gradient boosting, one ONNX file |
| Longest answer | 720 hours. Above that the interface says "30+ days" |
| Data | [Dataset card](dataset.md) |
| Not for | Safety decisions, robots without a parts register, or real robots before validation |

## Results on robots no model has seen

<!-- table:life -->
| Model | MAE (h) | RMSE (h) | Median error (h) | Bias under 72 h (h) | 80% range holds | PR-AUC | Precision | Recall | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Networks and boosting averaged** | 71.8 | 97.7 | 51.6 | +21.2 | 81.7% | 0.941 | 0.88 | 0.84 | 0.86 | 0.0101 | 0.0013 |
| Networks averaged | 73.0 | 99.4 | 52.6 | +20.8 | 81.5% | 0.937 | 0.88 | 0.84 | 0.86 | 0.0105 | 0.0013 |
| GRU | 76.3 | 104.0 | 55.4 | +18.5 | 82.3% | 0.924 | 0.86 | 0.83 | 0.84 | 0.0115 | 0.0010 |
| Gradient boosting | 76.5 | 104.4 | 54.8 | +23.9 | 81.8% | 0.933 | 0.87 | 0.83 | 0.85 | 0.0107 | 0.0014 |
| LSTM with physics loss | 77.4 | 104.2 | 57.0 | +19.3 | 82.6% | 0.918 | 0.86 | 0.82 | 0.84 | 0.0117 | 0.0016 |
| LSTM | 78.0 | 105.2 | 56.9 | +21.2 | 82.3% | 0.916 | 0.86 | 0.82 | 0.84 | 0.0120 | 0.0019 |
| Transformer | 78.3 | 105.9 | 57.6 | +17.1 | 82.6% | 0.926 | 0.86 | 0.82 | 0.84 | 0.0116 | 0.0019 |
| Temporal convolutional network | 80.0 | 107.6 | 58.4 | +27.2 | 82.0% | 0.923 | 0.86 | 0.81 | 0.84 | 0.0117 | 0.0019 |
| Random forest | 81.6 | 108.3 | 61.4 | +44.1 | 82.0% | 0.926 | 0.87 | 0.80 | 0.84 | 0.0117 | 0.0015 |
| Weibull survival network | 84.0 | 114.2 | 60.7 | +21.3 | 81.9% | 0.923 | 0.87 | 0.80 | 0.84 | 0.0115 | 0.0024 |
| Linear (ridge) regression | 97.0 | 121.2 | 83.6 | +74.3 | 84.0% | 0.892 | 0.87 | 0.71 | 0.78 | 0.0142 | 0.0055 |
| Replacement by age | 233.6 | 285.5 | 207.3 | +501.3 | 90.5% | 0.161 | 0.00 | 0.00 | 0.00 | 0.0450 | 0.0089 |
| Weibull by age | 318.3 | 375.6 | 301.2 | +601.7 | 89.3% | 0.179 | 0.00 | 0.00 | 0.00 | 0.0448 | 0.0085 |
<!-- end -->

All errors are over parts that really have less than 30 days left. That is when somebody has to decide, and averaging over healthy parts would hide mistakes. A positive bias means the model promises more life than there is. PR-AUC, precision, recall, F1, Brier and ECE describe the 7-day risk; precision and recall use the 50% limit that raises a critical alert.

### If somebody acted on every critical alert

<!-- table:alarms -->
| Model | Failures | Warned a day ahead | Median warning (h) | False alarms per robot and month |
|---|---:|---:|---:|---:|
| **Networks and boosting averaged** | 501 | 99.6% | 151 | 0.03 |
| Networks averaged | 501 | 99.4% | 149 | 0.04 |
| GRU | 501 | 99.2% | 159 | 0.09 |
| Gradient boosting | 501 | 99.8% | 154 | 0.11 |
| LSTM with physics loss | 501 | 99.6% | 151 | 0.06 |
| LSTM | 501 | 99.4% | 150 | 0.07 |
| Transformer | 501 | 99.0% | 152 | 0.06 |
| Temporal convolutional network | 501 | 99.2% | 155 | 0.06 |
| Random forest | 501 | 98.6% | 154 | 0.05 |
| Weibull survival network | 501 | 98.6% | 150 | 0.05 |
| Linear (ridge) regression | 501 | 92.6% | 152 | 0.07 |
| Replacement by age | 501 | 0.0% | 0 | 0.00 |
| Weibull by age | 501 | 0.0% | 0 | 0.00 |
<!-- end -->

"Warned a day ahead" is the share of failures with a critical alert at least 24 operating hours before. An alert is false when the part then lives longer than two weeks.

### Production model by component

<!-- table:components -->
| Component | MAE, last 30 days (h) | 80% range holds |
|---|---:|---:|
| LiDAR spindle | 47.7 | 89.7% |
| Motor controller | 51.8 | 81.6% |
| Onboard computer | 64.5 | 84.2% |
| Cooling fan | 71.2 | 81.1% |
| Right drive motor | 72.2 | 82.0% |
| Caster wheels | 76.7 | 83.9% |
| Left drive motor | 79.6 | 81.2% |
| Battery pack | 79.7 | 70.2% |
<!-- end -->

### Is the order of the networks luck?

Every network was trained three times with different random seeds.

<!-- table:seeds -->
| Model | Trainings | MAE, last 30 days (h) |
|---|---:|---:|
| GRU | 3 | 77.4 ± 0.9 |
| LSTM with physics loss | 3 | 77.9 ± 2.2 |
| LSTM | 3 | 78.8 ± 0.9 |
| Transformer | 3 | 78.5 ± 1.1 |
| Temporal convolutional network | 3 | 78.9 ± 1.0 |
| Weibull survival network | 3 | 85.5 ± 1.9 |
<!-- end -->

Differences smaller than the spread should not be read as an advantage.

## On other fleets

Same production model, new robots, conditions it was not tuned for:

<!-- table:conditions -->
| Fleet | MAE, last 30 days (h) | Bias under 72 h (h) | PR-AUC | 80% range holds | Warned a day ahead | False alarms per robot and month |
|---|---:|---:|---:|---:|---:|---:|
| New robots, same conditions | 68.1 | +21.5 | 0.943 | 82.8% | 99.2% | 0.01 |
| New robots, months later | 77.2 | +38.0 | 0.917 | 76.9% | 92.6% | 0.04 |
| 35% more work | 93.9 | +27.6 | 0.921 | 72.1% | 97.5% | 0.03 |
| Site 8 °C warmer | 78.8 | +21.3 | 0.938 | 78.1% | 99.8% | 0.03 |
| Five times more sensor trouble | 73.6 | +21.0 | 0.939 | 80.7% | 99.3% | 0.05 |
<!-- end -->

Heavier use hurts most: error grows, and the 80% range becomes too narrow. On older fleets the model is more optimistic near a failure and warns less often. The [drift check](../operations.md) exists for this case.

## How it was made

- **Split by robot.** 70% of the robots train, 15% validate and 15% test. Normalisation uses training robots only.
- **Early replacements** give a lower bound for the life, not a label. A network is only corrected when it predicts less than that bound.
- **Physics loss.** One LSTM also learns that wear does not reverse and that life falls by the hours that pass.
- **Choice.** The model with the lowest validation error is promoted. Test robots are reported and never used to choose.
- **Ranges** come from validation errors by component and predicted life. They must hold for parts that are wearing out, not only on average.
- **Risk** is rescaled on validation robots (Platt scaling).

## Known weaknesses

- **It is optimistic close to a failure.** See the bias column. Plan with the lower end of the range or with the risk, not with the middle value.
- **Battery ranges are too narrow.** They hold less often than 80%, as the table by component shows. Averages over all components hide it.
- **It knows the simulator.** Training and test robots share the same equations. Expect larger errors on real robots.
- **It needs correct part ages.** A replacement that nobody records misleads it.
- **Averaging helps, a single network does not.** Compared one to one, gradient boosting is as good as the networks.

## Before using it on real robots

1. Log the channels the robot really has, with every replacement and its reason.
2. Run the model silently next to normal maintenance and compare forecasts with real failures.
3. Retrain on that data. Compare again with replacement by age and with gradient boosting.
4. Only then let a forecast change a maintenance decision.
