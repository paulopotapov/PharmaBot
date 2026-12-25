# AI benchmark report

Every table is written by [`report.py`](../../benchmarks/report.py) from measured files. Nothing is typed by hand. **All robots are simulated.**

Models called *varied robots* belong to PPI-1200: half of their training robots had other work, other temperatures or older parts, and their forecasts are corrected near a failure. All others are the models of release 2.0.0, unchanged, on the same robots as before. The [report of that release](../../benchmarks/archive/v2.0.0/benchmark-report.md) is archived.

**These robots no longer decide anything.** They have been reported before. The new model was chosen on other robots and judged once on robots made after it was frozen. That evaluation, with its uncertainty, is in the [scientific report](../validation/scientific-report.md).

## Method

| Question | How it is answered |
|---|---|
| Which model predicts remaining life best? | 11 methods and 2 averages of release 2.0.0 and the new model, scored on 36 robots none has seen |
| Is the ranking luck? | Each network of release 2.0.0 trained three times with different seeds |
| Does it survive other conditions? | Five fleets of 40 robots, each with its own simulator seed |
| Can an explanation be trusted? | Shares must add up, and restoring the top input must matter most |
| What does it cost to serve? | One processor thread and real windows, each model in its own process. The time counts one window per call, the throughput 64 |
| Is it worth it? | One simulated year under three maintenance policies, tuned on other robots |

## 1. Remaining life

<!-- table:life -->
| Model | MAE (h) | RMSE (h) | Median error (h) | Bias under 72 h (h) | 80% range holds | PR-AUC | Precision | Recall | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GRU and boosting, weighted by component, varied robots** | 67.6 | 91.9 | 49.1 | +2.9 | 77.9% | 0.949 | 0.88 | 0.86 | 0.87 | 0.0095 | 0.0011 |
| Networks and boosting averaged | 71.8 | 97.7 | 51.6 | +21.2 | 81.7% | 0.941 | 0.88 | 0.84 | 0.86 | 0.0101 | 0.0013 |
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

Errors count only parts with less than 30 days left. The two age-based rows use no sensors.

<!-- table:alarms -->
| Model | Failures | Warned a day ahead | Median warning (h) | False alarms per robot and month |
|---|---:|---:|---:|---:|
| **GRU and boosting, weighted by component, varied robots** | 501 | 99.6% | 158 | 0.02 |
| Networks and boosting averaged | 501 | 99.6% | 151 | 0.03 |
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

**Reading it.** Sensors make the big difference: the age-based methods are several times worse. Among the methods that use sensors the gap is small. Averaging different kinds of model helps more than choosing a more complex network. Every model of release 2.0.0 is optimistic in the last three days. The new one is not, because its table corrects that. On these 36 robots it also has the lowest error, 67.6 h, and its range holds 77.9% of the time. The final evaluation found 66.0 h and 80.2% on 1,000 robots.

## 2. Repeated trainings

Networks of release 2.0.0. Only mean and spread were kept, not the single runs ([F-25](../technical-debt.md)).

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

## 3. Other conditions

The production model:

<!-- table:conditions -->
| Fleet | MAE, last 30 days (h) | Bias under 72 h (h) | PR-AUC | 80% range holds | Warned a day ahead | False alarms per robot and month |
|---|---:|---:|---:|---:|---:|---:|
| New robots, same conditions | 63.0 | +1.1 | 0.952 | 81.0% | 99.8% | 0.02 |
| New robots, months later | 69.1 | +10.0 | 0.936 | 76.5% | 96.3% | 0.05 |
| 35% more work | 68.3 | -1.4 | 0.953 | 77.7% | 99.7% | 0.07 |
| Site 8 °C warmer | 65.3 | -3.0 | 0.959 | 81.3% | 100.0% | 0.04 |
| Five times more sensor trouble | 69.3 | +1.4 | 0.948 | 78.7% | 99.7% | 0.06 |
<!-- end -->

Error in the last 30 days, in hours, for every model that can be deployed:

<!-- table:conditions-models -->
| Model | New robots, same conditions | New robots, months later | 35% more work | Site 8 °C warmer | Five times more sensor trouble |
|---|---:|---:|---:|---:|---:|
| GRU and boosting, weighted by component, varied robots | 63.0 | 69.1 | 68.3 | 65.3 | 69.3 |
| Networks and boosting averaged | 68.1 | 77.2 | 93.9 | 78.8 | 73.6 |
| Networks averaged | 70.2 | 79.9 | 95.8 | 81.5 | 75.3 |
| GRU | 74.9 | 87.2 | 96.9 | 85.1 | 79.6 |
| Gradient boosting | 70.5 | 81.4 | 93.4 | 79.7 | 76.5 |
| LSTM with physics loss | 77.0 | 86.9 | 100.4 | 90.9 | 79.3 |
| LSTM | 75.9 | 86.0 | 99.5 | 94.0 | 80.5 |
| Transformer | 76.4 | 83.1 | 103.5 | 89.5 | 82.1 |
| Temporal convolutional network | 75.8 | 84.4 | 99.4 | 89.2 | 81.9 |
| Weibull survival network | 78.1 | 92.4 | 105.2 | 94.1 | 84.6 |
<!-- end -->

The target for the 80% range is 80%, within 5 points. With 40 robots per fleet these numbers move by several points from one draw to the next. The [final evaluation](../validation/scientific-report.md#changed-fleets) repeats them on 400 robots per fleet.

The new model has the lowest error on all five fleets. With 35% more work it is 68.3 h instead of the 93.9 h of the release 2.0.0 champion, because such robots were part of its training. In the older fleet it is still 10 h too optimistic near a failure, and it warns of fewer failures there than in the others.

## 4. Unusual behaviour

<!-- table:anomalies -->
| Method | PR-AUC | Precision | Recall | F1 | False alarm rate |
|---|---:|---:|---:|---:|---:|
| **Autoencoder** | 0.902 | 0.79 | 0.86 | 0.82 | 0.42% |
| PCA | 0.844 | 0.80 | 0.77 | 0.78 | 0.37% |
| Per-channel z-score | 0.666 | 0.74 | 0.60 | 0.66 | 0.40% |
| Isolation forest | 0.086 | 0.08 | 0.03 | 0.04 | 0.70% |
<!-- end -->

<!-- table:faults -->
| Fault | Faulty hours found |
|---|---:|
| Left motor overload | 81.4% |
| Right motor misaligned | 95.0% |
| Caster impact | 91.7% |
| Weak battery cell | 67.0% |
| LiDAR overheating | 88.7% |
| Fan obstruction | 79.0% |
| Controller bus errors | 100.0% |
| Runaway process | 84.8% |
| Brake drag (never seen in development) | 72.1% |
<!-- end -->

## 5. Explanations

<!-- table:explanations -->
| Check | Result |
|---|---:|
| Explained windows | 200 |
| Largest gap between the shares and the prediction | 0.000 h |
| Life returned by restoring the top input | 424 h |
| Life returned by restoring another input | 16 h |
| Time for one explanation | 5 ms |
| Rank correlation with integrated gradients | 0.97 |
<!-- end -->

What drives a short forecast, on average:

<!-- table:drivers -->
| Component | Largest average shares |
|---|---:|
| Battery pack | Internal resistance 35%, State of health 31%, Voltage sag under load 25% |
| Left drive motor | Left motor vibration 61%, Left motor current 16%, Left motor temperature 16% |
| Right drive motor | Right motor vibration 56%, Right motor temperature 25%, Right motor current 17% |
| Caster wheels | Caster vibration 75%, Peak wheel impact 21%, How the robot is used 2% |
| LiDAR spindle | LiDAR spindle jitter 65%, LiDAR valid returns 29%, LiDAR temperature 5% |
| Cooling fan | Fan drive 62%, Fan speed 29%, Readings of other parts 9% |
| Motor controller | Controller bus errors 94%, Controller faults per hour 5%, Motor controller temperature 1% |
| Onboard computer | Readings of other parts 73%, Memory in use 11%, How the robot is used 8% |
<!-- end -->

Most reasons match the physics that was simulated, for example vibration for the motors. The onboard computer is the exception: the model leans on readings of other parts, probably because the cooling fan reacts to the same heat. An explanation describes the model and does not prove a cause.

## 6. Serving

<!-- table:speed -->
| Model | Median (ms) | 95th percentile (ms) | Windows per second | Memory (MB) | File (MB) |
|---|---:|---:|---:|---:|---:|
| Autoencoder | 0.02 | 0.02 | 506,696 | 13 | 0.2 |
| GRU | 0.09 | 0.15 | 24,516 | 20 | 0.2 |
| Weibull survival network | 0.09 | 0.12 | 24,544 | 21 | 0.2 |
| LSTM with physics loss | 0.09 | 0.12 | 28,233 | 22 | 0.2 |
| LSTM | 0.09 | 0.11 | 27,345 | 22 | 0.2 |
| Transformer | 0.10 | 0.13 | 32,463 | 21 | 0.6 |
| Temporal convolutional network | 0.10 | 0.12 | 15,445 | 18 | 0.3 |
| Gradient boosting | 0.27 | 0.30 | 8,667 | 73 | 7.1 |
| GRU and boosting, weighted by component, varied robots | 0.44 | 0.56 | 6,046 | 81 | 7.5 |
| Networks averaged | 0.53 | 0.58 | 4,260 | 28 | 1.8 |
| Networks and boosting averaged | 0.92 | 1.02 | 2,756 | 87 | 8.9 |
<!-- end -->

An average runs all its members, so it costs about as much as their sum. The time of one window and the throughput answer different questions: a call has a fixed cost that 64 windows share. The [verification report](../validation/verification-report.md#7-speed-why-latency-and-throughput-did-not-fit-together) explains how both were measured in release 2.0.0.

The new model needs about half the time of the average of seven and answers twice as many windows per second. Every value is the fastest of five rounds. The test machine shares its processor with others, which has made the same measurement up to twice as slow. Compare models within one table, not between tables.

## 7. Maintenance policies

120 robots for one simulated year, per robot. Each rule was tuned on other robots.

<!-- table:policies -->
| Policy | Rule | Failures | Parts | Planned stops | Availability | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Repair after a failure | Wait for the failure | 29.1 | 29.1 | 0.0 | 92.03% | €36,645 ± 1,579 |
| Replace by age | At 70% of the typical life | 12.0 | 41.6 | 28.7 | 94.09% | €33,176 ± 1,435 |
| Replace when predicted | Under 168 h of predicted life, or 90% risk | 0.0 | 31.4 | 30.9 | 97.17% | €19,322 ± 1,159 |
<!-- end -->

Costs use assumed prices: €40 per hour stopped, 8 hours for a planned stop, 24 hours for a failure and €300 per part. Change them on the maintenance page and the ranking may change. The ± is the spread between three simulated fleets.

The first two rules use no model. They still differ slightly from the report of release 2.0.0, because all robots of a run draw from one stream of random numbers.

## What these numbers do not show

- **Nothing about real robots.** Training and test data come from the same equations.
- The simulator has one fault at a time, and constants that were chosen by hand.
- The policy comparison assumes a technician and a part are always there. Twelve predictive rules were tried on 20 robots each, so luck plays a part in which one is best. It has the longest limit that was tried, 168 h, and an even longer one might do better. Simulated parts wear out quickly, which makes waiting for failures look worse than it would with longer-lived parts.

## Repeat it

```sh
make train        # the new model, into machine-learning/build
make benchmarks   # sections 3, 5, 6 and 7
make docs         # writes the tables
```

The models of release 2.0.0 are trained with the code of that release ([how](../validation/verification-report.md#10-repeat-it)). Raw results are in [`benchmarks/results`](../../benchmarks/results) and [`registry.json`](../../machine-learning/artifacts/registry.json).
