# AI benchmark report

Every table is written by [`report.py`](../../benchmarks/report.py) from measured files. Nothing is typed by hand. **All robots are simulated.**

## Method

| Question | How it is answered |
|---|---|
| Which model predicts remaining life best? | 11 methods and 2 averages of them, trained on the same robots and scored on robots none has seen |
| Is the ranking luck? | Each network trained three times with different seeds |
| Does it survive other conditions? | Five new fleets, each with its own simulator seed |
| Can an explanation be trusted? | Shares must add up, and restoring the top input must matter most |
| What does it cost to serve? | One processor thread, one window at a time, each model in its own process |
| Is it worth it? | One simulated year under three maintenance policies, tuned on other robots |

## 1. Remaining life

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

Errors count only parts with less than 30 days left. The two age-based rows use no sensors.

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

**Reading it.** Sensors make the big difference: the age-based methods are several times worse. Among the methods that use sensors the gap is small. Averaging different kinds of model helps more than choosing a more complex network. Every model is optimistic in the last three days.

## 2. Repeated trainings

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
| New robots, same conditions | 68.1 | +21.5 | 0.943 | 82.8% | 99.2% | 0.01 |
| New robots, months later | 77.2 | +38.0 | 0.917 | 76.9% | 92.6% | 0.04 |
| 35% more work | 93.9 | +27.6 | 0.921 | 72.1% | 97.5% | 0.03 |
| Site 8 °C warmer | 78.8 | +21.3 | 0.938 | 78.1% | 99.8% | 0.03 |
| Five times more sensor trouble | 73.6 | +21.0 | 0.939 | 80.7% | 99.3% | 0.05 |
<!-- end -->

Error in the last 30 days, in hours, for every model that can be deployed:

<!-- table:conditions-models -->
| Model | New robots, same conditions | New robots, months later | 35% more work | Site 8 °C warmer | Five times more sensor trouble |
|---|---:|---:|---:|---:|---:|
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

The target for the 80% range is 80%, within 5 points. The first fleet meets it. The fleets where the range falls short are the ones to worry about in practice, and heavier use is the clearest.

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
| Life returned by restoring the top input | 457 h |
| Life returned by restoring another input | 23 h |
| Time for one explanation | 42 ms |
| Rank correlation with integrated gradients | 0.96 |
<!-- end -->

What drives a short forecast, on average:

<!-- table:drivers -->
| Component | Largest average shares |
|---|---:|
| Battery pack | Voltage sag under load 34%, Internal resistance 30%, State of health 23% |
| Left drive motor | Left motor vibration 63%, Left motor temperature 19%, Left motor current 9% |
| Right drive motor | Right motor vibration 50%, Right motor temperature 32%, Right motor current 14% |
| Caster wheels | Caster vibration 85%, Peak wheel impact 10%, Readings of other parts 4% |
| LiDAR spindle | LiDAR spindle jitter 75%, LiDAR valid returns 20%, LiDAR temperature 5% |
| Cooling fan | Fan drive 63%, Fan speed 35%, How the robot is used 1% |
| Motor controller | Controller bus errors 84%, Controller faults per hour 9%, Motor controller temperature 7% |
| Onboard computer | Readings of other parts 66%, Memory in use 15%, Computer load 9% |
<!-- end -->

Most reasons match the physics that was simulated, for example vibration for the motors. The onboard computer is the exception: the model leans on readings of other parts, probably because the cooling fan reacts to the same heat. An explanation describes the model and does not prove a cause.

## 6. Serving

<!-- table:speed -->
| Model | Median (ms) | 95th percentile (ms) | Windows per second | Memory (MB) | File (MB) |
|---|---:|---:|---:|---:|---:|
| Autoencoder | 0.02 | 0.02 | 538,759 | 11 | 0.2 |
| GRU | 0.07 | 0.10 | 26,180 | 34 | 0.2 |
| LSTM with physics loss | 0.07 | 0.10 | 29,041 | 41 | 0.2 |
| LSTM | 0.07 | 0.09 | 30,779 | 40 | 0.2 |
| Weibull survival network | 0.07 | 0.13 | 23,800 | 34 | 0.2 |
| Temporal convolutional network | 0.10 | 0.15 | 13,349 | 28 | 0.3 |
| Transformer | 0.11 | 0.15 | 35,687 | 37 | 0.6 |
| Gradient boosting | 0.20 | 0.25 | 18,397 | 73 | 7.1 |
| Networks averaged | 0.45 | 0.51 | 4,560 | 52 | 1.8 |
| Networks and boosting averaged | 0.72 | 0.76 | 3,612 | 108 | 8.9 |
<!-- end -->

The hybrid runs all its members, so it costs about as much as their sum. It is still under a millisecond per robot. On very small hardware, a single GRU is ten times faster for a few hours more error.

## 7. Maintenance policies

120 robots for one simulated year, per robot. Each rule was tuned on other robots.

<!-- table:policies -->
| Policy | Rule | Failures | Parts | Planned stops | Availability | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Repair after a failure | Wait for the failure | 28.9 | 28.9 | 0.0 | 92.09% | €36,382 ± 1,687 |
| Replace by age | At 70% of the typical life | 11.8 | 41.7 | 28.9 | 94.11% | €33,147 ± 1,029 |
| Replace when predicted | Under 168 h of predicted life, or 30% risk | 0.1 | 32.0 | 31.3 | 97.12% | €19,683 ± 1,273 |
<!-- end -->

Costs use assumed prices: €40 per hour stopped, 8 hours for a planned stop, 24 hours for a failure and €300 per part. Change them on the maintenance page and the ranking may change. The ± is the spread between three simulated fleets.

## What these numbers do not show

- **Nothing about real robots.** Training and test data come from the same equations.
- The simulator has one fault at a time, and constants that were chosen by hand.
- The policy comparison assumes a technician and a part are always there. The best predictive rule was also the most careful one tried, so an even earlier one might do better. Simulated parts wear out quickly, which makes waiting for failures look worse than it would with longer-lived parts.

## Repeat it

```sh
make train        # every model, about 45 minutes on 4 cores
make benchmarks   # sections 3, 5, 6 and 7
make docs         # writes the tables
```

Raw results are in [`benchmarks/results`](../../benchmarks/results) and [`registry.json`](../../machine-learning/artifacts/registry.json).
