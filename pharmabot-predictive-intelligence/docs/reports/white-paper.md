# Predicting wear in a fleet of delivery robots

Technical white paper. **All results come from simulated robots.**

## Summary

A delivery robot that stops in a corridor costs more than one that is serviced overnight. This platform estimates, hour by hour, how much life is left in eight components, explains each estimate, and turns the estimates into a maintenance plan that fits technicians, stock and duty. A physics-based simulator stands in for the robots. A versioned telemetry contract lets real ones replace it.

Three results stand out:

1. Reading sensors beats replacing parts by age by a wide margin.
2. An average of different models beats every single one. No network on its own is clearly better than gradient boosting.
3. The forecasts are optimistic in the last three days, and lose accuracy when robots work harder than in training.

## 1. The problem

Repairing after a failure wastes robot hours. Replacing by age wastes good parts. Replacing on a forecast can beat both, but only if the forecast says how unsure it is, survives broken sensors, and leads to a plan somebody can carry out.

## 2. Simulated robots

Each component carries hidden damage *D* between 0 and 1. Every hour it grows by a random gamma-distributed step whose mean is

> *rate = quality of the part × stress × (1 + 2D²)*

Stress follows textbook laws: Arrhenius for temperature, Lundberg and Palmgren's cubic load for bearings, Archard's load times distance for wheels, and Coffin and Manson's squared swing for thermal cycling [1–4]. The last factor makes worn parts wear faster.

Sensors never show *D*. They mix it with load, room temperature, an offset per robot and noise. They also stick, drift, drop out and spike. Details are in the [dataset card](../cards/dataset.md).

## 3. From message to feature

One function cleans telemetry for training and for serving: samples go on an hourly grid, impossible and stuck readings become missing, and short gaps are filled with the last good value. A test sends the same telemetry through both paths and compares the result. The share of missing readings is itself an input, so the model can learn to be careful.

## 4. Remaining life

The input is 48 hours of 38 features. The output is the remaining life of eight components, capped at 720 hours, and the risk of failure within 7 days.

Six networks were compared (LSTM, GRU, temporal convolution, Transformer, LSTM with a physics loss, and a Weibull survival network) with gradient boosting, a random forest, linear regression and two methods that use only age.

**Censoring.** A part replaced early never shows its true life *y*, only that it is at least *y*. The loss is zero while the prediction is above that bound.

**Physics loss.** For two windows 24 hours apart, predicted life must not rise, and must fall by the hours that passed.

**Ranges.** Quantiles of validation errors are taken twice: over all parts, and over parts that really are close to the end. The wider one is used. An [audit](../audit/PPI-000-technical-audit.md) of version 1 showed why. Its 80% range held 82.8% of the time overall, but only 65.1% for parts in their last 30 days.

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

## 5. Unusual behaviour

Wear is slow and faults are sudden. An autoencoder learns how the last six hours of a healthy robot relate to its previous 42. What it cannot rebuild is unusual, and the channel with the largest error is shown.

<!-- table:anomalies -->
| Method | PR-AUC | Precision | Recall | F1 | False alarm rate |
|---|---:|---:|---:|---:|---:|
| **Autoencoder** | 0.902 | 0.79 | 0.86 | 0.82 | 0.42% |
| PCA | 0.844 | 0.80 | 0.77 | 0.78 | 0.37% |
| Per-channel z-score | 0.666 | 0.74 | 0.60 | 0.66 | 0.40% |
| Isolation forest | 0.086 | 0.08 | 0.03 | 0.04 | 0.70% |
<!-- end -->

## 6. Explanations

The players of a Shapley value [5] are the part's own readings, its age, how the robot is used, and everything else. With so few players every combination can be computed, so nothing is sampled. The baseline is an average robot with nearly new parts. The shares add up to the difference between that robot's estimate and this one.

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

Integrated gradients [6] rank the inputs of the LSTM in nearly the same order.

## 7. From forecast to plan

For part *i* replaced in shift *s*, the cost is the chance of failing before *s* times the cost of a failure, plus the healthy life thrown away. An integer program picks one shift per part and respects technicians, stock and the minimum number of robots on duty. Parts that do not fit are shown as open decisions.

<!-- table:policies -->
| Policy | Rule | Failures | Parts | Planned stops | Availability | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Repair after a failure | Wait for the failure | 28.9 | 28.9 | 0.0 | 92.09% | €36,382 ± 1,687 |
| Replace by age | At 70% of the typical life | 11.8 | 41.7 | 28.9 | 94.11% | €33,147 ± 1,029 |
| Replace when predicted | Under 168 h of predicted life, or 30% risk | 0.1 | 32.0 | 31.3 | 97.12% | €19,683 ± 1,273 |
<!-- end -->

Prices are assumptions, listed in the [benchmark report](benchmark-report.md#7-maintenance-policies).

## 8. Other conditions

<!-- table:conditions -->
| Fleet | MAE, last 30 days (h) | Bias under 72 h (h) | PR-AUC | 80% range holds | Warned a day ahead | False alarms per robot and month |
|---|---:|---:|---:|---:|---:|---:|
| New robots, same conditions | 68.1 | +21.5 | 0.943 | 82.8% | 99.2% | 0.01 |
| New robots, months later | 77.2 | +38.0 | 0.917 | 76.9% | 92.6% | 0.04 |
| 35% more work | 93.9 | +27.6 | 0.921 | 72.1% | 97.5% | 0.03 |
| Site 8 °C warmer | 78.8 | +21.3 | 0.938 | 78.1% | 99.8% | 0.03 |
| Five times more sensor trouble | 73.6 | +21.0 | 0.939 | 80.7% | 99.3% | 0.05 |
<!-- end -->

This is the most useful table for anyone planning a real deployment. Even inside a simulator, a fleet that works harder than the training fleet gets worse forecasts and ranges that are too narrow. The platform therefore compares live data with training data all the time and warns when they part.

## 9. What is missing

- Physical data. Nothing here says how a real robot wears.
- Faults that happen together, and failure modes nobody modelled.
- A better answer to the optimism near failure. Until then, plan with the lower end of the range.
- A test of the Google Cloud installation, and of the training service inside Kubernetes.

## References

1. G. Lundberg, A. Palmgren. *Dynamic Capacity of Rolling Bearings*. Acta Polytechnica, 1947.
2. J. F. Archard. *Contact and Rubbing of Flat Surfaces*. Journal of Applied Physics, 1953.
3. L. F. Coffin. *A Study of the Effects of Cyclic Thermal Stresses on a Ductile Metal*. Transactions of the ASME, 1954.
4. S. S. Manson. *Behavior of Materials Under Conditions of Thermal Stress*. NACA TN 2933, 1953.
5. S. M. Lundberg, S.-I. Lee. *A Unified Approach to Interpreting Model Predictions*. NeurIPS, 2017.
6. M. Sundararajan, A. Taly, Q. Yan. *Axiomatic Attribution for Deep Networks*. ICML, 2017.
