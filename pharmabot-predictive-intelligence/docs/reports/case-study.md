# Case study: PharmaBot Predictive Intelligence

A digital twin and predictive maintenance platform for hospital delivery robots. **Robots and data are simulated.**

![Digital twin](../images/twin.png)

## The question

Which robot needs work this week, on which part, why, and when is the best moment?

## What was built

| Area | Result |
|---|---|
| Digital twin | The robot in 3D from CAD, with every monitored part linked to its sensors and forecast |
| Simulator | Eight components that wear by physical laws, nine faults, four kinds of broken sensor |
| Models | 11 methods for remaining life, 2 averages of them, and 4 for unusual behaviour, compared on robots they never saw |
| Explanations | Which readings shortened the life of a part, in hours |
| Maintenance | Work orders, spare parts and a two-week plan |
| Operations | Containers, Kubernetes with autoscaling, a gate for new models, rollback, drift checks, dashboards |
| Robot connection | One telemetry contract with adapters for ROS 2 and VDA 5050, read-only |

## Three decisions that mattered

**Audit first.** Version 1 looked good on paper: its 80% ranges held 82.8% of the time. For parts that were really wearing out they held 65.1%. Healthy parts were hiding the problem. Version 2 judges ranges where a decision depends on them.

**Keep the simple baseline.** Gradient boosting matched every single network. That result stayed in the tables. Release 2.0.0 averaged it with six networks. The next model needs only one network beside it.

**Test where it should fail.** The models were also scored on fleets that work harder, run hotter, are older or have bad sensors. Release 2.0.0 lost accuracy there. Its successor learned from such robots and was judged on others that did not exist before it was finished.

## Results

<!-- table:summary -->
| Model | Mean error, last 30 days | Failure within 7 days, PR-AUC |
|---|---:|---:|
| **GRU and boosting, weighted by component, varied robots** | 67.6 h | 0.949 |
| Networks and boosting averaged | 71.8 h | 0.941 |
| Networks averaged | 73.0 h | 0.937 |
| GRU | 76.3 h | 0.924 |
| Gradient boosting | 76.5 h | 0.933 |
| LSTM with physics loss | 77.4 h | 0.918 |
| LSTM | 78.0 h | 0.916 |
| Transformer | 78.3 h | 0.926 |
| Temporal convolutional network | 80.0 h | 0.923 |
| Random forest | 81.6 h | 0.926 |
| Weibull survival network | 84.0 h | 0.923 |
| Linear (ridge) regression | 97.0 h | 0.892 |
| Replacement by age | 233.6 h | 0.161 |
| Weibull by age | 318.3 h | 0.179 |
<!-- end -->

Simulated year, per robot:

<!-- table:policies -->
| Policy | Rule | Failures | Parts | Planned stops | Availability | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Repair after a failure | Wait for the failure | 29.1 | 29.1 | 0.0 | 92.03% | €36,645 ± 1,579 |
| Replace by age | At 70% of the typical life | 12.0 | 41.6 | 28.7 | 94.09% | €33,176 ± 1,435 |
| Replace when predicted | Under 168 h of predicted life, or 90% risk | 0.0 | 31.4 | 30.9 | 97.17% | €19,322 ± 1,159 |
<!-- end -->

## What it does not prove

No physical robot was measured. The next step is to log a real fleet, run the models silently beside normal maintenance and compare.

[Benchmark report](benchmark-report.md) · [White paper](white-paper.md) · [Architecture](../architecture.md)
