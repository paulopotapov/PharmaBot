# Model card

Everything here is measured on simulated robots.

## What the models do

| Task | Input | Output |
|---|---|---|
| Prognosis | Last 48 operating hours of 19 channels, plus the age of 6 parts | Remaining useful life (RUL) per part with an 80% interval, and the probability of failing within 7 days |
| Anomaly detection | The same window without the ages | A score, and the channel that explains most of it |

RUL is capped at 720 hours. Above that the interface says "30+ days".

## Data

The [simulator](../telemetry-simulator/pharmabot_sim/physics.py) runs 240 robots for 6,000 operating hours. Wear is a random process whose speed follows known stress laws: Arrhenius for temperature, Lundberg-Palmgren for bearings, Archard for wheels. Each part has its own hidden wear rate. Sensors never expose wear directly. They mix it with load, room temperature, an offset per robot and noise.

Robots are split, not windows: 70% for training, 15% for validation and 15% for testing. No test robot appears in training, and normalisation uses training robots only.

## Prognosis

| Model | Error, last 30 days (h) | RMSE, last 30 days (h) | PR-AUC, 7 days | Interval coverage |
|---|---:|---:|---:|---:|
| **Hybrid** (in production) | 70.2 | 93.5 | 0.942 | 82.8% |
| Gradient boosting | 70.1 | 94.5 | 0.937 | 83.8% |
| Ensemble (LSTM, LSTM with physics, Transformer) | 73.5 | 97.4 | 0.937 | 82.7% |
| LSTM with physics-informed loss | 74.9 | 98.9 | 0.930 | 82.7% |
| LSTM | 76.2 | 101.1 | 0.931 | 82.1% |
| Transformer | 78.5 | 104.3 | 0.927 | 83.0% |
| Ridge regression | 91.3 | 116.3 | 0.891 | 84.7% |
| Replacement by age | 230.6 | 282.7 | 0.201 | 81.8% |

"Error, last 30 days" is the mean absolute error over windows where the part really has less than 720 hours left. This is when a decision has to be made, and averaging over healthy parts would hide mistakes.

What the comparison shows:

- Any model that looks at sensors is far better than replacing parts by age.
- Gradient boosting on simple window statistics beats every network on its own. If you had to keep one model, keep this one.
- The hybrid averages gradient boosting with the three networks. It won on validation robots (64.7 h against 66.9 h), which is why it is the champion. On test robots the two are level.
- The physics-informed loss tells the network that wear cannot reverse and that remaining life falls by exactly the hours that pass. It improved the LSTM by 1.3 h on this test set. One training run cannot tell whether that is more than chance.

Error by part for the hybrid: LiDAR 43 h, fan 61 h, right motor 70 h, left motor 71 h, casters 80 h, battery 81 h.

## Anomaly detection

| Method | PR-AUC | Faults found | False alarms |
|---|---:|---:|---:|
| **Autoencoder** (in production) | 0.855 | 84% | 0.9% |
| PCA | 0.680 | 65% | 0.9% |
| Per-channel z-score | 0.419 | 40% | 0.9% |

The autoencoder learns only from normal hours and sees how the last 6 hours differ from the robot's previous 42, so slow wear does not trigger it. Fault severity in the test set ranges from barely visible to severe. The threshold aims at 0.5% false alarms on validation robots.

## Limits

- The simulator and the training data share the same equations. Real robots will behave in ways it does not contain, so expect larger errors.
- Two faults at once, sensors that drift or fail, and firmware changes were not simulated.
- Intervals cover the error seen on validation robots. They do not cover a change in how the fleet is used.

## Before using it on real robots

1. Log the 19 channels, or the ones the robot really has, together with every replacement and its reason.
2. Run the models silently next to normal maintenance and compare forecasts with actual failures.
3. Retrain on that data and compare again with replacement by age and with gradient boosting.
4. Only then let a forecast change a maintenance decision.
