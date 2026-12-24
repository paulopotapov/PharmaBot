# Model card: unusual behaviour

Everything here is measured on simulated robots.

| | |
|---|---|
| Task | Say whether the last 6 hours differ from the robot's own previous 42, and which channel shows it |
| Input | 29 channels over 48 operating hours |
| In production | Autoencoder, trained only on hours without a fault |
| Output | A score, where 1 is the alert limit, and the channel that contributes most |
| Not for | Naming the cause. It points at a signal, and a technician finds the reason |

## Results on robots it has not seen

<!-- table:anomalies -->
| Method | PR-AUC | Precision | Recall | F1 | False alarm rate |
|---|---:|---:|---:|---:|---:|
| **Autoencoder** | 0.902 | 0.79 | 0.86 | 0.82 | 0.42% |
| PCA | 0.844 | 0.80 | 0.77 | 0.78 | 0.37% |
| Per-channel z-score | 0.666 | 0.74 | 0.60 | 0.66 | 0.40% |
| Isolation forest | 0.086 | 0.08 | 0.03 | 0.04 | 0.70% |
<!-- end -->

The limit is set on validation robots for about 0.5% false alarms.

## Faults found, by type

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

Severity ranges from barely visible to severe, and about a third of the faults come and go. Brake drag was left out of all development, so its row shows what happens with a problem nobody planned for.

## Behaviour worth knowing

- **Slow wear does not trigger it.** Wear is the job of the [remaining-life model](prognosis-model.md).
- **A fault that lasts longer than two days becomes the new normal**, because the robot is compared with its own recent past.
- **Missing or stuck sensors** are reported as sensor problems and left out of the score.

## Known weaknesses

- Simulated faults are cleaner than real ones.
- One fault at a time was simulated.
- The false alarm rate is per robot and hour, so a large fleet would see false alarms daily. An alert therefore opens only after three unusual hours in a row.
