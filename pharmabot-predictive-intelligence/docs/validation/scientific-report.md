# Scientific validation report

PPI-1200, tasks B to E. **All robots, readings and failures are simulated.** Nothing here was measured on a physical robot.

TODO-SUMMARY

<!-- table:final-targets -->
<!-- end -->

The worst case counts, not the average. "Version 2" is the champion of release 2.0.0 exactly as shipped, scored on the same robots.

## 1. How it was measured

The [protocol](protocol.md) was written before any candidate was compared. In short:

1. Methods were developed on calibration and development robots.
2. Candidates, gates and fleets were frozen in [`protocol.json`](../../benchmarks/validation/protocol.json) and pushed.
3. The seeds of the final robots come from the hash of that file, so nobody could know them earlier.
4. Every candidate was scored once.

**Robots are the sample, not windows.** The windows of one robot resemble each other, so every interval in this report resamples whole robots. Two models are always compared on the same resampled robots.

*Bias* is predicted minus true remaining life, in operating hours. Positive means too optimistic. *Error* is the mean absolute error of parts that fail within 30 days.

## 2. F-02: too optimistic shortly before a failure

### Where the optimism comes from

It is not a flaw of one model. Every forecast that is right on average is too optimistic for the parts that fail first.

Take two batteries with the same readings. One lasts 40 hours, the other 160. The best average answer is 100 hours for both. Look only at batteries in their final 72 hours and you see only the first one, 60 hours too optimistic.

Two things follow:

- **Better averages do not help.** Isotonic regression makes the forecast right on average for every raw value, and the bias grows.
- **A constant does not help either.** Subtracting 21 hours everywhere would damage forecasts far from a failure and leave the largest errors near it.

The only cure is to lean to the careful side exactly where a failure may be near. That has a price, and the table shows it: among parts that are told "less than 72 hours", the average one lasts longer than it was told.

### Corrections that were compared

All were fitted on calibration robots and applied to the version 2 hybrid. The last four columns are the bias on the changed fleets.

<!-- table:dev-corrections -->
| Correction of the version 2 hybrid | MAE (h) | Bias under 72 h (h) | Over 48 h too optimistic | Told under 72 h: bias (h) | Months later | 35% more work | 8 °C warmer | Sensor trouble |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| as trained | 70.7 | +18.9 | 14.6% | -5 | +29.2 | +31.5 | +22.4 | +21.7 |
| isotonic mean | 71.1 | +21.6 | 16.0% | -1 | +31.5 | +35.2 | +24.3 | +24.3 |
| inverse regression | 78.6 | +0.4 | 7.6% | -23 | +10.2 | +13.2 | +3.7 | +2.9 |
| quantile 0.40 | 73.0 | +10.7 | 9.3% | -11 | +20.0 | +23.5 | +13.4 | +13.1 |
| quantile 0.30 | 75.1 | +4.0 | 6.3% | -18 | +12.6 | +16.0 | +6.5 | +6.1 |
| leaning mean | 72.0 | -0.6 | 9.6% | -26 | +10.2 | +15.4 | +3.3 | +2.0 |
| leaning quantile | 76.0 | +0.4 | 8.7% | -24 | +10.9 | +15.7 | +4.1 | +3.0 |
| leaning mean, balanced | 68.9 | -0.7 | 9.6% | -26 | +10.2 | +15.4 | +3.3 | +2.0 |
| leaning quantile, balanced | 70.8 | +0.4 | 8.7% | -24 | +10.8 | +15.7 | +4.1 | +2.9 |
| life table | 69.9 | -0.5 | 7.3% | -25 | +9.5 | +14.1 | +2.9 | +1.9 |
<!-- end -->

*Isotonic mean* is the textbook calibration, the average true life behind the same forecast. *Inverse regression* reads that relation backwards. A *quantile* shows a fixed lower quantile everywhere. The *leaning* corrections remove the bias in the final 72 hours at the smallest squared error (mean) or absolute error (quantile), and the *balanced* ones let healthy parts count less. The *life table* is the last of these with extra weight on parts close to failure.

- **The optimism is confirmed**: +18.9 h on 400 new robots. The published +21.2 h came from 36.
- **The textbook calibration makes it worse**: +21.6 h.
- **A fixed quantile is too blunt.** It has to go down to 30% to stay within 5 hours, and then the error rises from 70.7 h to 75.1 h.
- **The life table is the best compromise.** The bias is gone, the error is no larger than before, and dangerous overestimates fall from 14.6% to 7.3%. The leaning mean has an error one hour smaller, but 9.6% dangerous overestimates.
- **The price:** parts that were told "less than 72 hours" lasted 25 hours longer than told, on average.
- **It is not enough when the conditions change.** On older robots version 2 stays about 10 hours too optimistic after the best of these corrections, on busier ones 13 to 15.

### The chosen correction

A *life table* per component gives every raw forecast the life to show. It minimises the absolute error under one condition: no mean error in the final 72 hours. The solution is a quantile of the true lives behind the same forecast,

> level = (1 − s × chance that such a part is in its final 72 hours) / 2

with one number *s* per component. Where no failure is near, the chance is zero and the forecast is the plain median. Code: [`calibration.py`](../../machine-learning/pharmabot_ml/calibration.py).

### Other ways to train

The same correction can be placed in the training instead. Each was trained and then scored without and with the life table:

<!-- table:dev-losses -->
| Model | MAE (h) | Bias under 72 h (h) | Over 48 h too optimistic | Corrected: MAE (h) | Bias (h) | Over 48 h | Bias with 35% more work (h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gru` | 77.8 | +17.2 | 16.3% | 76.8 | +0.2 | 9.2% | +11.7 |
| `gbm` | 72.5 | +20.2 | 15.0% | 72.6 | +0.6 | 7.8% | +24.3 |
| `survival` | 82.7 | +19.4 | 14.8% | 81.1 | +0.2 | 8.9% | +10.8 |
| `gru_asym2` | 77.4 | +7.1 | 10.5% | 76.9 | -0.1 | 8.6% | +13.3 |
| `gru_asym4` | 80.0 | -1.2 | 7.0% | 76.0 | -0.3 | 8.6% | +12.4 |
| `gru_near6` | 77.7 | +15.1 | 13.4% | 76.8 | +0.1 | 8.8% | +14.7 |
| `gru_quantiles:0.5` | 79.4 | +27.6 | 22.9% | 76.5 | -0.2 | 8.8% | +11.4 |
| `gru_quantiles:0.4` | 77.3 | +15.3 | 15.0% | 76.3 | -0.2 | 8.9% | +10.9 |
| `gru_quantiles:0.25` | 79.5 | -7.4 | 5.9% | 76.1 | -0.1 | 8.9% | +10.2 |
| `gbm_near6` | 72.2 | +18.9 | 13.4% | 72.4 | +1.0 | 7.8% | +24.7 |
| `gbm_near20` | 71.5 | +18.1 | 13.0% | 72.3 | +0.6 | 7.5% | +27.2 |
| `gbm_quantiles:0.5` | 78.5 | +20.7 | 15.1% | 76.5 | +0.9 | 7.6% | +23.3 |
| `gbm_quantiles:0.4` | 75.0 | +11.6 | 9.7% | 74.5 | +0.6 | 7.0% | +20.5 |
| `gbm_quantiles:0.25` | 76.9 | +2.3 | 5.3% | 73.3 | +0.4 | 6.2% | +14.7 |
| `survival:0.4` | 83.6 | +21.0 | 14.7% | 80.7 | -0.4 | 8.6% | +7.7 |
| `survival:0.3` | 82.9 | +11.3 | 8.6% | 78.6 | -0.4 | 8.5% | +7.1 |
| `gbm_more` | 69.4 | +17.2 | 12.9% | 69.3 | -0.2 | 7.0% | +21.1 |
| `gbm_varied` | 69.7 | +17.4 | 12.8% | 70.2 | +0.0 | 7.3% | +1.0 |
| `gru_varied` | 72.0 | +17.2 | 14.1% | 71.7 | -0.6 | 7.1% | -0.4 |
| `pair_varied` | 66.8 | +17.3 | 11.5% | 67.1 | -0.8 | 6.2% | -0.2 |
| `mixture_varied` | 66.1 | +16.7 | 10.9% | 66.5 | -0.7 | 5.9% | -0.1 |
<!-- end -->

`asym2` and `asym4` punish optimism two and four times harder. `near6` and `near20` give parts close to failure more weight. The number after `quantiles` or `survival` is the quantile that is shown. `gbm_more` learned from twice as many usual robots. *Varied robots* had other work, other temperatures and, in half of the cases, older parts.

- **Punishing optimism in training works, at a price.** `gru_asym4` reached a bias of -1.2 h on its own, but its error rose from 77.8 h to 80.0 h.
- **After the correction the special losses gain little.** The networks end between 76.0 h and 76.9 h, whatever they were trained with. Boosting ends between 72.3 h and 76.5 h, and plain boosting is among the best.
- **Quantile and survival models** need the same correction. No fixed quantile was unbiased for all of them, and in the end their errors are about the same or larger.
- **Varied robots change the most.** With 35% more work the corrected bias of boosting falls from +24.3 h to +1.0 h. Twice as many usual robots only brought it to +21.1 h.

The new model therefore keeps the plain losses, learns from varied robots and is corrected by the table.

### Old parts

In version 2 every training robot began with new parts and was recorded for 6,000 hours. The only old parts a model ever saw were therefore the ones that last, and it learned that old means healthy. These robots had worked for 6,000 hours before the recording:

<!-- table:dev-ages -->
| Bias in the final 72 h, by age of the part (h) | 0 to 2,000 h | 2,000 to 4,000 h | 4,000 to 6,000 h | 6,000 to 9,000 h | Oldest parts: failures announced a day ahead | New robots: range holds, weakest and strongest component | New robots: worst bias of a component (h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Version 2, recalibrated | -4.5 | +6.6 | +34.0 | +130.7 | 54% | 79% to 83% | -4.1 |
| New model, had it seen new parts only | -3.2 | +7.6 | +26.5 | +95.3 | 72% | 79% to 82% | -4.2 |
| **New model**, half of the varied robots older | -2.8 | +5.8 | +15.1 | +28.9 | 92% | 79% to 81% | -2.5 |
| The same, calibrated on older robots too | -4.2 | +2.9 | +11.1 | +22.3 | 92% | 80% to 84% | -11.9 |
| The same, with a table for parts over 5,000 h | -3.9 | +3.7 | +8.7 | +6.6 | 92% | 80% to 84% | -6.5 |
| Windows | 1,975 | 1,397 | 416 | 176 |  |  |  |
<!-- end -->

The last two columns are a check: a remedy for old parts must not harm robots that begin with new ones.

- **Training on older robots removed two thirds of the error** of the oldest parts. It is part of the new model.
- **Calibrating on older robots as well** helped them little and made the computer of new robots 12 hours too careful, outside the limit of 10. It was dropped.
- **A table of their own for old parts** would help most. The platform would need the age of the part where it reads the table, and more old robots to fill it. This is the next step, F-29 in the [debt register](../technical-debt.md).

**Old parts are therefore still forecast too optimistically.** Beyond 6,000 hours of work the bias in the final 72 hours is +29 h (95% interval 18 to 41 h), and 29% of these forecasts are more than 48 hours too optimistic, against 78% in version 2. Such parts are rare: 61 of 1,360 failures in a fleet that has worked for 6,000 to 9,000 hours, and none in a younger one.

Version 2 announced only 54% of these 61 failures a day ahead, although it announced more than 96% of all others. This was not known before. The new model announces 92% (95% interval 85% to 97%), which is still fewer than for younger parts.

### Thresholds for maintenance

Acting earlier is the cheapest protection, but it leaves a wrong number on the screen. The last column shows the same rule without the correction:

<!-- table:dev-thresholds -->
| Act when | Failures caught a day ahead | Median lead (h) | False alarms per robot and month | Caught without the correction |
|---|---:|---:|---:|---:|
| risk at least 0.15 | 99.9% | 200 | 0.176 | 99.9% |
| risk at least 0.3 | 99.8% | 175 | 0.072 | 99.8% |
| risk at least 0.5 | 99.6% | 153 | 0.023 | 99.6% |
| risk at least 0.7 | 99.0% | 131 | 0.006 | 99.0% |
| risk at least 0.9 | 94.6% | 97 | 0.001 | 94.6% |
| life below 24 h | 49.8% | 43 | 0.000 | 13.0% |
| life below 48 h | 80.0% | 59 | 0.000 | 55.0% |
| life below 72 h | 91.9% | 75 | 0.001 | 83.4% |
| life below 96 h | 96.7% | 91 | 0.001 | 94.3% |
| life below 120 h | 98.4% | 111 | 0.002 | 97.9% |
| life below 168 h | 99.6% | 156 | 0.020 | 99.6% |
| life below 240 h | 99.9% | 224 | 0.209 | 99.9% |
| lower end below 12 h | 42.6% | 41 | 0.000 | 38.3% |
| lower end below 24 h | 72.5% | 54 | 0.000 | 67.3% |
| lower end below 48 h | 93.6% | 79 | 0.001 | 93.3% |
| lower end below 72 h | 98.2% | 106 | 0.002 | 98.3% |
| lower end below 96 h | 99.3% | 133 | 0.009 | 99.3% |
| lower end below 120 h | 99.7% | 162 | 0.035 | 99.7% |
<!-- end -->

- **The risk is the better trigger.** It never had this bias. A limit of 50%, which the platform already uses for critical alerts, catches 99.6% of the failures a day ahead, with one false alarm per robot in about three and a half years.
- **The life is now usable too.** "Less than 72 hours left" catches 91.9%, against 83.4% without the correction.
- **The lower end of the range** works as a careful limit: under 72 hours it catches 98.2%.

No threshold repairs the number on the screen, so this is an addition to the correction and not a replacement for it.

## 3. F-01: ranges that hold for every component

The 70.2% of the battery in version 2 rests on 39 failures in 36 test robots, so chance alone moves it by about 6 points. On 400 development robots, with 561 battery failures, the same ranges held 76.2% of the time (95% interval 74.0% to 78.3%). The battery is the weakest component, but part of the 70.2% was bad luck.

The larger problem was hidden elsewhere. On robots with 35% more work, the range of the right drive motor held only 61% of the time.

Every kind of range below uses the corrected forecast of the new model. "Weakest to strongest" are the lowest and highest component.

<!-- table:dev-ranges -->
| Ranges | Holds (weakest to strongest component) | In the final 72 h | With 336 to 720 h left | Width (h) | Interval score, last 30 days (h) | Interval score, all parts (h) | Holds with 35% more work |
|---|---:|---:|---:|---:|---:|---:|---:|
| version 2 method on the raw forecast | 83% (82% to 84%) | 79% | 86% | 215 | 280 | 213 | 79% (74% to 83%) |
| split | 80% (76% to 94%) | 99% | 71% | 197 | 315 | 184 | 77% (74% to 95%) |
| by component | 80% (79% to 81%) | 99% | 71% | 197 | 310 | 181 | 78% (76% to 82%) |
| by component and forecast, version 2 rule | 83% (82% to 84%) | 80% | 87% | 215 | 281 | 216 | 79% (74% to 83%) |
| by component and forecast | 80% (79% to 81%) | 80% | 81% | 201 | 278 | 234 | 77% (72% to 81%) |
| by component and forecast, scaled | 80% (79% to 82%) | 78% | 83% | 201 | 279 | 215 | 76% (71% to 82%) |
| by component and true life | 79% (78% to 81%) | 83% | 79% | 193 | 290 | 176 | 76% (73% to 81%) |
| by member spread | 80% (79% to 81%) | 99% | 73% | 218 | 334 | 156 | 80% (78% to 81%) |
| conformal quantiles, gru | 81% (80% to 83%) | 97% | 74% | 235 | 352 | 165 | 76% (70% to 82%) |
| conformal quantiles, gbm | 81% (79% to 85%) | 91% | 79% | 252 | 361 | 147 | 76% (69% to 87%) |
| conformal quantiles, survival | 81% (79% to 84%) | 88% | 77% | 241 | 359 | 125 | 77% (69% to 86%) |
| life table | 80% (79% to 81%) | 79% | 82% | 198 | 288 | 176 | 76% (71% to 81%) |
| by component, mild shifts pooled | 80% (78% to 81%) | 99% | 71% | 197 | 310 | 180 | 78% (76% to 82%) |
| life table, mild shifts pooled | 80% (78% to 81%) | 79% | 81% | 197 | 288 | 175 | 76% (71% to 82%) |
| life table, widest of the mild shifts | 86% (84% to 90%) | 86% | 88% | 231 | 293 | 189 | 82% (77% to 90%) |
| life table, weighted by similarity | 81% (79% to 82%) | 79% | 82% | 200 | 288 | 175 | 79% (74% to 82%) |
<!-- end -->

The same comparison for the version 2 hybrid:

<!-- table:dev-ranges-before -->
| Ranges | Holds (weakest to strongest component) | In the final 72 h | With 336 to 720 h left | Width (h) | Interval score, last 30 days (h) | Interval score, all parts (h) | Holds with 35% more work |
|---|---:|---:|---:|---:|---:|---:|---:|
| version 2 method on the raw forecast | 83% (81% to 84%) | 78% | 87% | 226 | 294 | 228 | 73% (62% to 83%) |
| version 2, as shipped | 82% (76% to 86%) | 76% | 86% | 222 | 297 | 229 | 72% (61% to 84%) |
| split | 80% (76% to 93%) | 99% | 72% | 207 | 328 | 193 | 71% (61% to 94%) |
| by component | 80% (79% to 82%) | 99% | 72% | 207 | 322 | 191 | 73% (65% to 79%) |
| by component and forecast, version 2 rule | 83% (81% to 84%) | 79% | 87% | 227 | 294 | 227 | 73% (62% to 83%) |
| by component and forecast | 80% (79% to 82%) | 79% | 81% | 211 | 290 | 248 | 70% (60% to 79%) |
| by component and forecast, scaled | 80% (80% to 81%) | 77% | 84% | 211 | 292 | 225 | 70% (58% to 80%) |
| by component and true life | 80% (78% to 81%) | 84% | 79% | 204 | 304 | 185 | 71% (61% to 80%) |
| by member spread | 80% (78% to 82%) | 98% | 74% | 212 | 327 | 144 | 73% (66% to 81%) |
| conformal quantiles, gru | 81% (79% to 82%) | 97% | 73% | 234 | 358 | 167 | 73% (65% to 81%) |
| conformal quantiles, gbm | 81% (80% to 84%) | 91% | 79% | 253 | 359 | 146 | 74% (64% to 86%) |
| conformal quantiles, survival | 81% (78% to 84%) | 88% | 77% | 239 | 365 | 128 | 75% (66% to 85%) |
| life table | 80% (79% to 83%) | 79% | 82% | 208 | 302 | 186 | 68% (57% to 79%) |
| by component, mild shifts pooled | 80% (79% to 82%) | 99% | 72% | 207 | 322 | 190 | 72% (65% to 80%) |
| life table, mild shifts pooled | 81% (79% to 82%) | 79% | 82% | 208 | 302 | 185 | 69% (57% to 79%) |
| life table, widest of the mild shifts | 88% (86% to 92%) | 88% | 89% | 252 | 308 | 201 | 78% (66% to 90%) |
| life table, weighted by similarity | 81% (79% to 82%) | 79% | 83% | 211 | 302 | 185 | 72% (63% to 83%) |
<!-- end -->

*Split* uses one width for all parts, *by component* one for each component. *By component and forecast* has separate widths for every band of the forecast: under the *version 2 rule* they must hold for failing parts and for all parts, and *scaled* adjusts them on a second half of the robots. *By component and true life* holds for every band of the true life. *By member spread* widens where the models inside disagree. *Conformal quantiles* start from a model that predicts the quantiles itself. The last four rows prepare for changed robots.

- **One width for everybody fails.** Split conformal prediction holds 80% on average, but between 76% and 94% by component. One width per component repairs that and still misleads: it holds 99% in the final 72 hours and 71% when 336 hours or more are left.
- **The width has to follow the forecast.** The life table takes the 10% and the 90% quantile of the true lives behind the same forecast. It holds 79% to 81% for every component and 78% to 82% for every range of true life. Calibrating by component and true life scores as well. The table was preferred because forecast and range come from the same place and cannot contradict each other.
- **Quantile models also reach the target.** Over all parts they score better, 125 to 165 h against 176 h, because they recognise healthy parts better. For parts that fail within 30 days their ranges are a fifth wider, 235 to 252 h against 198 h, and score worse. The life table was chosen because maintenance is planned for parts that fail. This is a judgement, not a result.
- **No recalibration repairs foreign work.** With 35% more work the weakest component of version 2 held between 57% and 66%, whatever the method. Calibrating on slightly different robots changed little. The widest of six such calibrations held up to 92% on normal robots, which is too wide. Weighting by similarity gained 3 to 4 points, but it needs readings of the new fleet first.
- **Training on varied robots did repair it.** The same table on the new model holds 71% for the weakest component and 76% over all.

## 4. Which model

Every candidate has the same correction and the same kind of range, so only the models and their training robots differ.

<!-- table:dev-models -->
| Candidate | Models inside | MAE (h) | Against the hybrid (h, 95%) | PR-AUC | Bias under 72 h (h) | Range holds | 35% more work: MAE (h) | Bias (h) | Range holds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Version 2 as shipped | 7 | 70.7 |  | 0.942 | +18.9 | 82% (76% to 86%) | 93.8 | +31.5 | 72% (61% to 84%) |
| Networks and boosting averaged | 7 | 69.9 | +0.0 to +0.0 | 0.942 | -0.5 | 80% (79% to 83%) | 90.4 | +14.1 | 68% (57% to 79%) |
| Networks averaged | 6 | 71.7 | +1.7 to +1.9 | 0.936 | -0.4 | 80% (79% to 82%) | 92.1 | +12.7 | 69% (57% to 79%) |
| GRU and boosting averaged | 2 | 69.9 | -0.4 to +0.3 | 0.942 | -0.4 | 80% (79% to 82%) | 89.6 | +17.2 | 69% (56% to 83%) |
| Gradient boosting | 1 | 72.6 | +1.9 to +3.4 | 0.936 | +0.6 | 80% (79% to 84%) | 93.4 | +24.3 | 69% (54% to 82%) |
| GRU | 1 | 76.8 | +6.4 to +7.4 | 0.922 | +0.2 | 80% (79% to 81%) | 95.2 | +11.7 | 70% (60% to 80%) |
| best 2 | 2 | 69.9 | -0.4 to +0.3 | 0.942 | -0.4 | 80% (79% to 82%) | 89.6 | +17.2 | 69% (56% to 83%) |
| best 3 | 3 | 69.6 | -0.6 to -0.1 | 0.943 | -0.7 | 81% (79% to 82%) | 90.3 | +15.2 | 69% (56% to 80%) |
| best 4 | 4 | 69.5 | -0.6 to -0.2 | 0.942 | -0.6 | 80% (79% to 83%) | 90.8 | +15.8 | 68% (56% to 79%) |
| best 5 | 5 | 69.5 | -0.5 to -0.3 | 0.942 | -0.5 | 80% (79% to 83%) | 90.1 | +14.8 | 69% (57% to 79%) |
| best 6 | 6 | 69.6 | -0.4 to -0.2 | 0.943 | -0.4 | 80% (79% to 82%) | 90.0 | +14.1 | 69% (57% to 79%) |
| by component, single | 2 | 71.0 | +0.4 to +1.7 | 0.939 | -0.4 | 80% (79% to 82%) | 93.5 | +24.1 | 67% (54% to 82%) |
| by component, weights | 7 | 67.8 | -2.5 to -1.7 | 0.946 | -0.5 | 80% (79% to 82%) | 88.9 | +19.5 | 68% (54% to 80%) |
| by component, single, gru and gbm | 2 | 70.9 | +0.3 to +1.7 | 0.939 | -0.1 | 80% (79% to 82%) | 92.2 | +23.6 | 68% (54% to 82%) |
| by component, weights, gru and gbm | 2 | 69.0 | -1.4 to -0.4 | 0.944 | -0.3 | 80% (79% to 82%) | 89.8 | +20.4 | 68% (54% to 81%) |
| Networks and boosting averaged, varied robots | 7 | 66.3 | -4.2 to -3.1 | 0.951 | -0.5 | 80% (78% to 82%) | 70.7 | +1.5 | 76% (71% to 83%) |
| Networks averaged, varied robots | 6 | 67.4 | -3.1 to -1.9 | 0.948 | -0.5 | 80% (78% to 82%) | 72.1 | +1.7 | 76% (70% to 83%) |
| GRU and boosting averaged, varied robots | 2 | 67.1 | -3.4 to -2.1 | 0.951 | -0.8 | 80% (79% to 81%) | 71.1 | -0.2 | 76% (71% to 83%) |
| Gradient boosting, varied robots | 1 | 70.2 | -0.5 to +1.1 | 0.947 | +0.0 | 80% (79% to 82%) | 73.8 | +1.0 | 76% (72% to 83%) |
| GRU, varied robots | 1 | 71.7 | +1.1 to +2.5 | 0.939 | -0.6 | 80% (79% to 81%) | 76.1 | -0.4 | 76% (71% to 82%) |
| best 2, varied robots | 2 | 67.1 | -3.4 to -2.1 | 0.950 | -0.7 | 80% (78% to 82%) | 71.0 | +1.4 | 76% (71% to 82%) |
| best 3, varied robots | 3 | 66.4 | -4.1 to -2.9 | 0.951 | -0.7 | 80% (78% to 82%) | 70.6 | +1.9 | 76% (71% to 82%) |
| best 4, varied robots | 4 | 66.4 | -4.1 to -2.9 | 0.952 | -0.7 | 80% (78% to 82%) | 70.6 | +1.2 | 76% (71% to 83%) |
| best 5, varied robots | 5 | 66.4 | -4.1 to -3.0 | 0.951 | -0.6 | 80% (79% to 82%) | 70.7 | +1.5 | 76% (71% to 83%) |
| best 6, varied robots | 6 | 66.0 | -4.5 to -3.3 | 0.952 | -0.6 | 80% (78% to 82%) | 70.5 | +1.3 | 76% (71% to 83%) |
| by component, single, varied robots | 3 | 68.0 | -2.6 to -1.2 | 0.946 | -0.8 | 80% (79% to 82%) | 72.6 | -0.0 | 76% (72% to 81%) |
| by component, weights, varied robots | 7 | 65.2 | -5.4 to -4.1 | 0.954 | -0.6 | 80% (78% to 82%) | 69.4 | +0.9 | 76% (71% to 82%) |
| by component, single, gru and gbm, varied robots | 2 | 68.8 | -1.9 to -0.4 | 0.948 | -0.4 | 80% (79% to 81%) | 72.5 | +0.6 | 76% (72% to 82%) |
| GRU and boosting, weighted by component, varied robots | 2 | 66.5 | -4.1 to -2.8 | 0.952 | -0.7 | 80% (79% to 81%) | 70.5 | -0.1 | 76% (71% to 81%) |
<!-- end -->

- **The training robots matter more than the kind of model.** Every model that learned from the usual robots fails a gate on changed fleets, and every model that learned from varied robots passes. With 35% more work the errors are 69 to 76 h instead of 89 to 95 h.
- **Averages of different models win.** On varied robots all seven together have an error of 66.3 h, gradient boosting alone 70.2 h and the GRU alone 71.7 h.
- **Two models are nearly enough.** A GRU and gradient boosting, weighted by component, reach 66.5 h. All seven with weights reach 65.2 h, 1.3 h less (95% interval 1.1 to 1.5 h).
- **One model per component is not better than one average for all.** It has an error of 68.0 h, because it loses what the averaging gains.
- **Bias and ranges no longer depend on the model.** After the table, the bias of every candidate on varied robots is between -0.8 h and 0.0 h, and its ranges hold 80.2% to 80.5%.

Time, memory and file size of every candidate are in the [decision record](model-decision.md), together with the choice.

## 5. Final evaluation

<!-- table:final-fleets -->
<!-- end -->

### Bias and dangerous overestimates, by component

<!-- table:final-bias -->
<!-- end -->

<!-- table:final-percentiles -->
<!-- end -->

TODO-FINAL-BIAS

### Ranges, by component

<!-- table:final-coverage -->
<!-- end -->

### Ranges, by true life left

<!-- table:final-ranges -->
<!-- end -->

TODO-FINAL-RANGES

### Changed fleets

<!-- table:final-shift -->
<!-- end -->

TODO-FINAL-SHIFT

### All candidates

<!-- table:final-models -->
<!-- end -->

<!-- table:final-gates -->
<!-- end -->

## 6. How many robots a gate needs

A gate can be wrong twice: it can stop a good model because a small fleet was unlucky, and it can let a bad one through. 200 fleets of every size were drawn from the development robots and judged with the real limits. The table shows how often each model passes:

<!-- table:gate-power -->
| Robots, and in each shifted fleet | Version 2 as shipped | GRU and boosting, weighted by component, varied robots | Gradient boosting, varied robots | Networks and boosting averaged |
|---|---:|---:|---:|---:|
| 40 and 40 | 0% | 0% | 0% | 0% |
| 100 and 40 | 0% | 0% | 0% | 0% |
| 200 and 80 | 0% | 94% | 58% | 2% |
| 400 and 150 | 0% | 100% | 78% | 2% |
| 600 and 200 | 0% | 100% | 82% | 0% |
| 1000 and 400 | 0% | 100% | 90% | 0% |
<!-- end -->

- **40 robots, the old size, cannot decide anything.** Too few parts of every component fail, and the gate answers "not enough evidence".
- **400 robots, and 150 in each changed fleet, are enough for a clearly good model.** The new model always passed, version 2 never. The platform uses this size.
- **Recalibrating version 2 does not save it.** It fails on changed fleets in 97% of the draws or more.
- **Close to a limit luck still decides.** For the computer, gradient boosting alone is about 7.5 h too optimistic, and the limit is 10 h. With 400 robots it is stopped in more than one draw out of five.

## 7. What this does not show

- **Nothing about real robots.** Training, calibration and test robots come from the same equations. Real errors will be larger.
- **The calibration is generous.** It uses 960 simulated robots, which no real fleet will offer soon. With 480 robots the ranges of rare failures were up to 4 points off.
- **A range has a ceiling.** Forecasts stop at 720 hours. Where more than one part in ten outlives them, the range reaches the ceiling and only its lower end says something.
- **The conditions of the changed fleets are now inside the training range.** 35% more work and 30 °C are no longer foreign to the new model. The fleet with 70% more work at 35 °C is, and it is reported without a gate.
TODO-LIMITS

## 8. Repeat it

```sh
cd machine-learning
python -m pharmabot_ml.cli train gbm            # and every other candidate, see the protocol
cd ..
V=benchmarks/validation
python $V/fleets.py                             # simulates and scores the study fleets once
python $V/variants.py gru_asym2                 # and the other losses
python $V/develop.py point
python $V/develop.py thresholds gbm_varied
python $V/develop.py ranges gbm_varied
python $V/develop.py costs                      # on a machine that does nothing else
python $V/develop.py models                     # ends with the choice
python $V/power.py gbm_varied
python $V/final.py                              # after deleting results/validation/final
```

Raw results are in [`benchmarks/results/validation`](../../benchmarks/results/validation). The sums per robot in `final/*.npz` are enough to repeat every mean and interval of section 5.
