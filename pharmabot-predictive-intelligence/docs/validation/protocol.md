# Validation protocol

PPI-1100 and PPI-1200. First written on 24 December 2026 before any candidate was compared, and amended before the freeze ([what changed](#changes-before-the-freeze)). All fleets are simulated.

The limits marked *directive* were set by the Technical Lead. The others were proposals when the final evaluation ran. The project owner accepted them on 25 December 2026, after seeing the results. The Technical Lead has not reviewed them yet.

## Which robots are used for what

| Role | Seeds | Used to |
|---|---|---|
| Training | 1234, the version 2 fleet, and 1300 to 1309, robots with other work and other temperatures, half of them older | Fit weights. 66 of these 480 robots stop training early |
| Calibration | 3001, 3010 and 3011, 960 robots | Fit the correction of the forecast, the ranges and the risk scale |
| Trials | 3002 to 3006, 3014 and 3015 | Test whether busier, warmer or older robots should join the calibration. The product does not use them |
| Development | 3101 to 3105 | Compare methods and choose the champion, as often as needed |
| Final | Hash of the frozen protocol | Judge once |

The version 2 test robots and its shifted fleets (seeds 555 to 559) have already been reported. They are scored again only after the freeze, to compare with the published numbers.

## Order of work

1. Methods and models are developed on calibration and development fleets.
2. The candidates, the SHA-256 of their files, the gates below and the fleet definitions are written to [`protocol.json`](../../benchmarks/validation/protocol.json), committed and pushed.
3. The seed of every final fleet is taken from the SHA-256 of that file. Nobody can know these robots before the file is final, and any later change of the file changes the robots.
4. Every candidate is scored once on the final fleets. Whatever comes out is reported.

## Measurements

* Error is predicted minus true remaining life. Positive means too optimistic.
* *Final 72 hours*: windows of a part that fails less than 72 operating hours later.
* *Last 30 days*: windows of a part that fails before the 720 h cap.
* *Dangerous overestimate*: more than 48 h too optimistic in the final 72 hours.
* *Interval score*: width plus ten times the distance to a missed value, lower is better. Wide ranges and wrong ranges both score badly.
* Windows of one robot are not independent. Every confidence interval resamples whole robots, and two models are compared on the same resampled robots.

## Gates

| Gate | Limit | Source |
|---|---|---|
| Coverage of the 80% range, last 30 days, every component | 75% to 85% | directive |
| Mean bias in the final 72 hours | at most 5 h either way | directive |
| Mean bias in the final 72 hours, every component | at most 10 h either way | proposal |
| Failure detection, PR-AUC | at most 0.01 below the champion, at least 0.90 | directive: preserve |
| Failures announced a day ahead | at most 1 point below the champion, at least 97% | directive: preserve |
| False alarms | at most 0.10 per robot and month | proposal |
| Mean width of the range, last 30 days | at most 260 h | proposal |
| Interval score, all parts | at most 2% above the champion | proposal |
| Every shifted fleet: coverage | 70% to 90%, no component under 60% | proposal |
| Every shifted fleet: bias in the final 72 hours | at most 15 h either way | proposal |
| Every shifted fleet: PR-AUC | at most 0.01 below the champion | proposal |
| Time for one window, 95th percentile | 5 ms | proposal |
| Throughput with batches of 64 | 2,000 windows per second | proposal |
| Memory and file | 200 MB and 20 MB | proposal |

"At most 0.01 below" means that the whole 95% interval of the paired difference stays above that loss. The point estimate alone is not enough.

A component is judged when at least 100 of its lives end inside the evaluated fleet. With fewer, the verdict is "not enough evidence" and the candidate is not promoted.

The limits are read from [`gates.json`](../../mlops/pharmabot_mlops/gates.json), the same file that the platform uses.

## Choosing the champion

1. Only candidates that pass every gate on the development fleets are eligible.
2. The most accurate one has the lowest mean absolute error in the last 30 days on new robots, the same criterion as in version 2.
3. A candidate is *equivalent* to it when the 95% interval of the paired difference stays below 2 h, a quarter of a maintenance shift, which is the smallest step the planner knows.
4. Among the equivalent ones, the fastest for a single window is chosen. The kind of model plays no part. A mixture with weights per component runs the same models as the plain average of its members, so it is never faster and loses a tie.

If nobody passes, there is no new champion and the best result is reported as it is.

## Changes before the freeze

| Change | Reason |
|---|---|
| Half of the training robots work less or more than usual, on colder or warmer sites | On the development fleets, heavier use broke the ranges of the motors, and no recalibration repaired it |
| A quarter of the training robots are recorded only after 6,000 hours of work | When every robot begins with new parts, the only old parts a model sees are those that last. Parts older than 6,000 hours were forecast 95 h too optimistically in their final 72 hours |
| Calibration on 960 robots instead of 480 | Parts that fail rarely were up to 4 points off their target |
| The interval score counts all parts, not only those that failed within 30 days | Looking only at parts that failed punishes a range that admits the part may stay healthy |
| One more final fleet, 70% more work at 35 °C, reported and not judged | The heavier, the warmer and the later fleet now lie inside the conditions of the training |
| Larger final fleets, 1,000 robots and 400 in each changed fleet | With 400 and 150 robots a good model fails by bad luck about once in twenty times |
| Trees see rounded statistics | Finding F-22 of the [verification](verification-report.md) |
| Every time is the fastest of several rounds | Other work on the shared test machine made the same measurement up to twice as slow |
| The mixture that the rule chose was built as one file, and the comparison was repeated with that file | What gets frozen has to be what was compared |

Tried and dropped: older robots in the calibration as well. Old parts gained little (bias 22 h instead of 29 h), and on new robots the computer became 12 h too pessimistic.

The gate limits and the rule for choosing did not change. The rule for a tie in step 4 was added before the models of the new training robots were compared.

**One deviation.** The training command also prints errors on the 36 test robots of version 2. Those of the first new gradient boosting were seen before the freeze (error 71.2 h, bias +3.8 h, PR-AUC 0.942, range holds 79.2%). No choice was based on them. The final fleets are other robots.
