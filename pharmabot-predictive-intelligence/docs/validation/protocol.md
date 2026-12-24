# Validation protocol

PPI-1100 and PPI-1200. Written on 24 December 2026, before any candidate was compared. All
fleets are simulated.

The limits marked *directive* were set by the Technical Lead. The others are proposals and need
the same review as the results.

## Which robots are used for what

| Role | Seeds | Used to |
|---|---|---|
| Training | 1234, the version 2 fleet | Fit weights. Its 36 validation robots stop training early |
| Calibration | 3001 to 3006 | Fit corrections of the forecast, ranges and risk |
| Development | 3101 to 3105 | Compare methods and choose the champion, as often as needed |
| Final | Hash of the frozen protocol | Judge once |

The version 2 test robots and its shifted fleets (seeds 555 to 559) have already been reported.
They are scored again only after the freeze, to compare with the published numbers.

## Order of work

1. Methods and models are developed on calibration and development fleets.
2. The candidates, the SHA-256 of their files, the gates below and the fleet definitions are
   written to `benchmarks/validation/protocol.json`, committed and pushed.
3. The seed of every final fleet is taken from the SHA-256 of that file. Nobody can know these
   robots before the file is final, and any later change of the file changes the robots.
4. Every candidate is scored once on the final fleets. Whatever comes out is reported.

## Measurements

* Error is predicted minus true remaining life. Positive means too optimistic.
* *Final 72 hours*: windows of a part that fails less than 72 operating hours later.
* *Last 30 days*: windows of a part that fails before the 720 h cap.
* *Dangerous overestimate*: more than 48 h too optimistic in the final 72 hours.
* *Interval score*: width plus ten times the distance to a missed value, lower is better. Wide
  ranges and wrong ranges both score badly.
* Windows of one robot are not independent. Every confidence interval resamples whole robots, and
  two models are compared on the same resampled robots.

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
| Interval score | at most 2% above the champion | proposal |
| Every shifted fleet: coverage | 70% to 90%, no component under 60% | proposal |
| Every shifted fleet: bias in the final 72 hours | at most 15 h either way | proposal |
| Every shifted fleet: PR-AUC | at most 0.01 below the champion | proposal |
| Time for one window, 95th percentile | 5 ms | proposal |
| Throughput with batches of 64 | 2,000 windows per second | proposal |
| Memory and file | 200 MB and 20 MB | proposal |

A component is judged when at least 100 of its lives end inside the evaluated fleet. With fewer,
the verdict is "not enough evidence" and the candidate is not promoted.

## Choosing the champion

1. Only candidates that pass every gate on the development fleets are eligible.
2. The most accurate one has the lowest mean absolute error in the last 30 days on new robots,
   the same criterion as in version 2.
3. A candidate is *equivalent* to it when the 95% interval of the paired difference stays below
   2 h, a quarter of a maintenance shift, which is the smallest step the planner knows.
4. Among the equivalent ones, the fastest for a single window is chosen. The kind of model plays
   no part.

If nobody passes, there is no new champion and the best result is reported as it is.
