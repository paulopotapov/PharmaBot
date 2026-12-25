# Decision record: the model for remaining life

| | |
|---|---|
| Status | Accepted by the project owner on 25 December 2026, together with the [limits](protocol.md#gates) marked *proposal* and the caution near a failure described under [consequences](#consequences). The Technical Lead has not reviewed it yet |
| Decision | Serve `mixture_varied`: a GRU and gradient boosting, weighted by component, trained on varied robots, with a life table for every component |
| Replaces | The average of six networks and gradient boosting of release 2.0.0 |
| Evidence | [Scientific report](scientific-report.md), simulated robots only |

## The question

Release 2.0.0 averages seven models. Is that complexity worth its cost once every model gets the same correction, the same ranges and the same training robots?

## The rule, written before the comparison

1. Only models that pass every gate on the development robots are eligible.
2. The most accurate one has the lowest error in the last 30 days on new robots.
3. Another one is *as good* when the whole 95% interval of the paired difference stays below 2 hours.
4. Among those that are as good, the fastest for a single window wins.

The kind of model plays no part. The rule is code, `choose` in [`develop.py`](../../benchmarks/validation/develop.py), so nobody has to interpret it.

## The candidates

Everything ran on one thread of the same machine. A mixture by component needs all models that it mixes, so it costs what their average costs. The one that won was then built as one file, and this file was measured and compared again.

*Best 2* to *best 6* are the best averages of that many models, searched on the calibration robots. *By component, single* picks one model for every component, and *weights* mixes them.

<!-- table:dev-costs -->
| Candidate | One window (ms) | 95th percentile (ms) | Windows per second | Memory (MB) | File (MB) | Gates failed |
|---|---:|---:|---:|---:|---:|---:|
| Networks and boosting averaged | 0.74 | 0.78 | 3,800 | 85 | 8.9 | distribution shift |
| Networks averaged | 0.44 | 0.49 | 3,701 | 28 | 1.8 | distribution shift |
| GRU and boosting averaged | 0.35 | 0.41 | 9,541 | 77 | 7.3 | distribution shift |
| Gradient boosting | 0.18 | 0.27 | 14,645 | 72 | 7.1 | near-failure bias, distribution shift |
| GRU | 0.06 | 0.09 | 27,792 | 20 | 0.2 | failure detection, distribution shift |
| best 2 | 0.35 | 0.41 | 9,541 | 77 | 7.3 | distribution shift |
| best 3 | 0.42 | 0.47 | 8,011 | 79 | 7.9 | distribution shift |
| best 4 | 0.52 | 0.61 | 6,554 | 82 | 8.1 | distribution shift |
| best 5 | 0.66 | 0.85 | 4,911 | 83 | 8.4 | distribution shift |
| best 6 | 0.72 | 0.91 | 3,126 | 85 | 8.6 | distribution shift |
| by component, single | 0.32 | 0.48 | 11,069 | 75 | 7.7 | distribution shift |
| by component, weights | 0.74 | 0.78 | 3,800 | 85 | 8.9 | distribution shift |
| by component, single, gru and gbm | 0.35 | 0.41 | 9,541 | 77 | 7.3 | distribution shift |
| by component, weights, gru and gbm | 0.35 | 0.41 | 9,541 | 77 | 7.3 | distribution shift |
| Networks and boosting averaged, varied robots | 0.79 | 0.88 | 2,839 | 87 | 9.1 | none |
| Networks averaged, varied robots | 0.50 | 0.57 | 5,189 | 28 | 1.8 | none |
| GRU and boosting averaged, varied robots | 0.35 | 0.55 | 9,489 | 79 | 7.5 | none |
| Gradient boosting, varied robots | 0.17 | 0.22 | 14,638 | 73 | 7.3 | none |
| GRU, varied robots | 0.06 | 0.08 | 27,624 | 20 | 0.2 | none |
| best 2, varied robots | 0.31 | 0.36 | 9,994 | 81 | 7.5 | none |
| best 3, varied robots | 0.43 | 0.48 | 8,335 | 82 | 8.1 | none |
| best 4, varied robots | 0.52 | 0.73 | 6,568 | 84 | 8.3 | none |
| best 5, varied robots | 0.62 | 0.66 | 4,869 | 84 | 8.6 | none |
| best 6, varied robots | 0.72 | 1.00 | 3,104 | 87 | 8.9 | none |
| by component, single, varied robots | 0.59 | 0.66 | 6,862 | 79 | 8.2 | none |
| by component, weights, varied robots | 0.79 | 0.88 | 2,839 | 87 | 9.1 | none |
| by component, single, gru and gbm, varied robots | 0.35 | 0.55 | 9,489 | 79 | 7.5 | none |
| GRU and boosting, weighted by component, varied robots | 0.30 | 0.36 | 9,086 | 80 | 7.5 | none |
<!-- end -->

## The choice

<!-- table:dev-choice -->
| Passes every gate | MAE (h) | Behind the most accurate (h, 95%) | As good | One window (ms) |
|---|---:|---:|---:|---:|
| by component, weights, varied robots | 65.2 |  | yes | 0.79 |
| best 6, varied robots | 66.0 | +0.6 to +1.1 | yes | 0.72 |
| Networks and boosting averaged, varied robots | 66.3 | +0.8 to +1.4 | yes | 0.79 |
| best 5, varied robots | 66.4 | +0.9 to +1.5 | yes | 0.62 |
| best 4, varied robots | 66.4 | +1.0 to +1.4 | yes | 0.52 |
| best 3, varied robots | 66.4 | +1.0 to +1.5 | yes | 0.43 |
| **GRU and boosting, weighted by component, varied robots** | 66.5 | +1.1 to +1.5 | yes | 0.30 |
| best 2, varied robots | 67.1 | +1.7 to +2.2 | no | 0.31 |
| GRU and boosting averaged, varied robots | 67.1 | +1.7 to +2.3 | no | 0.35 |
| Networks averaged, varied robots | 67.4 | +1.9 to +2.6 | no | 0.50 |
| by component, single, varied robots | 68.0 | +2.5 to +3.3 | no | 0.59 |
| by component, single, gru and gbm, varied robots | 68.8 | +3.2 to +4.0 | no | 0.35 |
| Gradient boosting, varied robots | 70.2 | +4.6 to +5.5 | no | 0.17 |
| GRU, varied robots | 71.7 | +6.0 to +7.0 | no | 0.06 |
<!-- end -->

The most accurate candidate mixes all seven models with weights per component. Six others are as good by the rule, and the mixture of a GRU and gradient boosting is the fastest of them. It is 1.3 h behind (95% interval 1.1 to 1.5 h) and needs 0.30 ms for a window instead of 0.79 ms.

**It was close for the plain average.** The same two models without weights are 2.0 h behind and their interval reaches 2.25 h. The limit of 2 h was written down first, so it stays.

The weights were fitted on the calibration robots. They are what the two models have to say about each component:

| Share of | Battery | Left motor | Right motor | Casters | Lidar | Fan | Controller | Computer |
|---|---|---|---|---|---|---|---|---|
| GRU | 43% | 35% | 34% | 32% | 8% | 46% | 20% | 90% |
| Gradient boosting | 57% | 65% | 66% | 68% | 92% | 54% | 80% | 10% |

## The final evaluation

The frozen model was then judged once, on robots nobody could have known. It passed all 44 checks: the bias in the final 72 hours is -0.9 h, and the range holds 78.9% to 82.5% for every component. All seven models together were 0.2 h more accurate, which is within the noise. Recalibrated version 2 also passed, by a hair, and is 3.8 h less accurate ([results](scientific-report.md#5-final-evaluation)).

## The promotion gate

The old gate let a model through when its ranges held in 70% of the cases, on the same 40 robots every time. The new one is configured in [`gates.json`](../../mlops/pharmabot_mlops/gates.json).

| Question | Answer | Why |
|---|---|---|
| Which robots judge a model? | New ones for every model. Their seed is the hash of the finished model | Nobody can train towards robots that do not exist yet, and asking twice gives the same answer |
| How many? | 400, and 150 in each of four changed fleets | In 200 trial draws of this size the new model always passed and version 2 never did. With half as many robots the new model failed 6% of the time by bad luck ([study](scientific-report.md#6-how-many-robots-a-gate-needs)) |
| What has to hold? | Every limit in the [protocol](protocol.md#gates) | One average can hide a bad component |
| What if evidence is missing? | The model fails | "Not measured" is not "good" |
| What if somebody tries again and again? | Each new model meets other robots, and every try stays in the list with its verdict | Learning from the verdicts no longer helps. Pure luck still can, close to a limit ([F-42](../technical-debt.md)) |
| Who promotes? | A person, and only a model that passed or has served before | The gate can say no, never yes on its own |
| What does a release need? | The model must be exactly the one that was frozen and passed. `cli ship` compares both hashes | A later change would not have been judged |

### Rejected alternatives

| Alternative | Why not |
|---|---|
| One larger fixed fleet | It wears out just the same. It only takes longer |
| A budget of attempts on a fixed fleet | Needs somebody to count honestly. With real robots, which cannot be simulated again, it will be the only way |
| Limits on averages over all components | That is how the battery ranges stayed hidden |

## Consequences

- **It is simpler and faster.** Two models are trained instead of seven. A window takes 0.30 ms instead of 0.74 ms, and batches of 64 run 2.4 times as fast. Memory (80 instead of 85 MB) and file (7.5 instead of 8.9 MB) hardly change, because the trees are most of both.
- **Operators see shorter lives close to a failure.** Parts that are told "less than 72 hours" last 21 hours longer than told, on average. Some will be changed earlier than necessary. This is the price of not being too optimistic.
- **Two things get worse.** The computer is forecast 5 h less accurately, because one network carries it instead of six. Robots that work much harder cause more false alarms, still below the limit ([all regressions](scientific-report.md#what-got-worse)).
- **One more thing depends on the calibration robots.** Besides the table and the ranges these are now the weights. New robots mean a new calibration of all three.
- **Going back is possible.** All models of version 2 stay in the registry, byte for byte, and can be promoted again.
- **The interface still trains single models.** The mixture comes from `make train`, just as the average of version 2 did.

## When to decide again

- When real robots deliver failures. Simulated evidence then loses its place.
- When the drift check reports a fleet outside the training range.
- When a limit in `gates.json` changes.
