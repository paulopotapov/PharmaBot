# Independent verification of release 2.0.0

PPI-1100, task A. **All robots, readings and failures are simulated.**

| | |
|---|---|
| Verified commit | `00735b752eb3b0d20a62e02ae22865453b1a3de4` |
| Date | 24 December 2026 |
| Machine | 4 cores of an Intel Xeon at 2.1 GHz, 16 GB of memory, no GPU, Linux |
| Python 3.13.18 | NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, PyTorch 2.16.0, ONNX 1.24.0, ONNX Runtime 1.32.0, skl2onnx 1.21.0, onnxscript 0.7.2 |
| Raw results | [`benchmarks/results/validation/v2`](../../benchmarks/results/validation/v2) |

## Verdict

Release 2.0.0 is what it said it was. The data, all 14 methods, the shipped files and the builds come out again, and every published table matches its raw file.

The numbers were right, but some of the method behind them was weaker than it looked. Seven findings go into the [debt register](../technical-debt.md):

| ID | Finding | Now |
|---|---|---|
| F-20 | The promotion gate tested every new model on the same 40 robots, without a limit on attempts | Closed |
| F-21 | The same 36 validation robots stopped the training, set the ranges and the risk scale, and chose the champion | Closed for new models |
| F-22 | Gradient boosting took another branch in ONNX than in scikit-learn in about 1% of the windows, up to 25 h apart | Closed for new models |
| F-23 | The speed table put two measurements side by side that cannot be compared, and did not say so | Closed |
| F-24 | An operator could promote a model that no gate had ever judged | Closed |
| F-25 | Two published statements have no raw data behind them | One closed, one open |
| F-26 | Numbers by component came without their uncertainty. The battery coverage of 70.2% rests on 39 battery failures | Closed |

## 1. Test suite

At the verified commit, without changes:

| Check | Result |
|---|---|
| `pytest -q` | 105 passed, 7 deselected because they need the running platform |
| `pytest -q -m integration`, against Docker Compose | 7 passed |
| `npm test` in `frontend` | 11 passed |
| `npm run typecheck` | No errors |
| `ruff check .` and `ruff format --check .` | Clean, 77 files |
| `npm audit` in `frontend` | 0 vulnerabilities |
| `pip-audit` on `constraints.txt` | 0 known vulnerabilities |

## 2. Data, benchmark and models

The dataset has the published fingerprint, `df69a65e5e16e627abbe397b2ec96cd9d3a30b091490318af209c97ff0766622`.

<!-- table:verify-steps -->
| Repeated | Numbers compared | Largest gap in hours | Largest gap elsewhere | Same as published |
|---|---:|---:|---:|---:|
| Dataset, simulated again | 20 | 0 | 0 | yes |
| Shipped files, scored again on the test robots | 2,131 | 0.01 | 0.0002 | yes |
| All 14 methods, trained from the start | 1,333 | 0 | 0 | yes |
| Nine files on the five shifted fleets | 540 | 0 | 0 | yes |
| One simulated year under three maintenance policies | 168 | 0 | 0 | yes |
<!-- end -->

Retraining gave the same weights, not only similar errors. All eight ONNX files are identical in graph and weights. They differ in the exporter's debug notes, which contain folder names of the training machine.

The small gaps when the shipped files are scored again come from PyTorch and ONNX Runtime rounding differently. Networks were published with the PyTorch scores.

The version 1 numbers that release 2.0.0 quotes as its starting point also reproduce.

## 3. ONNX against the original frameworks

25,907 windows of the 36 test robots, every component:

<!-- table:verify-onnx -->
| ONNX file | Compared with | Largest gap (h) | Average gap (h) | Largest gap in risk |
|---|---:|---:|---:|---:|
| lstm | the framework that trained it | 0.0003 | 0.000034 | 6.6e-07 |
| lstm_physics | the framework that trained it | 0.0003 | 0.000034 | 5.7e-07 |
| gru | the framework that trained it | 0.0004 | 0.000034 | 9.2e-07 |
| tcn | the framework that trained it | 0.0004 | 0.000045 | 1.1e-06 |
| transformer | the framework that trained it | 0.0003 | 0.000036 | 6.3e-07 |
| survival | the framework that trained it | 0.0082 | 0.000198 | 1.1e-06 |
| gbm | the framework that trained it | 25.4506 | 0.004187 | 5.9e-02 |
| ensemble | its members, averaged by hand | 0.0000 | 0.000013 | 6.0e-08 |
| hybrid | its members, averaged by hand | 0.0000 | 0.000027 | 6.0e-08 |
<!-- end -->

The networks and the averages are equivalent. **Gradient boosting is equivalent on average, not window by window (F-22).** Counters give the same statistics again and again, and trees split between those repeated values. NumPy and ONNX Runtime round the last digits differently, so some windows fall on the other side of a split.

No published number is affected, because the metrics of the boosting always came from the ONNX file. New models round the statistics before the trees see them, in training and in the graph. In a direct test this moved the share of differing windows from 1.3% to 0.01%, and a regression test now guards it.

## 4. Builds

| Build | Result |
|---|---|
| One-file interface | Byte for byte the delivered file, 5,018,508 bytes |
| Mac application | All 405 files identical. Only the archive around them differs, because it stores dates |
| Opened in Chromium with software graphics | 6 pages at 1440 px and 390 px: no error, no sideways scrolling ([raw](../../benchmarks/results/validation/v2/pages.json)) |

The Mac application was compared file by file. It could not be started here, because there is no Mac.

## 5. Leakage

| Question | Answer |
|---|---|
| Does a robot appear in two splits? | No. 168 train, 36 validate, 36 test |
| Does a robot appear in two fleets? | No, in 480 robots compared |
| Does the normaliser know validation or test robots? | No. It equals one fitted on the training robots alone |
| Do features know the future? | No. Removing everything after a window changes 0 of 4,864,760 values |
| Was the champion chosen on test robots? | No. The hybrid also had the lowest validation error |
| Did one group of robots do several jobs? | **Yes (F-21).** The 36 validation robots stopped the training, set the ranges and the risk scale, and chose the champion. Their own errors were therefore slightly flattering, but the test robots were not touched |
| Did the trainer service do better? | **No.** It calibrated on 15% of whatever small fleet it trained on |

## 6. Traceability

`report.py` writes 29 tables from raw files, and all 29 match. The sentences between the tables were checked one by one:

<!-- table:verify-sentences -->
| Document | Sentence | Raw data |
|---|---:|---:|
| performance.md | one replica, 60 to 76 s: 1,380 to 1,500 samples scored per second | agrees |
| performance.md | one replica, 60 to 76 s: delay 5 to 7 s | agrees |
| performance.md | one replica, 60 to 76 s: fleet request 5 to 10 ms | agrees |
| performance.md | four replicas, 111 to 303 s: 1,350 to 1,590 samples scored per second | agrees |
| performance.md | four replicas, 111 to 303 s: delay typically 2 s, up to 9 s | agrees |
| performance.md | four replicas, 111 to 303 s: fleet request 5 to 42 ms | agrees |
| performance.md | about 1,500 messages stored per second | agrees |
| performance.md | three replicas after 86 s, four after 101 s | agrees |
| performance.md | a delay of about 490 s in the first 10 seconds | agrees |
| test-report.md | 105 unit tests, 7 in Docker Compose and 11 of the interface passed | agrees |
| test-report.md | inference went from 1 to 4 replicas and ingest from 1 to 2 | agrees |
| test-report.md | no sideways scrolling at 1440 and 390 px, no page errors | no raw data in the repository |
| benchmark-report.md | 11 methods and 2 averages of them for remaining life | agrees |
| benchmark-report.md | each network trained three times: mean and spread | no raw data in the repository |
| benchmark-report.md | speed: one window at a time | misleading |
| benchmark-report.md | a single GRU is ten times faster | agrees |
| prognosis-model.md | battery ranges hold less often than 80% | agrees |
| white-paper.md, case-study.md | version 1: 82.8% overall, 65.1% in the last 30 days | agrees |
| white-paper.md | integrated gradients rank the inputs in nearly the same order | agrees |
| Makefile | retraining takes about 45 minutes on 4 cores | plausible |
| evaluation.json | the bundle holds the same numbers as the raw files | agrees |
<!-- end -->

The interface check now has a raw file. For the networks trained with three seeds, only mean and spread were kept, so the single runs cannot be checked (F-25). The three-seed table stays in the benchmark report with that note.

## 7. Speed: why latency and throughput did not fit together

The published table says 0.72 ms for one window and 3,612 windows per second for the hybrid. One window every 0.72 ms would be 1,389 per second.

Both numbers are right, and they answer different questions (F-23):

| | Time for one window | Windows per second |
|---|---|---|
| Windows in a call | 1 | 256 |
| Warm-up | 1 call with 256 windows, none with a single one | The same call |
| Repeated | 200 calls, median and 95th percentile | 10 calls, mean |
| Threads and callers | 1 thread, 1 caller | 1 thread, 1 caller |
| Input | Random numbers, not robot readings | Random numbers |
| Timed | Only the call to ONNX Runtime | Only the call to ONNX Runtime |

A call has a fixed cost. With one window it is paid for every window, with 256 it is shared:

<!-- table:verify-speed -->
| Model | One window (ms) | Per second, 1 window a call | Per second, 256 windows a call | Cost of a call (ms) | Cost of a window (ms) |
|---|---:|---:|---:|---:|---:|
| gru | 0.061 | 16,326 | 21,944 | 0.015 | 0.0392 |
| gbm | 0.198 | 5,055 | 12,889 | 0.148 | 0.0881 |
| ensemble | 0.634 | 1,577 | 3,619 | 0.397 | 0.2135 |
| hybrid | 0.790 | 1,266 | 3,624 | 0.546 | 0.2766 |
<!-- end -->

Both published numbers came out again: 0.79 ms for one window and 3,624 windows per second with 256. The other conditions, measured with `latency.py`:

- **Warm-up.** The first call takes 1.4 to 2.6 ms on one thread. After at most 9 calls every model is within 10% of its usual time.
- **Concurrency.** Four callers at once, each with batches of 64, handle about four times as many windows as one caller on the 4 cores.
- **Threads.** More threads inside a call do not make a single window faster for the averages, and they raise the hybrid's throughput by only 1.5 times with four.
- **Input.** Random numbers and real windows take the same time, within the noise.
- **Noise.** The test machine is shared. In the worst case the same measurement took twice as long in another round. Every number is therefore the fastest of four rounds, and the slowest round is kept in the raw file.

The inference service scores all robots that are due in one call, so throughput describes it best. The memory column of release 2.0.0 also counted the test input.

The gate now measures both on real windows, after 20 calls of warm-up and in five rounds, and names the batch size with the number.

## 8. Was the evaluation fleet reused?

**Yes (F-20).** `trainer.py` built the gate fleet from one constant, seed 777, 40 robots. Every training was compared with the champion on those robots, and nothing counted the attempts.

How much could somebody gain by trying often? 1,000 mixtures of the seven shipped models were judged on the reused fleet and on 400 other robots:

<!-- table:verify-reuse -->
| Trainings tried | Gain on the reused 40 robots (h) | Real gain (h) |
|---|---:|---:|
| 1 | +1.53 | +1.54 |
| 3 | -0.06 | -0.01 |
| 10 | -1.13 | -1.13 |
| 30 | -1.64 | -1.64 |
| 100 | -1.90 | -1.84 |
| 300 | -2.03 | -1.92 |
| 1,000 | -2.11 | -1.84 |
<!-- end -->

The effect exists and is small: the best of 1,000 looked 0.3 h better than it was. The larger problem was the size of the fleet. Of 640 mixtures that are really more than one hour worse than the champion, 91 passed the error limit of version 2.

The new gate gives every model its own robots, with a seed taken from the finished model ([protocol](protocol.md)).

## 9. Not possible here

| What | Why | Instead |
|---|---|---|
| Start the Mac application | No Mac | Compared file by file |
| Install PyTorch from `download.pytorch.org` | The network of the test machine blocks it | The same version from PyPI |
| Build the trainer image with its default package source | The same block | Built from PyPI. A training job of the new code ran in it. GitHub Actions builds the image the usual way after a merge |
| Pull packages inside Docker without changes | The network inspects TLS traffic | Base images with the local certificate, outside the repository |
| Google Cloud, trainer in Kubernetes, physical robot | Not part of this task, open since version 2 | Listed in the debt register |

## 10. Repeat it

The scripts read release 2.0.0 from a separate checkout, so later changes cannot influence the result.

```sh
git worktree add machine-learning/build/baseline 00735b7
V=benchmarks/validation
python $V/verify_v2.py dataset       # one minute each, except where noted
python $V/verify_v2.py rescore
python $V/verify_v2.py conditions
python $V/verify_v2.py policies
python $V/verify_v2.py leakage
python $V/verify_v2.py builds
python $V/verify_v2.py hashes
python $V/verify_v2.py retrain gru   # and every other model: about two processor hours in total
python $V/verify_v2.py retrained
python $V/verify_v2.py native
python $V/traceability.py
python $V/holdout_reuse.py
python $V/latency.py                 # five minutes, on a machine that does nothing else
```

Every result file names the commit, the command, the date, the machine and the package versions.

## Files of release 2.0.0

These files are still in the repository, unchanged, or in [`benchmarks/archive/v2.0.0`](../../benchmarks/archive/v2.0.0). A test compares them with this list.

<!-- table:verify-hashes -->
| File | Bytes | SHA-256 |
|---|---:|---:|
| `machine-learning/artifacts/autoencoder.onnx` | 245,062 | `3254e65e736b4822a7761df02de3d47456d8ec5884ea6349c03c93928a1879d5` |
| `machine-learning/artifacts/dataset.json` | 898 | `d4bff453d707a3b8ad88eb31bdb30d85c141cbbe606646f6e57b27899526ffea` |
| `machine-learning/artifacts/ensemble.onnx` | 1,820,748 | `d26afeb066727e2cbdf06d731b09ad23b4356397b9aeba88c6ecdc2c450516c2` |
| `machine-learning/artifacts/evaluation.json` | 35,507 | `1c0367473e689b879eeb9bbe209cb4df78a23bcd81d5b5f7d8b12f224b8afbb1` |
| `machine-learning/artifacts/gbm.onnx` | 7,060,285 | `f9c43ab7e49cb7455205d7e24ac25842ae771ad8081d10116d80c79067159ff0` |
| `machine-learning/artifacts/gru.onnx` | 206,719 | `823cfab543c214d0eb83c607d841fa82efed0ea87d885cb4f28b914ed2a520f5` |
| `machine-learning/artifacts/hybrid.onnx` | 8,881,781 | `df55c48d41c2b7267c74070b182d961cd23f3550ec40d84344f8998a33fed6a7` |
| `machine-learning/artifacts/lstm.onnx` | 242,982 | `20157f456b0895d544a6135ebb3bb888704e7179a06219cb6030983c5828f54b` |
| `machine-learning/artifacts/lstm_physics.onnx` | 242,982 | `da57b6e3babac7a79a9c474ad3f575cc2a638e59812640a8b842ad2fe95bf5c9` |
| `machine-learning/artifacts/registry.json` | 464,084 | `760aaf399708dab2398530222d685ec3d2bdf95cb702a160b096681fc583850a` |
| `machine-learning/artifacts/survival.onnx` | 221,260 | `e0675c580bfe77f4fe7460fcc6ad3d9b028bfc0baa4e942cf7040f4f7739b65a` |
| `machine-learning/artifacts/tcn.onnx` | 330,283 | `85a214777e10e2fe021c086eb8d9a619187ab7830d52c3ed9c885d1d3c3ab61f` |
| `machine-learning/artifacts/transformer.onnx` | 621,253 | `822541bae29744dbabb7e20281d929e022432453a5b660590de3b2d9d03c7408` |
| `benchmarks/results/conditions.json` | 26,136 | `b897f38ed9e985d024f6fcbc77852e982b5042f1c0a85eef67d5d9c9e0a72a3a` |
| `benchmarks/results/explanations.json` | 4,238 | `c19f967c840c71b66297f703d8a816025c47c6ead9f936ec2621adf5ec5da028` |
| `benchmarks/results/kubernetes-1500-robots.json` | 23,113 | `d944d7d5c823ee7ae766771dee8a03fc512cd0d994e866a0b54416f1463ffe26` |
| `benchmarks/results/policies.json` | 5,266 | `b217cdce4829bf1b8c5b2ece84838975c77c42cea459fe27e481e5782c96cb72` |
| `benchmarks/results/speed.json` | 2,039 | `72d8514ca25e8d6d495feace6772100be3eeb7d1a24c14d37a96346aeaaf2a40` |
| `frontend/public/recording.json` | 7,858,823 | `0aa42e0321a892fcb127107c84d766cbcf06e1bc25350c122d3e4ae8169b99a6` |
| `docs/demo.mp4` | 1,938,679 | `9a95fe81543d37520a91140a72a35082fbadbf94dc880ac2440c9c0d2957859c` |
| `docs/reports/benchmark-report.md` | 10,548 | `fad73151b5957f1a407c757712cf3fd7c8a652a464064942914314fa253f78bc` |
| `docs/reports/test-report.md` | 2,120 | `94d100dfd7de3fa424638546f0f01a3b978dfd4f31e802ad532b4227216b8216` |
| `docs/cards/prognosis-model.md` | 7,210 | `1dd8d6e6022eb9e6fab2c2c8d90075944b7a71f4a79d50f2b72854683301fd2a` |
| `docs/cards/dataset.md` | 4,958 | `f671a2254ff568ef8b6de68ff48cf7dbc2e87698cf1540a8161ae3352000b40a` |
<!-- end -->
