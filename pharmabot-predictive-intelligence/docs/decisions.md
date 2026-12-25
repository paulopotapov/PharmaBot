# Technical decisions

Short records of choices that somebody will question later. Each says what would change it.

## 1. PostgreSQL is also the queue and the event bus

`SKIP LOCKED` hands samples to inference replicas and `NOTIFY` wakes the API. That leaves one stateful system to run and back up. The price is that throughput is bounded by one database. **Change it** when one database can no longer keep up with ingestion; the load test tells you.

## 2. Plain SQL through psycopg, no SQLAlchemy

The plan listed SQLAlchemy. The important queries here use hypertables, `COPY`, `SKIP LOCKED`, `NOTIFY` and window functions, which an object mapper would only wrap in text. Pydantic checks what comes in, parameters keep SQL safe, and the schema lives in one file. **Change it** when there are many ordinary tables with ordinary forms.

## 3. NumPy arrays, no pandas

Every array is robots by hours by channels. pandas would flatten that and add an index nobody uses. SciPy is used for the survival fit and the planner.

## 4. One feature pipeline for training and serving

`data-pipeline` is a package of its own, imported by both sides. A test sends the same telemetry through both and compares the numbers. Version 1 had two implementations, and gaps in the data made them disagree.

## 5. ONNX for serving

The serving image has no PyTorch. Networks, gradient boosting and averages of them all have the same inputs and outputs, so a promotion only swaps bytes. **Cost:** every architecture needs an export test.

## 6. The champion is chosen on development robots, judged once on others, and promoted by a person

Choosing and judging on the same robots flatters whoever wins, so they are kept apart. The robots that judge get their seed from the hash of the frozen model or protocol, and nobody can know them earlier ([protocol](validation/protocol.md)). The gate can reject a model but never deploys one. The previous champion stays available for a rollback. **Cost:** every verdict needs a new simulation of a few minutes. **Change it** when real robots arrive: they cannot be simulated again, so the number of looks at them has to be counted instead.

## 7. The planner solves a small integer program

Shifts, stock and robots on duty are hard limits, and the cost of waiting is a probability. HiGHS solves two weeks for a small fleet in well under its limit of five seconds. **Change it** for fleets of hundreds: plan site by site, or accept a wider gap.

## 8. Shapley values over groups of inputs, computed exactly

A part has at most a handful of own readings, so all combinations can be tried. That needs no sampling and no extra package, and the shares add up to the prediction. Integrated gradients were measured as a second opinion. They only work for networks, and the champion can be a tree model.

## 9. Kubernetes is optional

Compose runs everything on one machine. Kubernetes is there for autoscaling, which the load test shows is only needed beyond a few hundred robots at one sample per second. Google Cloud scripts exist but have never been run on an account.

## 10. Observability is optional and has no second login

Prometheus, Grafana and Jaeger start with one extra command and only listen on the local machine. The platform reports load and delay on its own Infrastructure page without them.
