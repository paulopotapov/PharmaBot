# Performance

One load test, run on 2026-12-24 on a local kind cluster with Prometheus, Grafana and Jaeger installed. The cluster, the load generator and the measurement shared one virtual machine with 4 CPU cores and 16 GB of memory, so treat the numbers as a lower bound.

## 1,500 virtual robots, one sample per second each, 5 minutes

| | One inference replica, 60 to 76 s | Four inference replicas, 111 to 303 s |
|---|---:|---:|
| Messages stored | about 1,500 per second | about 1,500 per second |
| Samples scored | 1,380 to 1,500 per second | 1,350 to 1,590 per second |
| Delay from sample to prediction | 5 to 7 s, growing | 2 s on a typical reading, up to 9 s |
| Fleet request, as the interface makes it | 5 to 10 ms | 5 to 42 ms |
| Ingest replicas | 2 | 2 |

- **Nothing is scored in the first 50 seconds.** The robots are new, and a forecast needs 48 hours of readings.
- **One replica nearly keeps up**, but falls slowly behind. The autoscaler had three replicas running after 86 seconds and four after 101. The delay then stopped growing.
- **More replicas do not mean more throughput here.** All of them share four cores with the database and the load generator.
- In normal use each simulated robot sends one sample every 2 seconds, so this load equals 3,000 robots at the interface's speed.

Raw samples: [`kubernetes-1500-robots.json`](../benchmarks/results/kubernetes-1500-robots.json). The delay of about 490 s in the first 10 seconds is not real waiting: the virtual robots had been used in an earlier run, and their last reading still counted from then.

The test ran with the model of release 2.0.0 and was not repeated. The time each model needs for one forecast is in the [benchmark report](reports/benchmark-report.md#6-serving). The present one needs about half as long.

## Repeat it

```sh
make k8s-up && make k8s-open
python benchmarks/load_test.py --robots 1500 --seconds 300 --out benchmarks/results/mine.json
```

The same test can be started from the Infrastructure page.
