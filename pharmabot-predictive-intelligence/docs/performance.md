# Performance

One load test, run on 2026-12-23 on a local kind cluster. The cluster, the load generator and the measurement shared one virtual machine with 4 CPU cores and 16 GB of memory, so treat the numbers as a lower bound.

## 1,500 virtual robots, one sample per second each, 3 minutes

| | 5 to 30 s | From 90 s, after scaling |
|---|---:|---:|
| Messages stored | about 1,500 per second | about 1,500 per second |
| Samples scored | about 1,100 per second | about 1,500 per second |
| Delay from sample to prediction | about 2 s | 1.4 to 2.4 s |
| Fleet request, as the interface makes it | 5 to 9 ms | 4 to 24 ms |
| Ingest replicas | 1 | 2 |
| Inference replicas | 1 | 4 |

- One inference replica reached about 1,100 samples per second, which is less than the 1,500 arriving. The autoscaler had three replicas running after 35 seconds and four after 80, and from then on inference kept up.
- Ingest did not need its second replica for throughput. It was added because CPU passed the 60% target.
- In normal use each simulated robot sends one sample every 2 seconds, so this load equals 3,000 robots at the interface's speed.

Raw samples: [`kubernetes-1500-robots.json`](../benchmarks/results/kubernetes-1500-robots.json). The delay of 304 s in the second sample is not real waiting: the virtual robots had been used five minutes earlier, and the first reading still counted from that run.

## Repeat it

```sh
make k8s-up && make k8s-open
python benchmarks/load_test.py --robots 1500 --out benchmarks/results/mine.json
```

The same test can be started from the Infrastructure page.
