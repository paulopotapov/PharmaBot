# Google Cloud

The same Kubernetes manifests that run on a local cluster, on Google Kubernetes Engine and behind a public HTTPS address.

## Install

1. Open [Cloud Shell](https://shell.cloud.google.com) with the Google account that owns the project. It already has every tool.
2. Run:

```sh
git clone https://github.com/paulopotapov/PharmaBot.git
cd PharmaBot/pharmabot-predictive-intelligence
gcloud config set project PROJECT_ID
make gcp-up
```

It lists what it will create and what that costs, and changes nothing until you type `yes`. The first installation takes about 20 minutes, plus up to an hour until Google has issued the certificate. At the end it prints the address and the operator password. Run it again to install a newer version of the code; data and passwords are kept.

`make gcp-down` deletes everything again, including the data.

## What it creates

```mermaid
flowchart LR
  U[Browser] -->|HTTPS| LB[Load balancer<br>managed certificate]
  subgraph GKE[GKE cluster, 2 to 3 machines]
    LB --> FE[frontend] --> API[api, autoscaled]
    W[ingest and inference, autoscaled] --> DB[(TimescaleDB)]
    API --> DB
    SIM[simulator] --> BR[broker] --> W
    TR[trainer] --> ML[mlflow]
    TR --> DB
  end
  CB[Cloud Build] --> AR[Artifact Registry] --> GKE
```

There are two levels of autoscaling. Kubernetes adds replicas when the CPU load rises, and the cluster adds a third machine when the replicas no longer fit.

The cluster's machines and the image builds each have their own service account with only the roles they need. Without `DOMAIN`, the host name comes from [sslip.io](https://sslip.io), a public DNS service that turns an address into a name. To use your own, point it at the reserved address and run `DOMAIN=twin.example.com make gcp-up`.

Anyone who has the address can look at the simulated fleet. Actions need the operator password.

## Cost

List prices for Belgium (`europe-west1`), December 2026:

| Resource | USD per hour |
|---|---:|
| Two `e2-standard-2` machines | 0.147 |
| Load balancer | 0.025 |
| Two public addresses of the machines | 0.010 |
| Disks, about | 0.007 |
| Cluster fee | 0.100, covered by GKE's monthly free credit for one zonal cluster |
| **Total** | **about 0.19, or 4.50 a day** |

A third machine adds 0.074 per hour while it runs. Traffic and image storage add a little.

The [free trial](https://docs.cloud.google.com/free/docs/free-cloud-features) gives 300 USD for 90 days. Running all the time, this uses it up in about 66 days. When the credit or the 90 days run out, Google stops the resources and does not charge unless the account was upgraded. The trial allows eight cores at the same time, which is why the cluster stops at three machines of two cores.
