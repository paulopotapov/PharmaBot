#!/bin/sh
# Creates a local kind cluster and installs the platform. Needs docker, kind and kubectl, and the
# images from `make build`. Open http://localhost:8080 through `make k8s-open` afterwards.
#   SKIP_TRAINER=1    leaves out the training worker (its image is large)
#   OBSERVABILITY=1   adds Prometheus, Grafana and Jaeger
set -eu
cd "$(dirname "$0")"
[ -f ../.env ] || ../make-env.sh
cp ../.env secrets.env
rm -rf mosquitto && cp -R ../mosquitto mosquitto
kind get clusters 2>/dev/null | grep -qx pharmabot || kind create cluster --name pharmabot --image kindest/node:v1.34.0@sha256:7416a61b42b1662ca6ca89f02028ac133a309a2a30ba309614e8ec94d976dc5a --wait 90s
images="pharmabot/backend:local pharmabot/frontend:local pharmabot/mlflow:local"
[ "${SKIP_TRAINER:-}" ] || images="$images pharmabot/trainer:local"
kind load docker-image --name pharmabot $images
k="kubectl --context kind-pharmabot"
$k apply -f metrics-server.yaml
if [ "${OBSERVABILITY:-}" ]; then
  rm -rf ../k8s-observability/settings && cp -R ../observability ../k8s-observability/settings
  $k apply -k ../k8s-observability
else
  $k apply -k .
fi
[ -z "${SKIP_TRAINER:-}" ] || $k -n pharmabot scale deploy/trainer --replicas=0
$k -n pharmabot rollout status deploy/api --timeout=300s
$k -n pharmabot rollout status deploy/frontend --timeout=120s
$k -n pharmabot get pods,hpa
