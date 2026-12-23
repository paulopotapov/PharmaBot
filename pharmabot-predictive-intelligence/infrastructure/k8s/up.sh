#!/bin/sh
# Creates a local kind cluster and installs the platform. Needs docker, kind and kubectl, and the
# images from `make build`. Open http://localhost:8080 through `make k8s-open` afterwards.
#   SKIP_TRAINER=1   leaves out the training worker (its image is large)
set -eu
cd "$(dirname "$0")"
[ -f ../.env ] || ../make-env.sh
cp ../.env secrets.env
rm -rf mosquitto && cp -R ../mosquitto mosquitto
kind get clusters 2>/dev/null | grep -qx pharmabot || kind create cluster --name pharmabot --image kindest/node:v1.34.0 --wait 90s
images="pharmabot/backend:local pharmabot/frontend:local pharmabot/mlflow:local"
[ "${SKIP_TRAINER:-}" ] || images="$images pharmabot/trainer:local"
kind load docker-image --name pharmabot $images
k="kubectl --context kind-pharmabot"
$k apply -f metrics-server.yaml
$k apply -k .
[ -z "${SKIP_TRAINER:-}" ] || $k -n pharmabot scale deploy/trainer --replicas=0
$k -n pharmabot rollout status deploy/api --timeout=300s
$k -n pharmabot rollout status deploy/frontend --timeout=120s
$k -n pharmabot get pods,hpa
