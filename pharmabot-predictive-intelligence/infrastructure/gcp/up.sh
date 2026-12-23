#!/bin/sh
# Installs the platform on Google Kubernetes Engine and prints its public address. Run it in
# Cloud Shell. Running it again installs the current code. ./down.sh removes everything.
#   PROJECT=...  ZONE=europe-west1-b   where to install
#   DOMAIN=...   a host name of your own, already pointing at the address this script reserves
set -eu
cd "$(dirname "$0")"
. ./settings.sh

cat <<EOF
Project $PROJECT, zone $ZONE. This creates:
  - a Kubernetes cluster with 2 machines (e2-standard-2), up to 3 under load
  - a load balancer with a fixed public address and an HTTPS certificate
  - an image registry, disks for the database and MLflow, and two service accounts
Anyone with the address can look. Actions need the operator password.
Estimated cost: about 4.50 USD a day while it runs, taken from the free trial credit if you have it.
EOF
confirm "Create or update it?"

g services enable container.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com compute.googleapis.com

account() {  # name, roles...
  email="$1@$PROJECT.iam.gserviceaccount.com"
  g iam service-accounts describe "$email" >/dev/null 2>&1 || g iam service-accounts create "$1"
  shift
  for role in "$@"; do
    # a new account can take a moment to become visible
    for try in 1 2 3 4 5 6; do
      g projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$email" --role "$role" --condition None >/dev/null && break
      [ "$try" = 6 ] && exit 1
      sleep 10
    done
  done
}
account pharmabot-nodes roles/container.defaultNodeServiceAccount roles/artifactregistry.reader
account pharmabot-builder roles/cloudbuild.builds.builder

g artifacts repositories describe pharmabot --location "$REGION" >/dev/null 2>&1 \
  || g artifacts repositories create pharmabot --location "$REGION" --repository-format docker
TAG="$(date -u +%Y%m%d%H%M%S)"
g builds submit ../.. --config cloudbuild.yaml --substitutions "_REGISTRY=$REGISTRY,_TAG=$TAG" \
  --service-account "projects/$PROJECT/serviceAccounts/$BUILDER"

# Three machines and one more during upgrades stay within the 8 cores of a free trial.
g container clusters describe pharmabot --zone "$ZONE" >/dev/null 2>&1 \
  || g container clusters create pharmabot --zone "$ZONE" --release-channel regular \
    --machine-type e2-standard-2 --num-nodes 2 --enable-autoscaling --min-nodes 2 --max-nodes 3 \
    --disk-type pd-standard --disk-size 40 --service-account "$NODES" \
    --workload-pool "$PROJECT.svc.id.goog" --enable-ip-alias --enable-dataplane-v2 \
    --logging SYSTEM --monitoring SYSTEM
g container clusters get-credentials pharmabot --zone "$ZONE"

g compute addresses describe pharmabot --global >/dev/null 2>&1 || g compute addresses create pharmabot --global
ADDRESS="$(g compute addresses describe pharmabot --global --format 'value(address)')"
HOST="${DOMAIN:-$(echo "$ADDRESS" | tr . -).sslip.io}"

# An installed platform keeps its passwords, also when this is a fresh copy of the code.
if [ ! -f ../.env ]; then
  current="$(k -n pharmabot get deploy api -o 'jsonpath={.spec.template.spec.containers[0].env[0].valueFrom.secretKeyRef.name}' 2>/dev/null || true)"
  if [ "$current" ]; then
    (umask 077; k -n pharmabot get secret "$current" \
      -o 'go-template={{range $k, $v := .data}}{{$k}}={{base64decode $v}}{{"\n"}}{{end}}' > ../.env)
  else
    ../make-env.sh >/dev/null
  fi
fi
cp ../.env ../k8s/secrets.env
rm -rf ../k8s/mosquitto && cp -R ../mosquitto ../k8s/mosquitto

k -n pharmabot delete job migrate --ignore-not-found 2>/dev/null || true
kubectl kustomize . | sed -E \
  -e "s#image: pharmabot/([a-z]+):local#image: $REGISTRY/\1:$TAG#" \
  -e "s#PUBLIC_HOST#$HOST#g" -e "s#PUBLIC_ADDRESS#$ADDRESS#g" | k apply -f -
for name in api frontend ingest inference simulator; do
  k -n pharmabot rollout status "deploy/$name" --timeout 600s
done

echo "The platform is running at https://$HOST"
grep OPERATOR_PASSWORD ../.env
echo "Waiting for Google to issue the certificate, up to an hour. You can close this window."
for _ in $(seq 60); do
  if curl -fsS -m 10 -o /dev/null "https://$HOST/" 2>/dev/null; then ready=1; break; fi
  sleep 60
done
if [ "${ready:-}" ]; then
  echo "Ready: https://$HOST"
else
  echo "The certificate is not ready yet. Check: kubectl -n pharmabot describe managedcertificate frontend"
fi
