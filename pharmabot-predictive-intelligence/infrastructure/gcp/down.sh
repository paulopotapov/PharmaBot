#!/bin/sh
# Removes everything up.sh created, including all telemetry and models trained in the cloud.
set -eu
cd "$(dirname "$0")"
. ./settings.sh
confirm "This deletes the cluster, its data, the images and the public address from project $PROJECT."

if g container clusters describe pharmabot --zone "$ZONE" >/dev/null 2>&1; then
  g container clusters get-credentials pharmabot --zone "$ZONE"
  # first, because the load balancer and the disks outlive the cluster otherwise
  k delete namespace pharmabot --ignore-not-found --timeout 600s
  g container clusters delete pharmabot --zone "$ZONE"
fi
remove() { "$@" >/dev/null 2>&1 || echo "Not found or already removed: $*"; }
remove g compute addresses delete pharmabot --global
remove g artifacts repositories delete pharmabot --location "$REGION"
for account in "$NODES" "$BUILDER"; do remove g iam service-accounts delete "$account"; done
echo "Disks left in the project, if any:"
g compute disks list
