# shellcheck shell=sh disable=SC2034
# Shared by up.sh and down.sh. Override with environment variables.
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-europe-west1-b}"
REGION="${ZONE%-*}"
REGISTRY="$REGION-docker.pkg.dev/$PROJECT/pharmabot"
NODES="pharmabot-nodes@$PROJECT.iam.gserviceaccount.com"
BUILDER="pharmabot-builder@$PROJECT.iam.gserviceaccount.com"
if [ -z "$PROJECT" ] || [ "$PROJECT" = "(unset)" ]; then
  echo "Choose a project first: gcloud config set project PROJECT_ID" >&2
  exit 1
fi
g() { gcloud --project "$PROJECT" --quiet "$@"; }
k() { kubectl --context "gke_${PROJECT}_${ZONE}_pharmabot" "$@"; }
confirm() {
  [ "${YES:-}" ] && return
  printf '%s Type yes to continue: ' "$1"
  read -r answer
  [ "$answer" = yes ] || { echo "Nothing was changed."; exit 1; }
}
