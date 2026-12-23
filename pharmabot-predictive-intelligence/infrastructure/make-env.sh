#!/bin/sh
# Creates infrastructure/.env with random secrets. Never overwrites an existing file.
set -eu
cd "$(dirname "$0")"
if [ -f .env ]; then
  echo "infrastructure/.env already exists"
  exit 0
fi
secret() { od -An -N16 -tx1 /dev/urandom | tr -d ' \n'; }
umask 077
cat > .env <<EOF
POSTGRES_PASSWORD=$(secret)
MQTT_ROBOT_PASSWORD=$(secret)
MQTT_PLATFORM_PASSWORD=$(secret)
SESSION_SECRET=$(secret)
OPERATOR_PASSWORD=$(secret | cut -c1-12)
EOF
echo "Created infrastructure/.env"
grep OPERATOR_PASSWORD .env
