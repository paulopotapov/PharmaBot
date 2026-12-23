#!/bin/sh
# Builds the password file from the environment. Robots may only publish data and read
# commands; the platform may only do the opposite.
set -eu
umask 077
mkdir -p /tmp/mosquitto
rm -f /tmp/mosquitto/passwd
mosquitto_passwd -b -c /tmp/mosquitto/passwd robot "$MQTT_ROBOT_PASSWORD"
mosquitto_passwd -b /tmp/mosquitto/passwd platform "$MQTT_PLATFORM_PASSWORD"
cat > /tmp/mosquitto/acl <<'ACL'
user robot
topic write pharmabot/v1/+/telemetry
topic write pharmabot/v1/+/truth
topic write pharmabot/v1/+/event
topic read pharmabot/v1/+/cmd

user platform
topic read pharmabot/v1/+/telemetry
topic read pharmabot/v1/+/truth
topic read pharmabot/v1/+/event
topic write pharmabot/v1/+/cmd
ACL
exec mosquitto -c /config/mosquitto.conf
