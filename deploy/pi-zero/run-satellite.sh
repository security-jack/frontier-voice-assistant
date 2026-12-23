#!/bin/sh
set -eu
unset PYTHONPATH

root=${OTA_ROOT:-/var/lib/ha-voice/ota_slots}
packages="$root/current/site-packages"
if [ -f "$root/current.slot" ]; then
    slot=$(cat "$root/current.slot")
    case "$slot" in
        a|b) packages="$root/slots/$slot/site-packages" ;;
        *) exit 1 ;;
    esac
fi
if [ -d "$packages" ]; then
    export PYTHONPATH="$packages"
fi
exec /opt/ha-voice/venv/bin/python -P -m ha_voice.cli --satellite
