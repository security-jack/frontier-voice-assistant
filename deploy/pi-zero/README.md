# Pi Zero 2 W satellite

Install the baseline app and its audio dependencies in `/opt/ha-voice/venv` on
64-bit Raspberry Pi OS. Keep this venv as the recovery version; signed wheels
only replace the app code, not its dependencies. Install the unit in
`/etc/systemd/system/` and keep the launcher at the path used by the unit. The
`havoice` user needs membership of `audio` and access to the Jabra.

Provision the room token and TLS CA as for any LAN satellite. Securely configure
`SATELLITE_TOKEN`, `SATELLITE_HUB_URL`, `SATELLITE_CA_CERT_PATH`, and
`OTA_PUBLIC_KEY_PATH` in `/etc/ha-voice/satellite.env`. Pin the OTA public key
out of band, separately from the TLS CA; never copy the OTA signing key to the
hub or satellite.

On a trusted signing machine, bump both the Python package and application
versions, build a wheel, and run:

```sh
ha-voice --init-ota-keys
ha-voice --build-ota-release dist/ha_voice-0.1.1-py3-none-any.whl
```

Generate signing keys only once. Publish only the public key, wheel, and its
`manifest.json` and `manifest.sig` to the hub's read-only OTA directory (manifest
last). The hub checks signatures against `ota_signing.pub` when present.
Ensure the hub host has `data/ota/` and an empty `data/ota_keys/` mountpoint before
starting Compose; do not put the private key in either directory on the hub.
Reconnect a satellite to pick up a new release.

After staging, exit 42 prompts systemd to restart. The pre-start check gives the
pending slot one boot: it must open audio and the detector, receive the hub's
acknowledgment, and stay connected for `OTA_HEALTH_CONFIRM_S` (five seconds by
default). Otherwise the next start restores the
previous slot and remembers the failed version. To roll back a pending update
manually while the service is stopped, run `--ota-check-rollback` without
`--ota-boot` using the same `OTA_ROOT`.
