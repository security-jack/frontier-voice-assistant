# Pi Zero 2 W satellite

Install the baseline app and its audio dependencies in `/opt/ha-voice/venv` on
64-bit Raspberry Pi OS. Keep this venv as the recovery version; signed wheels
only replace the app code, not its dependencies. Install the unit in
`/etc/systemd/system/` and keep the launcher at the path used by the unit. The
`havoice` user needs membership of `audio` and access to the Jabra.

`soxr` is a new native dependency. On each existing Pi Zero satellite, update
the baseline virtual environment with `uv sync` against the updated checkout
before accepting OTA wheels from this release. Point `UV_PROJECT_ENVIRONMENT`
at `/opt/ha-voice/venv` if the baseline is installed there.

Provision the room token from a trusted terminal and copy the hub's TLS CA as
for any LAN satellite. Configure `SATELLITE_HUB_URL`, `SATELLITE_CA_CERT_PATH`,
and `OTA_PUBLIC_KEY_PATH` in `/etc/ha-voice/satellite.env`. Remove any old
`SATELLITE_TOKEN` entry. On the satellite, encrypt the provisioned token for
systemd using a hidden prompt (do not put the token in a shell argument):

```sh
sudo -v
sudo install -d -m 0700 /etc/credstore.encrypted
systemd-ask-password 'Satellite token:' | sudo systemd-creds encrypt \
  --name=satellite_token - /etc/credstore.encrypted/ha-voice-satellite.cred
```

The service uses `LoadCredentialEncrypted=` to make the token available only
to the service at runtime, unsets `SATELLITE_TOKEN`, and disables core dumps.
If encrypted credentials are unavailable on the target systemd, use a root-only
token file outside the repository and add this unit drop-in:

```ini
[Service]
LoadCredentialEncrypted=
LoadCredential=satellite_token:/root/ha-voice-satellite.token
```

Reload systemd and restart the service after installing the unit or
rotating its credential. Pin the OTA public key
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
