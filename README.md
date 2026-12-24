# Frontier Voice Assistant

Say “Alexa” or use push-to-talk to open a full-duplex Gemini Live conversation on
a Jabra SPEAK 410 (locally or via a Raspberry Pi 5 TLS hub and thin room satellites).
Local interlocks gate Home Assistant calls and Office-only Gmail and Google Calendar tools.

## Repository layout

- `src/ha_voice/` & `tests/`: Python voice hub, thin satellite client, local wake word (`pymicro-wakeword`), Voice ID (`sherpa-onnx`), HA alarm interlock, Office Gmail/Calendar tools, and Ed25519-signed A/B OTA.
- `Dockerfile`, `docker-compose.yml`, `deploy/pi-zero/`: Hardened Pi 5 Docker hub deployment and Pi Zero 2 W `systemd` satellite launcher.
- [`cad/`](cad/README.md): Universal 4-part PETG "True Saucer" 3D-printable enclosure for Jabra Speak 410 + pinless Raspberry Pi Zero 2 W (FreeCAD script, STEP, FCStd, audit JSON, and print-ready STLs in `cad/stl_final/`).

## Windows quickstart

Plug the Jabra into USB. Enable microphone access for desktop apps in Windows
Privacy settings. In PowerShell from the project directory:

```powershell
uv sync --dev
uv run ha-voice --list-devices
uv run ha-voice --test-audio
uv run python -m pytest -q
uv run python -m mypy src
```

Automatic selection looks for `Jabra`, prefers WASAPI then MME, and ignores
SteelSeries Sonar. If an endpoint fails to open or the wrong Jabra is selected,
use the listed indices (they may change after reconnecting):

```powershell
$env:INPUT_DEVICE_INDEX = '3'  # example only
$env:OUTPUT_DEVICE_INDEX = '5'
uv run ha-voice --test-audio
```

Give the application `GEMINI_API_KEY` through your own approved environment
injection method. For live Home Assistant, supply `HA_TOKEN` the same way;
do not paste credentials into the shell history, source files, or issue reports.
Optional dotenv loading is explicit (`--use-dotenv`); it is not used by
device enumeration. The following reference block contains placeholders only:

```dotenv
GEMINI_API_KEY=<GEMINI_API_KEY>
HA_TOKEN=<HA_LONG_LIVED_TOKEN>
HA_DRY_RUN=true
HA_URL=http://homeassistant.local:8123
GEMINI_MODEL=gemini-live-1
GEMINI_THINKING_LEVEL=MINIMAL
GEMINI_VOICE=Aoede
AUDIO_DEVICE_MATCH=Jabra
MAX_SESSION_SECONDS=300
SILENCE_TIMEOUT_SECONDS=15
DEFAULT_ROOM=living_room
DATA_DIR=data
```

For a real installation, copy `house_config.example.json` to the gitignored
`data/house_config.json` (create `data/` if needed) and replace the example
entity IDs, aliases and room hints. Add custom room names as keys under
`room_device_hints` on the hub or local app. Remove the obsolete `room_speakers`
key from older configs. Restart the app after
editing it. A missing file uses generic defaults; an invalid file stops HA
client setup. Set `HOUSE_CONFIG_PATH` locally to use a different file. JSON
fields replace their defaults; omit `read_entities` to get the generic read
inventory plus your configured writes, or set it explicitly to control reads.
Omit `device_cheatsheet` to generate it from `write_entities`. Permanent safety
blocks and the fireplace alarm and voice interlocks still apply. The inventory
and room hints inform the Gemini prompt, so do not put credentials in this file.
Set `HA_ALARM_ENTITY` separately to select the alarm interlock entity,
`SPEAKER_ROLES` (a JSON name-to-role map) for enrolled speaker roles.

```powershell
uv run ha-voice --list-models
uv run ha-voice --run
uv run ha-voice --run --once --model 'YOUR_LIVE_MODEL_ID'
```

Use an audio-capable Live model available to your account. The default is
`gemini-live-1` with `MINIMAL` thinking. For other models, use `--model` and
`--thinking-level NONE` if thinking levels are unsupported. `--run` waits for the
wake word; add `--push-to-talk` to press Enter instead. `--once` starts a single
session immediately. Input is 16 kHz mono
PCM16 and output is 24 kHz mono PCM16, with device-rate fallback. Interruption
clears queued audio; sound already buffered by Windows/device drivers may
continue briefly. The prototype has no software echo canceller. Use moderate
volume and verify barge-in and echo behaviour on your device.

## Phase 1 checks

```powershell
uv run ha-voice --test-alarm
uv run ha-voice --enroll Alex
uv run ha-voice --test-voice-id --voice-threshold 0.58
uv run ha-voice --run --once
```

`--test-alarm` reads the live `HA_ALARM_ENTITY`
(`alarm_control_panel.home_alarm` by default), even in dry run. A REST
result is diagnostic only: authorization requires an authenticated, subscribed
WebSocket and fresh `disarmed` confirmation. A state query runs every half of
`ALARM_STALE_SECONDS` (30 seconds by default). If confirmation fails or expires,
the interlock stops the session and clears queued playback, just as it does on
arming or disconnect. It cannot undo requests already sent.
`--no-alarm-guard` (or `ALARM_GUARD_ENABLED=false`) is for
dry-run debugging only.

Enrollment records four three-second clips, saves local embeddings (not raw
audio), and prints sample consistency and inference times. Protect the biometric
data in `VOICEPRINTS_PATH` (`data/voiceprints.json`); do not share it. The local
ONNX model downloads on first enrollment or first use with existing voiceprints.
Without enrollment, HA writes and Office Google tools are locked by
default; HA reads are not gated by speaker matching. Each verdict expires after
`VOICE_ID_MAX_VERDICT_AGE_S` (10 seconds by default). Voice ID re-scores after
each additional second of voiced audio, or after 0.4 seconds of new speech when
an action is requested. Gemini interruptions reset verification. Tune
`VOICE_ID_VAD_RMS` (90 by default) for your room.
`--no-voice-id` is for HA dry-run debugging only and disables Office Google tools.
Optionally set `VOICE_ID_MODEL_SHA256` to pin the model checksum,
including when cached. Speaker matching is not liveness detection and does not
bypass the HA write allowlist. `Latency | ...` lines report capture-to-first-PCM
timing (or `overlap`), speaker inference/wait, and tool dispatch.

## Home Assistant safety

Dry run is the default: HA tools simulate actions, and snapshots are unavailable.
With `HA_TOKEN` configured, the alarm guard still reads HA unless explicitly
disabled for dry-run debugging.
Gating still applies in dry run. The model cannot supply HA URLs, arbitrary
service names, multiple entities, or area/device targets. Only the two fireplace
power buttons and the exact `Off` / `Level 1`–`Level 6` heat selector are eligible
for fireplace writes, and only with a fresh disarmed alarm and verified speaker.
Fireplace safety/configuration, locks, alarm controls, and the specified
thermostat cannot be changed by voice. Before enabling live mode, independently
verify the allowlisted hardware and group
membership (especially `light.upstairs`), and that allowed calls do not trigger
downstream automations for prohibited equipment. The gate only controls calls
made by this app; it cannot constrain Home Assistant's own automations.

Set `HA_DRY_RUN=false` only after those checks, preferably with a trusted HTTPS
`HA_URL`. The default URL is plaintext on the LAN.
Camera JPEGs are sent to Gemini only when the snapshot tool is invoked; review
privacy requirements before enabling real home data.

## Gemini Live usage

Run `uv run ha-voice --cost` to see local totals for today, this month, and all
time, plus the five latest sessions. It needs no audio device or network. During
Live sessions the app records only reported token counts and estimated costs
in `data/usage_ledger.json`. Set `USD_TO_GBP` or `MONTHLY_CREDIT_GBP` to change
the conversion rate or credit display; historical entries keep their original
conversion rate. Estimates use the configured price table and the usage metadata
received from Gemini, not Google's billing records.

## Office Gmail and Google Calendar

Enable the Gmail and Google Calendar APIs in your Google Cloud project and
save a Desktop OAuth client file as `data/google_client_secret.json` (or set
`GOOGLE_CLIENT_SECRET_PATH`). Authorise each account under a distinct local label:

```powershell
uv run ha-voice --auth-google personal
uv run ha-voice --test-google
uv run ha-voice --run --room office
```

Tokens are stored locally in `data/google_tokens.json`; keep both OAuth files
private. Office voice tools require a confirmed disarmed alarm and a
high-confidence enrolled admin speaker. They search/read email, save drafts
for manual sending, and list calendar events. No tool sends email or modifies
the calendar. Set `GOOGLE_DEFAULT_ACCOUNT` to choose the default account for a
new draft when several are connected. Tool results go to Gemini for the current
request, so use the feature only where that disclosure and spoken playback are
appropriate.

## Raspberry Pi 5

Use 64-bit Raspberry Pi OS, Python 3.12+, `uv`, and the system PortAudio
runtime (`libportaudio2` on Debian-based systems). Re-run `--list-devices` and
`--test-audio` for ALSA/PipeWire endpoints. The prototype needs a terminal for
interactive mode. No HA server changes
or deployment are required to run the prototype locally on Windows.

## LAN hub and satellites

On the hub, configure the TLS certificate names before creating the identity.
The defaults cover only `localhost` and `127.0.0.1`. For LAN access, configure
the actual hub hostname or address in `HUB_TLS_SAN_DNS` or `HUB_TLS_SAN_IPS`
(JSON arrays). Example values (replace the documentation IP for your LAN):

```dotenv
HUB_TLS_SAN_DNS=["voice-hub.local"]
HUB_TLS_SAN_IPS=["192.0.2.10"]
```

Then create the TLS identity and provision one token per room:

```powershell
uv run ha-voice --init-hub-tls
uv run ha-voice --provision-satellite office
```

Keep the hub and CA private keys on the hub. The CA private key lives in
`data/tls_ca/hub_ca.key`; if upgrading, move any old `data/tls/hub_ca.key` there
before starting the hub container. Copy **only** `data/tls/hub_ca.crt`
to each satellite over a trusted channel. Put the room token into the
satellite's `SATELLITE_TOKEN` environment variable using your approved secret
injection method, or [use a systemd credential](deploy/pi-zero/README.md).
The hub stores only token digests. Provisioning refuses to print a token when
stdout is not a terminal unless you explicitly pass `--allow-non-tty-token`.
Running provisioning again rotates that room's token. The hub checks for
changes every second and expires its cached registry after five seconds
without a successful refresh.

```powershell
uv run ha-voice --hub
uv run ha-voice --satellite --hub-url wss://voice-hub.local:8765
```

The hub requires a fresh disarmed Home Assistant alarm confirmation before
starting a session. Satellites listen locally and stream microphone audio only
after the hub accepts a wake. The authenticated token determines the room.
Use a hub hostname or IP listed in its certificate.

### ESPHome voice satellites

For a device running ESPHome firmware with API voice audio and speaker support,
copy `esphome_satellites.example.json` to the gitignored
`data/esphome_satellites.json`. Replace the documentation addresses and the key
placeholders with each device's host and a private base64-encoded 32-byte Noise
key. The hub connects over the encrypted native API; it does not accept
unencrypted devices or use a UDP audio port. Use one satellite per room and do
not give Home Assistant a competing voice-assistant subscription to that
device. A native API wake request without a measured RMS has lower priority
than a simultaneous WebSocket wake with measured audio.
The firmware must support native PCM playback while idle to use timer chimes,
and must flush its speaker on stream end for immediate interruption.

### Room timers, reminders, and Sonos favourites

Set, list or cancel timers and reminders by voice in any room. Timers are stored in memory,
stay scoped to their originating room, and play a chime (plus a Gemini `Aoede` spoken alert when
labeled, with chime-only fallback if offline). Reminders persist in `REMINDERS_PATH`
(`data/reminders.json` locally or `/app/state/reminders.json` in Docker), support wall-clock
times in `timezone` (`Europe/London` by default) and `daily` / `weekdays` / `weekly` repeats,
and can target a single room or `all`. When the Home Assistant alarm is armed (or the target
room satellite is offline), reminders stay silent on speakers and fall back to an allowlisted
Home Assistant mobile notification configured via `reminder_notify_service` or
`speaker_notify_services` (e.g. `{"alice": "notify.mobile_app_phone"}`) in `data/house_config.json`.
To customize the alert chime, set `TIMER_CHIME_PATH` to a pre-rendered 24 kHz mono PCM16 WAV
of up to three seconds (otherwise a built-in chime is synthesized).

For an allowlisted Sonos media player, ask to play a favourite by its exact
name. The assistant can check Home Assistant's `source_list` first.

### Local MCP sidecars, curated newsfeeds, and live web search (`mcp_lookup`)

Optionally copy `mcp_servers.example.json` to the gitignored `data/mcp_servers.json` to connect
local HTTP JSON-RPC MCP sidecars over a private Docker network (see `deploy/mcp-bridge/README.md`).

- **Fast Path:** `anylist_read` and `anylist_add_item` talk directly to the local `anylist` MCP with no extra LLM hop (writes require a verified household speaker). `ha_get_state` also returns localised `last_changed` / `last_updated` timestamps.
- **Tier 2 (`mcp_lookup`, non-blocking):** `gemini-decision-2` routes each question to either the 1–3 relevant local MCP servers (including a whole-house read-only Home Assistant history/logbook subset `homeassistant_ro`, admin-only deep Home Assistant troubleshooting `homeassistant_diag` with automation traces/configs/logs, HotUKDeals, Yahoo Finance, UK property tools, and whole-house admin-only `pi_health`), built-in curated RSS newsfeeds (BleepingComputer, The Hacker News, BBC News UK, BBC Technology — disable with `NEWS_FEEDS_ENABLED=false`), or native Google Search grounding (`WEB_SEARCH_ENABLED=false` to disable). It picks `gemini-3.5-flash-lite` (quick lookups) or `gemini-4-helium` (multi-step synthesis and HA diagnostics), enforces server `access`, runs fail-closed prompt-injection screening on external/news/web outputs, and records all Tier-2 usage into `usage_ledger.json`.
- High-risk financial trading servers (`trading212`) are rejected by configuration validation. Verify configured servers with `uv run ha-voice --test-mcp`.

For Docker on the Pi 5, make `data/hub_state/` and `models/` writable by UID 1000,
provision TLS and tokens on the host, and supply the existing
configuration through the Compose environment file. Set `HUB_BIND_IP` in the
local `.env` to an address assigned to the hub for LAN access; otherwise Compose
publishes on loopback only. Run `docker compose up --build -d`. Compose
mounts trust files and the registry read-only, masks `data/tls_ca/`, and writes
logs and usage data to `data/hub_state/`. The hub does not need PortAudio or a sound device.
