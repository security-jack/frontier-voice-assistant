import argparse
import asyncio
import io
import logging
import sys
import threading
import time
from contextlib import AsyncExitStack
from pathlib import Path

from pydantic import ValidationError

from .alarm_guard import ALARM_STATES, AlarmGuard, fetch_alarm_state
from .audio import MIC_RATE, AudioBackendError, AudioEngine, collect_pcm, list_audio_devices, resolve_devices, run_loopback_test
from .config import Settings
from .google_client import GoogleAuthError, GoogleWorkspaceClient, authorize_google_account
from .ha_client import HomeAssistantClient
from .hub_server import VoiceHubServer
from .live_client import LiveClient, list_live_models
from .mcp_bridge import McpHttpClient, load_mcp_servers
from .mcp_router import McpLookupRouter
from .ota import OtaError, OtaSlotManager, build_ota_release, init_ota_keys
from .policy import UnknownRoomError, normalize_room
from .reminders import ReminderManager
from .satellite_client import SatelliteClient
from .satellite_protocol import SatelliteRegistry, init_hub_tls
from .telemetry import TelemetryRecorder, pcm_stats
from .timers import TimerManager
from .usage import UsageLedger
from .voice_id import Embedding, SherpaExtractor, VoiceProfileStore, ensure_model
from .wake_word import WAKE_MODELS, WakeWordDetector, drain_cooldown, make_sleep_chime, make_wake_chime, wait_for_wake_word


async def _wait_for_enter() -> bool:
    # Unlike asyncio.to_thread(input), a blocked daemon reader won't delay Ctrl+C shutdown.
    loop = asyncio.get_running_loop()
    ready: asyncio.Future[bool] = loop.create_future()

    def deliver(entered: bool) -> None:
        if not ready.done():
            ready.set_result(entered)

    def read_input() -> None:
        try:
            input("Press Enter to start a session, or Ctrl+C to exit. ")
            entered = True
        except (EOFError, OSError):
            entered = False
        try:
            loop.call_soon_threadsafe(deliver, entered)
        except RuntimeError:
            pass  # Loop already closed.

    threading.Thread(target=read_input, daemon=True).start()
    return await ready


async def _open_wake_listener(stack: AsyncExitStack, settings: Settings) -> tuple[AudioEngine, WakeWordDetector]:
    detector = stack.enter_context(WakeWordDetector(settings.wake_word, probability_cutoff=settings.wake_word_threshold))
    audio = await stack.enter_async_context(AudioEngine(
        settings.audio_device_match, settings.input_device_index, settings.output_device_index,
        vad_rms=settings.voice_id_vad_rms,
    ))
    return audio, detector


def _print_listening(detector: WakeWordDetector) -> None:
    print(f"Listening for '{detector.phrase}'... (Ctrl+C to exit)", flush=True)


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    if getattr(args, "init_ota_keys", False):
        if settings.ota_private_key_dir.resolve().is_relative_to(settings.ota_dir.resolve()):
            raise OtaError("Keep the OTA private key outside the hub OTA directory.")
        _, public_path = init_ota_keys(settings.ota_private_key_dir, settings.ota_public_key_path)
        print(f"OTA signing key generated. Distribute only the public key: {public_path}")
        return 0
    if wheel := getattr(args, "build_ota_release", None):
        version = args.ota_version
        if version is None:
            parts = wheel.stem.split("-")
            if len(parts) < 5:
                raise OtaError("Could not infer a version from the wheel filename; use --ota-version.")
            version = parts[1]
        release = build_ota_release(
            wheel, settings.ota_private_key_dir / "ota_signing.key", settings.ota_dir, version=version,
        )
        print(f"OTA release {release.version} ready: {release.filename}")
        return 0
    if getattr(args, "ota_check_rollback", False):
        slots = OtaSlotManager(settings.ota_root)
        rolled_back = slots.prepare_boot() if args.ota_boot else slots.rollback_if_unhealthy()
        print("Rolled back an unhealthy OTA slot." if rolled_back else "No OTA rollback needed.")
        return 0
    if args.init_hub_tls:
        directory = settings.hub_tls_cert_path.parent
        if (
            settings.hub_tls_cert_path != directory / "hub_server.crt"
            or settings.hub_tls_key_path != directory / "hub_server.key"
            or settings.hub_ca_cert_path != directory / "hub_ca.crt"
        ):
            raise ValueError("TLS initialisation requires the standard TLS filenames in one directory.")
        ca_cert, _, _ = init_hub_tls(directory, san_ips=settings.hub_tls_san_ips, san_dns=settings.hub_tls_san_dns)
        print(f"Hub TLS ready. Copy only the CA certificate to your satellites: {ca_cert}")
        return 0
    if args.provision_satellite is not None:
        if not sys.stdout.isatty() and not getattr(args, "allow_non_tty_token", False):
            print("Refusing to print a satellite token to non-TTY stdout. Use --allow-non-tty-token to opt in.",
                  file=sys.stderr)
            return 1
        rooms = settings.house_config.rooms
        room = normalize_room(args.provision_satellite, known_rooms=rooms)
        token = SatelliteRegistry(settings.satellites_path, known_rooms=rooms).provision(room)
        print(f"Satellite token for {room} (shown once; store it securely):\n{token}", flush=True)
        return 0
    telemetry = None
    if settings.debug_telemetry:
        telemetry = TelemetryRecorder(True, settings.debug_log_path)
        print(f"Debug telemetry enabled -> {settings.debug_log_path}", flush=True)
        telemetry.emit(
            "session_config", model=settings.gemini_model, thinking_level=settings.gemini_thinking_level,
            wake_word=settings.wake_word, wake_threshold=settings.wake_word_threshold,
            voice_id_threshold=settings.voice_id_threshold, voice_id_vad_rms=settings.voice_id_vad_rms,
            ha_dry_run=settings.ha_dry_run, silence_timeout_s=settings.silence_timeout_seconds,
            room=settings.default_room,
        )
    if args.hub:
        await VoiceHubServer(settings, telemetry=telemetry).run()
        return 0
    if args.satellite:
        return await SatelliteClient(settings, telemetry=telemetry).run() or 0
    if args.cost:
        # Windows pipes otherwise use the local ANSI code page even when the
        # terminal (or captured CLI output) expects UTF-8.
        if isinstance(sys.stdout, io.TextIOWrapper) and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8")
        print(UsageLedger(settings.usage_ledger_path).format_report(settings.monthly_credit_gbp))
        return 0
    if args.test_alarm:
        state = await fetch_alarm_state(settings)
        allowed = False
        if state == "disarmed":
            async with AlarmGuard(settings, telemetry=telemetry) as diagnostic_guard:
                allowed = diagnostic_guard.is_disarmed()
        print(f"{settings.ha_alarm_entity} (REST): {state if state in ALARM_STATES else 'unavailable'} | "
              f"Voice control: {'ALLOWED' if allowed else 'LOCKED'} (requires fresh WebSocket confirmation)")
        return 0 if allowed else 1
    if args.enroll is not None or args.test_voice_id:
        return await _voice_sample(settings, args.enroll, append=args.add, telemetry=telemetry)
    if args.test_audio:
        await run_loopback_test(
            match=settings.audio_device_match,
            input_idx=settings.input_device_index,
            output_idx=settings.output_device_index,
        )
        return 0
    if args.test_wake_word:
        async with AsyncExitStack() as stack:
            audio, detector = await _open_wake_listener(stack, settings)
            _print_listening(detector)
            while True:
                prob = await wait_for_wake_word(audio, detector, telemetry=telemetry)
                print(f"{detector.phrase} detected: probability={prob:.3f} "
                      f"threshold={detector.probability_cutoff:.3f}", flush=True)
    if args.list_models:
        models = await list_live_models(settings.gemini_api_key)
        print("\n".join(models) if models else "No Live models found for this account.")
        return 0
    if args.auth_google is not None:
        email = await authorize_google_account(settings.google_client_secret_path, settings.google_tokens_path, args.auth_google)
        print(f"Connected Google account: {email}")
        return 0
    if args.test_google:
        async with GoogleWorkspaceClient(settings) as google:
            accounts = google.configured_accounts()
            if not accounts:
                raise GoogleAuthError("No Google accounts connected. Run --auth-google first.")
            result = await google.list_calendar_events()
            print(f"Connected Google accounts: {', '.join(accounts)}")
            print(f"Upcoming Calendar events: {len(result['events'])}")
        return 0
    if args.test_mcp:
        servers = load_mcp_servers(settings.mcp_servers_path)
        if not servers:
            print(f"No MCP servers configured in {settings.mcp_servers_path}.")
            return 1
        failed = 0
        async with McpHttpClient(servers) as mcp_client:
            for name, cfg in servers.items():
                try:
                    tools = await mcp_client.list_tools(name, include_writes=True)
                    print(f"OK   {name:18s} ({cfg.category:8s} / {cfg.access:9s}): {len(tools)} tool(s)")
                except Exception as exc:
                    failed += 1
                    print(f"FAIL {name:18s} ({cfg.category:8s} / {cfg.access:9s}): {type(exc).__name__}")
        return 0 if failed == 0 else 1
    async with AsyncExitStack() as stack:
        ha = await stack.enter_async_context(HomeAssistantClient(settings))
        google = await stack.enter_async_context(GoogleWorkspaceClient(settings))
        mcp_servers = load_mcp_servers(settings.mcp_servers_path)
        mcp_router: McpLookupRouter | None = None
        if mcp_servers or settings.web_search_enabled or settings.news_feeds_enabled:
            mcp_client = await stack.enter_async_context(McpHttpClient(mcp_servers))
            mcp_router = McpLookupRouter(settings, mcp_client)
            stack.push_async_callback(mcp_router.aclose)
        guard = AlarmGuard(settings, telemetry=telemetry) if settings.alarm_guard_required else None
        timers = TimerManager(on_expire=lambda timer: live.play_timer_alert(timer), known_rooms=settings.house_config.rooms)
        reminders = ReminderManager(
            settings.reminders_path, on_due=lambda reminder: live.play_reminder_alert(reminder),
            known_rooms=settings.house_config.rooms, timezone_name=settings.house_config.timezone,
        )
        live = LiveClient(
            settings, ha, google=google, alarm_guard=guard, telemetry=telemetry,
            timers=timers, reminders=reminders, mcp_router=mcp_router,
        )
        stack.push_async_callback(timers.aclose)
        stack.push_async_callback(reminders.aclose)
        if guard is not None:
            await stack.enter_async_context(guard)
        await reminders.start()
        await live.prepare_voice_id()
        if live.voice_verifier is not None:
            stack.callback(live.voice_verifier.close)
        if not args.once and not args.push_to_talk and settings.wake_word_enabled:
            audio, detector = await _open_wake_listener(stack, settings)
            live.set_persistent_audio(audio)
            stack.callback(live.set_persistent_audio, None)
            alarm_allows = guard.is_disarmed if guard is not None else None
            wake_chime = make_wake_chime() if settings.wake_chime_enabled else b""
            sleep_chime = make_sleep_chime() if settings.wake_chime_enabled else b""
            while True:
                _print_listening(detector)
                await wait_for_wake_word(audio, detector, alarm_allows=alarm_allows, telemetry=telemetry)
                audio.clear_output()
                ignore_voice_before_ts = 0.0
                if wake_chime:
                    audio.enqueue_output(wake_chime)
                    audio.finish_response()
                    ignore_voice_before_ts = time.monotonic() + 0.15
                await live.run_session(audio=audio, ignore_voice_before_ts=ignore_voice_before_ts)
                if sleep_chime and (alarm_allows is None or alarm_allows()):
                    audio.enqueue_output(sleep_chime)
                    audio.finish_response()
                await drain_cooldown(audio, detector, settings.wake_word_cooldown_s)
        while args.once or await _wait_for_enter():
            print(f"Requested {settings.gemini_model} session. Ctrl+C to exit.", flush=True)
            ran = await live.run_session()
            print("Session ended.", flush=True)
            if args.once:
                return 0 if ran else 1
    return 0


async def _voice_sample(
    settings: Settings, name: str | None, *, append: bool = False, telemetry: TelemetryRecorder | None = None,
) -> int:
    store = VoiceProfileStore(settings.voiceprints_path, settings.voice_id_model_path.name)
    if name is None and not store.enrolled:
        print("FAIL: no voiceprints enrolled. Run --enroll NAME first.")
        return 1
    path = await ensure_model(
        settings.voice_id_model_path, settings.voice_id_model_url, sha256=settings.voice_id_model_sha256,
    )
    extractor = await asyncio.to_thread(SherpaExtractor, path, settings.voice_id_threads)
    samples: list[Embedding] = []
    count = 4 if name is not None else 1
    inference_ms = 0.0
    for index in range(count):
        input(f"Sample {index + 1}/{count}: press Enter when ready. ")
        async with AudioEngine(
            settings.audio_device_match, settings.input_device_index, settings.output_device_index,
            vad_rms=settings.voice_id_vad_rms,
        ) as audio:
            print("Speak naturally now (3 seconds).", flush=True)
            pcm = await collect_pcm(audio, 3.0, voiced_only=True)
        enough_audio = len(pcm) >= round(0.6 * MIC_RATE) * 2
        if telemetry is not None and telemetry.enabled:
            rms, dbfs = pcm_stats(pcm)
            telemetry.emit("voice_sample_capture", sample=index + 1, audio_ms=len(pcm) * 1000 / (2 * MIC_RATE),
                           rms=rms, dbfs=dbfs, ok=enough_audio)
        if not enough_audio:
            print("FAIL: not enough speech captured. Check microphone selection and speak clearly.")
            return 1
        started = time.perf_counter()
        samples.append(await asyncio.to_thread(extractor, pcm))
        inference_ms = (time.perf_counter() - started) * 1000
        if telemetry is not None and telemetry.enabled:
            telemetry.emit("voice_sample_inference", sample=index + 1, inference_ms=inference_ms)
        if name is not None:
            print(f"Sample {index + 1}: inference {inference_ms:.0f} ms")
    if name is not None:
        consistency = store.enroll(name, samples, append=append)
        if telemetry is not None and telemetry.enabled:
            telemetry.emit("voice_enrollment", score=consistency, samples=store.sample_count(name), append=append)
        print(f"Saved voiceprint for {name!r} ({store.sample_count(name)} samples). "
              f"Mean pairwise cosine consistency: {consistency:.3f}")
        return 0
    speaker, score = store.match(samples[0])
    passed = speaker is not None and score >= settings.voice_id_threshold
    if telemetry is not None and telemetry.enabled:
        telemetry.emit("voice_sample_match", speaker=speaker, score=score, threshold=settings.voice_id_threshold, ok=passed)
    print(f"{'PASS' if passed else 'FAIL'}: match={speaker!r} | cosine={score:.3f} | "
          f"threshold={settings.voice_id_threshold:.3f} | inference={inference_ms:.0f} ms")
    return 0 if passed else 1


def _suppress_transport_logs() -> None:
    # Both HTTPX backends log full request URLs. Gemini can use httpx2, which
    # has a separate logger. Stop child records bypassing the parent level, too.
    for name in ("httpx", "httpx2", "httpcore", "google_genai", "google.genai", "websockets", "aiohttp"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.CRITICAL)
        logger.propagate = False
        if not any(isinstance(handler, logging.NullHandler) for handler in logger.handlers):
            logger.addHandler(logging.NullHandler())


def main() -> int:
    parser = argparse.ArgumentParser(prog="ha-voice", description="Jabra Home Assistant voice prototype")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--list-devices", action="store_true")
    actions.add_argument("--test-audio", action="store_true")
    actions.add_argument("--list-models", action="store_true")
    actions.add_argument("--auth-google", nargs="?", const="default", metavar="LABEL",
                         help="Authorise a Gmail/Calendar account (e.g. --auth-google personal).")
    actions.add_argument("--test-google", action="store_true", help="Check connected Google accounts and upcoming calendar count.")
    actions.add_argument("--test-mcp", action="store_true", help="Verify configured local MCP sidecar endpoints and list tools.")
    actions.add_argument("--enroll", metavar="NAME", help="Record four samples on the selected Jabra mic.")
    actions.add_argument("--test-voice-id", action="store_true")
    actions.add_argument("--test-alarm", action="store_true")
    actions.add_argument("--test-wake-word", action="store_true", help="Print local wake detections without Gemini.")
    actions.add_argument("--cost", action="store_true", help="Show local Gemini Live usage and estimated costs.")
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--hub", action="store_true", help="Start the TLS LAN voice hub.")
    actions.add_argument("--satellite", action="store_true", help="Connect local audio to the hub using SATELLITE_TOKEN.")
    actions.add_argument("--init-hub-tls", action="store_true", help="Generate a local hub CA and server certificate.")
    actions.add_argument("--provision-satellite", metavar="ROOM", help="Create or rotate a room's satellite token.")
    parser.add_argument("--allow-non-tty-token", action="store_true", help="Allow provisioning to print to non-TTY stdout.")
    actions.add_argument("--init-ota-keys", action="store_true", help="Generate an offline OTA signing keypair.")
    actions.add_argument("--build-ota-release", type=Path, metavar="WHEEL", help="Build a signed OTA release from a wheel.")
    actions.add_argument("--ota-check-rollback", action="store_true", help="Roll back an unhealthy OTA slot.")
    parser.add_argument("--ota-version", help="Override the OTA version inferred from the wheel filename.")
    parser.add_argument("--ota-boot", action="store_true", help="Mark the pending slot's first systemd boot attempt.")
    parser.add_argument("--hub-url", help="Override the satellite's wss:// hub URL.")
    parser.add_argument("--add", action="store_true",
                        help="Append new samples to an existing speaker profile (e.g. from across the room).")
    parser.add_argument("--once", action="store_true", help="Start one session immediately.")
    parser.add_argument("--push-to-talk", action="store_true", help="With --run, press Enter to start each session.")
    parser.add_argument("--room",
                        help="Room name for this device (use 'office' for Gmail and Google Calendar tools).")
    parser.add_argument("--wake-word", type=str.lower, choices=tuple(WAKE_MODELS), help="Override the wake word model.")
    parser.add_argument("--wake-threshold", type=float, metavar="FLOAT", help="Override the wake cutoff (0 to 1).")
    parser.add_argument("--no-chime", action="store_true", help="Disable wake and sleep chimes.")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug telemetry logs and JSONL trace.")
    parser.add_argument("--debug-log", type=Path, help="Path for JSONL debug telemetry output.")
    parser.add_argument("--model", help="Override the Gemini Live model.")
    parser.add_argument("--thinking-level", help="Gemini thinking level, or NONE to omit.")
    parser.add_argument("--voice-threshold", type=float, metavar="FLOAT")
    parser.add_argument("--no-voice-id", action="store_true",
                        help="Bypass speaker verification in HA dry-run mode; disables Office Google tools.")
    parser.add_argument("--no-alarm-guard", action="store_true", help="Disable the interlock in dry-run mode only.")
    parser.add_argument("--use-dotenv", action="store_true", help="Opt in to runtime .env loading.")
    args = parser.parse_args()
    if args.ota_version is not None and args.build_ota_release is None:
        parser.error("--ota-version requires --build-ota-release")
    if args.ota_boot and not args.ota_check_rollback:
        parser.error("--ota-boot requires --ota-check-rollback")
    if args.add and args.enroll is None:
        parser.error("--add requires --enroll")
    if (args.once or args.model) and not args.run:
        parser.error("--once and --model require --run")
    if args.push_to_talk and not args.run:
        parser.error("--push-to-talk requires --run")
    if args.hub_url is not None and not args.satellite:
        parser.error("--hub-url requires --satellite")
    if args.allow_non_tty_token and args.provision_satellite is None:
        parser.error("--allow-non-tty-token requires --provision-satellite")
    if args.wake_threshold is not None and not 0 <= args.wake_threshold <= 1:
        parser.error("--wake-threshold must be between 0 and 1")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _suppress_transport_logs()
    try:
        if args.list_devices:
            devices = list_audio_devices()
            for device in devices:
                print(f"[{device.index:2}] {device.name} ({device.hostapi})  "
                      f"in={device.max_input_channels} out={device.max_output_channels} "
                      f"default={device.default_samplerate:g} Hz")
            if not devices:
                print("No PortAudio devices detected.")
            try:
                mic, speaker = resolve_devices()
                print(f"Jabra selection: input [{mic.index}], output [{speaker.index}].")
            except ValueError:
                print("No matching Jabra input/output pair detected.")
            return 0
        overrides: dict[str, str | float | bool | Path] = {}
        if args.hub_url is not None:
            overrides["satellite_hub_url"] = args.hub_url
        if args.room is not None:
            overrides["default_room"] = args.room
        if args.debug:
            overrides["debug_telemetry"] = True
        if args.debug_log is not None:
            overrides["debug_log_path"] = args.debug_log
        if args.model:
            overrides["gemini_model"] = args.model
        if args.thinking_level is not None:
            overrides["gemini_thinking_level"] = args.thinking_level
        if args.voice_threshold is not None:
            overrides["voice_id_threshold"] = args.voice_threshold
        if args.wake_word is not None:
            overrides["wake_word"] = args.wake_word
        if args.wake_threshold is not None:
            overrides["wake_word_threshold"] = args.wake_threshold
        if args.no_chime:
            overrides["wake_chime_enabled"] = False
        if args.no_voice_id:
            overrides["voice_id_enabled"] = False
        if args.no_alarm_guard:
            overrides["alarm_guard_enabled"] = False
        try:
            settings = Settings(
                _env_file=".env" if args.use_dotenv and not args.cost else None, **overrides,  # type: ignore[call-arg, arg-type]
            )
        except ValidationError as exc:
            if args.room is not None and any(
                isinstance(error.get("ctx", {}).get("error"), UnknownRoomError)
                for error in exc.errors(include_input=False)
            ):
                parser.error("--room requires a known room")
            raise
        logging.getLogger("ha_voice").setLevel(logging.DEBUG if settings.debug_telemetry else logging.NOTSET)
        if args.no_alarm_guard and not settings.ha_dry_run:
            parser.error("--no-alarm-guard requires Home Assistant dry-run mode")
        if args.no_voice_id and not settings.ha_dry_run:
            parser.error("--no-voice-id requires Home Assistant dry-run mode")
        if args.provision_satellite is not None:
            try:
                args.provision_satellite = normalize_room(args.provision_satellite, known_rooms=settings.house_config.rooms)
            except ValueError:
                parser.error("--provision-satellite requires a known room")
        if args.satellite:
            settings.satellite_token = settings.resolve_satellite_token()
            if not settings.satellite_token:
                parser.error("--satellite requires SATELLITE_TOKEN or the systemd satellite_token credential")
        return asyncio.run(_run(args, settings))
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    except (GoogleAuthError, OtaError) as exc:
        print(str(exc))
        return 1
    except Exception as exc:
        if isinstance(exc, AudioBackendError) or type(exc).__name__ == "PortAudioError":
            print("Audio error: check that PortAudio is installed and the USB speakerphone is connected and not in exclusive use.")
            return 1
        # Avoid traceback dumps from SDK errors that can contain request/response data.
        print(f"Operation failed ({type(exc).__name__}). Check audio selection, service configuration and access.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
