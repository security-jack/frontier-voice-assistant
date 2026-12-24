"""TLS hub: one authenticated satellite owns the active voice session."""

import asyncio
import base64
import hashlib
import logging
import math
import time
from collections.abc import Collection
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import MultipleValuesError
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from .alarm_guard import AlarmGuard
from .audio import PLAY_RATE, is_voiced
from .config import Settings
from .esphome_bridge import EsphomeAudioBridge, EsphomeSatelliteManager, load_esphome_satellites
from .google_client import GoogleWorkspaceClient
from .ha_client import HomeAssistantClient
from .live_client import LiveClient
from .mcp_bridge import McpHttpClient, load_mcp_servers
from .mcp_router import McpLookupRouter
from .ota import OtaError, load_hub_ota_release, open_ota_file, parse_version
from .policy import normalize_room
from .reminders import ReminderInfo, ReminderManager
from .satellite_protocol import (
    AUDIO_ANNOUNCEMENT, AUDIO_DOWN, AUDIO_UP, MAX_AUDIO_FRAME, MAX_AUDIO_PCM, MAX_OTA_CHUNK, WIRE_LOGGER, SatelliteRegistry,
    decode_control, encode_control, make_server_ssl_context, pack_audio, pack_ota_chunk, unpack_audio,
)
from .telemetry import TelemetryRecorder
from .timers import TimerInfo, TimerManager
from .tts import MAX_ALERT_PCM_BYTES, announcement_pcm
from .voice_id import ParallelVoiceVerifier, create_verifier
from .wake_word import TIMER_CHIME_MAX_SECONDS

log = logging.getLogger(__name__)
_CLEAR_OUTPUT = encode_control("clear_output")
_OUTPUT_END = encode_control("output_end")
_ALERT_CONTROLS = {"announcement_start", "announcement_end", "timer_alert"}
_ALERT_CHUNK = 16_384
_SLEEP_END = encode_control("session_end", play_sleep_chime=True)
_SILENT_END = encode_control("session_end", play_sleep_chime=False)
_OUTBOUND_LIMIT = 64
_MAX_CONNECTIONS = 16
_AUTH_RECHECK_S = 1.0
_REGISTRY_REFRESH_TIMEOUT_S = 1.0


def _control_type(frame: str) -> str | None:
    try:
        kind = decode_control(frame).get("type")
        return kind if isinstance(kind, str) else None
    except ValueError:
        return None


class RemoteAudioBridge:
    """Event-loop-only PCM bridge compatible with the Live audio session."""

    def __init__(
        self, send_queue: asyncio.Queue[str | bytes] | None = None, *, vad_rms: float = 90.0, output_end: bool = False,
    ):
        self.mic_queue: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=60)
        self.send_queue = send_queue if send_queue is not None else asyncio.Queue(maxsize=_OUTBOUND_LIMIT)
        self._vad_rms = vad_rms
        self._last_speech = time.monotonic()
        self._playback_until = 0.0
        self.dropped_output_chunks = 0
        self.dropped_output_bytes = 0
        self._warned_drop = False
        self._supports_output_end = output_end
        self._sent_audio = False

    def feed_mic(self, pcm16: bytes, captured_ts: float) -> None:
        if is_voiced(pcm16, self._vad_rms):
            self._last_speech = captured_ts
        if self.mic_queue.full():
            self.mic_queue.get_nowait()
        self.mic_queue.put_nowait((pcm16, captured_ts))

    def enqueue_output(self, pcm24k_bytes: bytes) -> None:
        if len(pcm24k_bytes) % 2:
            return
        for offset in range(0, len(pcm24k_bytes), MAX_AUDIO_PCM):
            # Leave space for an immediate clear and session_end, even on a slow link.
            limit = self.send_queue.maxsize or _OUTBOUND_LIMIT
            audio_limit = limit - 2 if limit > 2 else limit
            if self.send_queue.qsize() >= audio_limit:
                dropped = len(pcm24k_bytes) - offset
                self.dropped_output_bytes += dropped
                self.dropped_output_chunks += (dropped + MAX_AUDIO_PCM - 1) // MAX_AUDIO_PCM
                if not self._warned_drop:
                    self._warned_drop = True
                    log.warning("Hub output queue congested; dropping satellite audio.")
                return
            pcm = pcm24k_bytes[offset:offset + MAX_AUDIO_PCM]
            self.send_queue.put_nowait(pack_audio(AUDIO_DOWN, pcm))
            self._sent_audio = True
            self._playback_until = max(self._playback_until, time.monotonic()) + len(pcm) / (2 * PLAY_RATE)

    def finish_response(self) -> None:
        self._warned_drop = False
        if self._supports_output_end and self._sent_audio and not self.send_queue.full():
            self.send_queue.put_nowait(_OUTPUT_END)
        self._sent_audio = False

    def clear_output(self) -> None:
        self._playback_until = 0.0
        self._warned_drop = False
        self._sent_audio = False
        # Preserve other controls, but don't grant a start that hasn't reached the speaker yet.
        controls: list[str] = []
        while not self.send_queue.empty():
            message = self.send_queue.get_nowait()
            if isinstance(message, str) and _control_type(message) not in {
                "clear_output", "session_start", "output_end",
            } | _ALERT_CONTROLS:
                controls.append(message)
        for message in controls:
            self.send_queue.put_nowait(message)
        if not self.send_queue.full():
            self.send_queue.put_nowait(_CLEAR_OUTPUT)

    def output_pending(self) -> bool:
        return time.monotonic() < self._playback_until

    def is_playback_echo(self, captured_ts: float, tail_s: float = 0.16) -> bool:
        return self._playback_until > 0.0 and captured_ts < self._playback_until + tail_s

    def last_speech_time(self) -> float:
        return self._last_speech


class _Connection(ServerConnection):
    room: str | None = None
    token_sha256: str | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        # Reserve capacity before reading a WebSocket request, even if no HTTP headers arrive.
        at_capacity = len(self.server.handler_tasks) >= _MAX_CONNECTIONS
        super().connection_made(transport)
        if at_capacity:
            transport.close()


@dataclass(eq=False, slots=True)
class _Satellite:
    room: str
    socket: ServerConnection
    token_sha256: str
    outbound: asyncio.Queue[str | bytes] = field(default_factory=lambda: asyncio.Queue(maxsize=_OUTBOUND_LIMIT))
    overloaded: asyncio.Event = field(default_factory=asyncio.Event)
    revoked: asyncio.Event = field(default_factory=asyncio.Event)
    detached: bool = False
    bridge: RemoteAudioBridge | None = None
    version: str | None = None
    protocol: int = 0
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ota_offer_task: asyncio.Task[None] | None = None
    ota_task: asyncio.Task[None] | None = None
    ota_interrupted: bool = False
    timer_alerts: bool = False
    output_end: bool = False
    announcements: bool = False
    announcement_seconds: float = 0.0
    timer_alert_until: float = 0.0
    playback_epoch: int = 0

    def control(self, msg_type: str, **fields: Any) -> bool:
        try:
            self.outbound.put_nowait(encode_control(msg_type, **fields))
        except asyncio.QueueFull:
            self.overloaded.set()
            return False
        return True


@dataclass(eq=False, slots=True)
class _EsphomeWake:
    room: str
    bridge: EsphomeAudioBridge
    decision: asyncio.Future[bool]


class VoiceHubServer:
    max_connections = _MAX_CONNECTIONS

    def __init__(self, settings: Settings, *, telemetry: TelemetryRecorder | None = None):
        self.settings = settings
        self.telemetry = telemetry
        self._known_rooms = settings.house_config.rooms
        self.registry = SatelliteRegistry(settings.satellites_path, known_rooms=self._known_rooms)
        self.alarm_guard = AlarmGuard(settings, on_alarm_armed=self._on_alarm_armed, telemetry=telemetry)
        self.ha: HomeAssistantClient
        self.google: GoogleWorkspaceClient
        self.mcp_router: McpLookupRouter | None = None
        self.voice_verifier: ParallelVoiceVerifier | None = None
        self.timers = TimerManager(on_expire=self._on_timer_expired, known_rooms=self._known_rooms)
        self.reminders = ReminderManager(
            settings.reminders_path, on_due=self._on_reminder_due, known_rooms=self._known_rooms,
            timezone_name=settings.house_config.timezone,
        )
        self._announcement_epoch = 0
        self._tts_semaphore = asyncio.Semaphore(2)
        self.esphome: EsphomeSatelliteManager | None = None
        self._satellites: dict[str, _Satellite] = {}
        self._candidates: dict[_Satellite | _EsphomeWake, float] = {}
        self._arbitration_task: asyncio.Task[None] | None = None
        self._active: _Satellite | _EsphomeWake | None = None
        self._session_task: asyncio.Task[None] | None = None
        self._last_room: str | None = None

    def _emit(self, event: str, **fields: Any) -> None:
        if self.telemetry is not None:
            self.telemetry.emit(event, **fields)

    def alarm_allows(self) -> bool:
        return self.alarm_guard.is_disarmed()

    async def _on_timer_expired(self, timer: TimerInfo) -> None:
        await self._announce_on_rooms(
            (timer.room,), speech_text=f"Your {timer.label} timer is done." if timer.label else "",
            legacy_timer_label=timer.label,
        )

    async def _on_reminder_due(self, reminder: ReminderInfo) -> None:
        await self._announce_on_rooms(
            (reminder.room,), speech_text=f"Reminder: {reminder.message}",
            notify_fallback_speaker=reminder.speaker, notify_message=reminder.message,
        )

    async def _announce_on_rooms(
        self, rooms: Collection[str], *, speech_text: str, notify_fallback_speaker: str = "",
        notify_title: str = "Reminder", notify_message: str = "", legacy_timer_label: str | None = None,
    ) -> None:
        async def notify() -> None:
            if notify_message:
                await self.ha.notify_reminder(notify_fallback_speaker, title=notify_title, message=notify_message)

        def active_target() -> _Satellite | _EsphomeWake | None:
            active = self._active
            if active is None or active.bridge is None:
                return None
            if "all" not in rooms and active.room not in rooms:
                return None
            if isinstance(active, _Satellite) and not self._verify_link(active):
                return None
            return active

        def targets(*, exclude_active: bool = True) -> tuple[list[_Satellite], set[str]]:
            esp = set(self.esphome.connected_rooms) if self.esphome is not None else set()
            selected = (set(self._satellites) | esp) if "all" in rooms else set(rooms)
            if exclude_active and self._active is not None:
                selected.discard(self._active.room)
            selected.difference_update(candidate.room for candidate in self._candidates)
            ws = [peer for room in selected if (peer := self._satellites.get(room)) is not None
                  and (peer.announcements or (legacy_timer_label is not None and peer.timer_alerts))
                  and (peer.ota_task is None or peer.ota_task.done()) and not peer.announcement_seconds
                  and peer.timer_alert_until <= time.monotonic() and self._verify_link(peer)]
            return ws, selected & esp

        if not self.alarm_allows():
            await notify()
            return
        ws, esp = targets()
        active = active_target()
        if not ws and not esp and active is None:
            await notify()
            return
        epoch = self._announcement_epoch
        if esp or active is not None or any(p.announcements for p in ws):
            async with self._tts_semaphore:
                pcm = await announcement_pcm(speech_text, settings=self.settings)
        else:
            pcm = b""
        if not self.alarm_allows() or epoch != self._announcement_epoch:
            await notify()
            return
        ws, esp = targets()
        delivered = False
        delivered_rooms: set[str] = set()
        for peer in ws:
            if peer.announcements and pcm:
                if self._queue_announcement(peer, pcm):
                    delivered = True
                    delivered_rooms.add(peer.room)
            elif legacy_timer_label is not None and peer.timer_alerts:
                if peer.control("timer_alert", label=legacy_timer_label):
                    peer.timer_alert_until = time.monotonic() + TIMER_CHIME_MAX_SECONDS
                    delivered = True
                    delivered_rooms.add(peer.room)
        if pcm and esp and self.esphome is not None:
            esp_rooms = list(esp)
            results = await asyncio.gather(*(self.esphome.play_announcement(room, pcm) for room in esp_rooms),
                                           return_exceptions=True)
            for room, result in zip(esp_rooms, results, strict=True):
                if result is True:
                    delivered = True
                    delivered_rooms.add(room)
        active = active_target()
        if pcm and len(pcm) <= MAX_ALERT_PCM_BYTES and active is not None and active.room not in delivered_rooms:
            active_room = active.room
            bridge = active.bridge
            if bridge is not None:
                # Wait briefly if Gemini is mid-sentence so timer/reminder audio doesn't talk over it.
                wait_deadline = time.monotonic() + 4.0
                while (
                    self._active is active and active.bridge is bridge
                    and bridge.output_pending() and time.monotonic() < wait_deadline
                    and self.alarm_allows() and epoch == self._announcement_epoch
                ):
                    await asyncio.sleep(0.05)
                if not self.alarm_allows() or epoch != self._announcement_epoch:
                    if not delivered:
                        await notify()
                    return
                if (
                    self._active is active and active.bridge is bridge
                    and (not isinstance(active, _Satellite) or self._verify_link(active))
                    and (not isinstance(bridge, EsphomeAudioBridge) or bridge.is_running)
                ):
                    if isinstance(active, _Satellite):
                        chunks = (len(pcm) + _ALERT_CHUNK - 1) // _ALERT_CHUNK
                        if active.outbound.qsize() + chunks + 1 <= (active.outbound.maxsize or _OUTBOUND_LIMIT) - 2:
                            for offset in range(0, len(pcm), _ALERT_CHUNK):
                                bridge.enqueue_output(pcm[offset:offset + _ALERT_CHUNK])
                            bridge.finish_response()
                            delivered = True
                            delivered_rooms.add(active_room)
                    else:
                        for offset in range(0, len(pcm), _ALERT_CHUNK):
                            bridge.enqueue_output(pcm[offset:offset + _ALERT_CHUNK])
                        bridge.finish_response()
                        delivered = True
                        delivered_rooms.add(active_room)
                elif self._active is None or self._active.room != active_room:
                    # Session ended while waiting; deliver to the now-idle room immediately.
                    idle_ws, idle_esp = targets()
                    for peer in idle_ws:
                        if peer.room == active_room and peer.announcements:
                            delivered = self._queue_announcement(peer, pcm) or delivered
                        elif peer.room == active_room and legacy_timer_label is not None and peer.timer_alerts:
                            if peer.control("timer_alert", label=legacy_timer_label):
                                peer.timer_alert_until = time.monotonic() + TIMER_CHIME_MAX_SECONDS
                                delivered = True
                    if active_room in idle_esp and self.esphome is not None:
                        delivered = (await self.esphome.play_announcement(active_room, pcm)) or delivered
        if not delivered:
            await notify()

    @staticmethod
    def _queue_announcement(peer: _Satellite, pcm: bytes) -> bool:
        if not pcm or len(pcm) % 2 or len(pcm) > MAX_ALERT_PCM_BYTES:
            return False
        chunks = (len(pcm) + _ALERT_CHUNK - 1) // _ALERT_CHUNK
        if peer.outbound.qsize() + chunks + 2 > (peer.outbound.maxsize or _OUTBOUND_LIMIT) - 2:
            return False
        peer.outbound.put_nowait(encode_control("announcement_start", size=len(pcm)))
        for offset in range(0, len(pcm), _ALERT_CHUNK):
            peer.outbound.put_nowait(pack_audio(AUDIO_ANNOUNCEMENT, pcm[offset:offset + _ALERT_CHUNK]))
        peer.outbound.put_nowait(encode_control("announcement_end"))
        peer.announcement_seconds = len(pcm) / (PLAY_RATE * 2)
        return True

    async def run(self) -> None:
        signing_key = self.settings.ota_dir / "ota_signing.key"
        if signing_key.exists() or signing_key.is_symlink():
            log.error("Remove the private signing key from the hub OTA directory before starting the hub.")
            raise OtaError("A private signing key must not be present in the hub OTA directory.")
        legacy_ca_key = self.settings.hub_tls_cert_path.parent / "hub_ca.key"
        if legacy_ca_key.exists() or legacy_ca_key.is_symlink():
            log.error("Move the legacy CA private key out of the server TLS directory before starting the hub.")
            raise FileExistsError("Legacy CA private key in server TLS directory.")
        tls = make_server_ssl_context(self.settings.hub_tls_cert_path, self.settings.hub_tls_key_path)
        esphome_configs = load_esphome_satellites(self.settings.esphome_satellites_path, known_rooms=self._known_rooms)
        async with AsyncExitStack() as stack:
            try:
                await self._refresh_registry_once()
            except FileNotFoundError:
                pass  # Fresh installs may provision the first room after startup.
            refresh = asyncio.create_task(self._refresh_registry())
            stack.push_async_callback(self._stop_registry_refresh, refresh)
            self.ha = await stack.enter_async_context(HomeAssistantClient(self.settings))
            self.google = await stack.enter_async_context(GoogleWorkspaceClient(self.settings))
            mcp_servers = load_mcp_servers(self.settings.mcp_servers_path)
            if mcp_servers or self.settings.web_search_enabled or self.settings.news_feeds_enabled:
                mcp_client = await stack.enter_async_context(McpHttpClient(mcp_servers))
                self.mcp_router = McpLookupRouter(self.settings, mcp_client)
                stack.push_async_callback(self.mcp_router.aclose)
                if mcp_servers:
                    log.info("Configured %d local MCP server(s).", len(mcp_servers))
            if self.settings.voice_id_required:
                try:
                    self.voice_verifier = await create_verifier(self.settings)
                except Exception:
                    log.warning("Voice ID setup failed; verified actions are locked.")
                if self.voice_verifier is not None:
                    stack.callback(self.voice_verifier.close)
            await stack.enter_async_context(self.alarm_guard)
            if esphome_configs:
                self.esphome = EsphomeSatelliteManager(esphome_configs, self)
                stack.push_async_callback(self.esphome.aclose)
                await self.esphome.start()
            stack.push_async_callback(self.timers.aclose)
            server = await stack.enter_async_context(serve(
                self._handle, self.settings.hub_bind_host, self.settings.hub_port,
                ssl=tls, process_request=self._authenticate, create_connection=_Connection,
                compression=None, max_size=MAX_AUDIO_FRAME, max_queue=8, close_timeout=2, logger=WIRE_LOGGER,
                open_timeout=5, ssl_handshake_timeout=5, backlog=self.max_connections,
            ))
            log.info("TLS voice hub listening on port %d.", self.settings.hub_port)
            stack.push_async_callback(self.reminders.aclose)
            await self.reminders.start()
            try:
                await server.serve_forever()
            finally:
                # Close clients before releasing the shared verifier and service clients.
                server.close()
                await server.wait_closed()
                self._cancel_arbitration()
                if self._session_task is not None:
                    self._cancel_session()
                    await asyncio.gather(self._session_task, return_exceptions=True)

    async def _refresh_registry_once(self) -> None:
        try:
            await asyncio.wait_for(self.registry.refresh_async(), timeout=_REGISTRY_REFRESH_TIMEOUT_S)
        except TimeoutError:
            self.registry.invalidate_snapshot()
            raise

    async def _refresh_registry(self) -> None:
        failed = False
        loop = asyncio.get_running_loop()
        next_refresh = loop.time() + _AUTH_RECHECK_S
        while True:
            await asyncio.sleep(max(0.0, next_refresh - loop.time()))
            try:
                await self._refresh_registry_once()
            except (OSError, ValueError):
                if not failed:
                    log.warning("Satellite registry refresh failed; authentication is locked.")
                failed = True
            else:
                failed = False
            for satellite in tuple(self._satellites.values()):
                self._verify_link(satellite)
            next_refresh += _AUTH_RECHECK_S
            now = loop.time()
            if next_refresh < now:
                next_refresh += math.ceil((now - next_refresh) / _AUTH_RECHECK_S) * _AUTH_RECHECK_S

    @staticmethod
    async def _stop_registry_refresh(task: asyncio.Task[None]) -> None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    def _authenticate(self, socket: ServerConnection, request: Request) -> Response | None:
        if len(self._satellites) >= self.max_connections:
            return socket.respond(HTTPStatus.SERVICE_UNAVAILABLE, "Satellite connection limit reached.\n")
        try:
            header = request.headers.get("Authorization", "")
        except MultipleValuesError:
            header = ""
        scheme, _, token = header.partition(" ")
        room = self.registry.authenticate_cached(token) if scheme.lower() == "bearer" else None
        if room is None or not isinstance(socket, _Connection):
            return socket.respond(HTTPStatus.UNAUTHORIZED, "Satellite authentication required.\n")
        socket.room = room
        socket.token_sha256 = hashlib.sha256(token.encode("utf-8")).hexdigest()
        return None

    async def _handle(self, socket: ServerConnection) -> None:
        if not isinstance(socket, _Connection) or socket.room is None or socket.token_sha256 is None:
            await socket.close(code=1008)
            return
        satellite = _Satellite(socket.room, socket, socket.token_sha256)
        if not self.registry.is_digest_valid_cached(satellite.room, satellite.token_sha256):
            await socket.close(code=4401, reason="Satellite token revoked.")
            return
        previous = self._satellites.get(satellite.room)
        self._satellites[satellite.room] = satellite
        self._emit("hub_satellite_connected", room=satellite.room)
        tasks: list[asyncio.Task[Any]] = []
        try:
            if previous is not None:
                self._detach(previous)
                await previous.socket.close(code=1008, reason="Satellite replaced.")
            # New PCM and controls use one writer; receive and send never block each other.
            tasks = [
                asyncio.create_task(self._read(satellite)), asyncio.create_task(self._write(satellite)),
                asyncio.create_task(satellite.overloaded.wait()), asyncio.create_task(satellite.revoked.wait()),
            ]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if satellite.revoked.is_set():
                await socket.close(code=4401, reason="Satellite token revoked.")
            for task in done:
                task.result()
        except ConnectionClosed:
            pass
        except ValueError:
            await socket.close(code=1002, reason="Invalid satellite frame.")
        except TimeoutError:
            await socket.close(code=1011, reason="Satellite connection stalled.")
        finally:
            self._detach(satellite)
            tasks.extend(task for task in (satellite.ota_offer_task, satellite.ota_task) if task is not None)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._emit("hub_satellite_disconnected", room=satellite.room)

    def _detach(self, satellite: _Satellite) -> None:
        if satellite.detached:
            return
        satellite.detached = True
        if self._satellites.get(satellite.room) is satellite:
            del self._satellites[satellite.room]
        self._candidates.pop(satellite, None)
        if self.voice_verifier is not None:
            self.voice_verifier.clear_grace()
        if self._active is satellite and self._session_task is not None:
            satellite.bridge = None
            # A replaced link is no longer an authorisation to keep the session alive.
            self._cancel_session()

    def _verify_link(self, satellite: _Satellite) -> bool:
        if satellite.detached:
            return False
        if self.registry.is_digest_valid_cached(satellite.room, satellite.token_sha256):
            return True
        self._detach(satellite)
        satellite.revoked.set()
        return False

    async def _write(self, satellite: _Satellite) -> None:
        while True:
            frame = await satellite.outbound.get()
            epoch = satellite.playback_epoch
            async with satellite.send_lock:
                kind = _control_type(frame) if isinstance(frame, str) else None
                plays = kind in {"session_start", "output_end"} | _ALERT_CONTROLS or isinstance(frame, bytes)
                if (plays or frame == _SLEEP_END) and not self._verify_link(satellite):
                    return
                if epoch != satellite.playback_epoch or not self.alarm_allows():
                    if kind == "announcement_end":
                        satellite.announcement_seconds = 0.0
                    if plays:
                        continue
                    if frame == _SLEEP_END:
                        frame = _SILENT_END
                if kind == "timer_alert":
                    satellite.timer_alert_until = time.monotonic() + TIMER_CHIME_MAX_SECONDS
                elif kind == "announcement_end":
                    satellite.timer_alert_until = time.monotonic() + satellite.announcement_seconds
                    satellite.announcement_seconds = 0.0
                await self._send_frame(satellite, frame)

    @staticmethod
    async def _send_frame(satellite: _Satellite, frame: str | bytes) -> None:
        async with asyncio.timeout(2):
            await satellite.socket.send(frame)

    async def _read(self, satellite: _Satellite) -> None:
        while True:
            try:
                async with asyncio.timeout(_AUTH_RECHECK_S):
                    frame = await satellite.socket.recv()
            except TimeoutError:
                # Protocol-level WebSocket pings aren't application messages.
                if not self._verify_link(satellite):
                    return
                continue
            if self._satellites.get(satellite.room) is not satellite:
                return
            if not self._verify_link(satellite):
                return
            if isinstance(frame, bytes):
                direction, pcm = unpack_audio(frame)
                if direction != AUDIO_UP:
                    raise ValueError("Expected microphone PCM.")
                if self._active is satellite and satellite.bridge is not None and self.alarm_allows():
                    satellite.bridge.feed_mic(pcm, time.monotonic())
                continue
            message = decode_control(frame)
            if message.get("type") == "ping":
                satellite.control("pong")
                continue
            if message.get("type") == "hello":
                self._hello(satellite, message)
                continue
            if message.get("type") == "ota_request":
                self._request_ota(satellite, message.get("version"))
                continue
            if message.get("type") != "wake":
                raise ValueError("Expected a wake message.")
            rms, prob = message.get("rms"), message.get("prob")
            if (not isinstance(rms, (int, float)) or isinstance(rms, bool) or not 0 <= rms <= 32768
                    or not isinstance(prob, (int, float)) or isinstance(prob, bool) or not 0 <= prob <= 1):
                raise ValueError("Invalid wake metrics.")
            self._wake(satellite, float(rms))

    def _wake(self, satellite: _Satellite, rms: float) -> None:
        if not self.alarm_allows():
            satellite.control("session_denied", reason="alarm_locked")
        elif self._session_task is not None:
            satellite.control("session_denied", reason="busy")
        elif satellite not in self._candidates:
            self._queue_wake(satellite, rms)

    def _queue_wake(self, candidate: _Satellite | _EsphomeWake, rms: float) -> None:
        for peer in self._satellites.values():
            if peer.ota_task is not None:
                peer.ota_interrupted = True
        self._candidates[candidate] = rms
        if self._arbitration_task is None:
            esphome_count = self.esphome.connected_count if self.esphome is not None else 0
            connected = len(self._satellites) + max(esphome_count, int(isinstance(candidate, _EsphomeWake)))
            if connected <= 1 or self.settings.hub_arbitration_ms == 0:
                self._choose_winner()
            else:
                self._arbitration_task = asyncio.create_task(self._arbitrate())

    async def request_esphome_wake(self, room: str, bridge: EsphomeAudioBridge, rms: float = 0.0) -> bool:
        room = normalize_room(room, known_rooms=self._known_rooms)
        if not self.alarm_allows() or self._session_task is not None:
            return False
        if not math.isfinite(rms) or not 0.0 <= rms <= 32768.0:
            return False
        if any(isinstance(peer, _EsphomeWake) and peer.bridge is bridge for peer in self._candidates):
            return False
        decision: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        candidate = _EsphomeWake(room, bridge, decision)
        try:
            self._queue_wake(candidate, rms)
            return await decision
        except asyncio.CancelledError:
            self.stop_esphome_wake(bridge)
            raise

    def stop_esphome_wake(self, bridge: EsphomeAudioBridge) -> None:
        for pending in tuple(self._candidates):
            if isinstance(pending, _EsphomeWake) and pending.bridge is bridge:
                self._candidates.pop(pending)
                if not pending.decision.done():
                    pending.decision.set_result(False)
        if isinstance(self._active, _EsphomeWake) and self._active.bridge is bridge:
            bridge.end_run()
            self._cancel_session()

    def _hello(self, satellite: _Satellite, message: dict[str, Any]) -> None:
        version, protocol = message.get("version"), message.get("protocol")
        if (satellite.version is not None or not isinstance(version, str)
                or type(protocol) is not int or not 1 <= protocol <= 2**31 - 1):
            raise ValueError("Invalid satellite hello.")
        try:
            parse_version(version)
        except OtaError:
            raise ValueError("Invalid satellite hello version.") from None
        satellite.version, satellite.protocol = version, protocol
        satellite.timer_alerts = message.get("timer_alerts") is True
        satellite.output_end = message.get("output_end") is True
        satellite.announcements = message.get("announcements") is True
        satellite.control("config", wake_threshold=self.settings.wake_word_threshold,
                          wake_chime_enabled=self.settings.wake_chime_enabled)
        satellite.ota_offer_task = asyncio.create_task(self._offer_ota(satellite))

    async def _offer_ota(self, satellite: _Satellite) -> None:
        try:
            if not self.alarm_allows():
                return
            release = await asyncio.to_thread(
                load_hub_ota_release, self.settings.ota_dir, public_key_path=self.settings.ota_public_key_path,
            )
            if release is None or satellite.version is None or not self._verify_link(satellite) or not self.alarm_allows():
                return
            manifest = release[0]
            if parse_version(manifest.version) > parse_version(satellite.version) and manifest.min_protocol <= satellite.protocol:
                satellite.control("ota_available", version=manifest.version, sha256=manifest.sha256,
                                  size=manifest.size, filename=manifest.filename)
        except (OtaError, OSError):
            log.warning("Hub OTA release could not be loaded.")

    def _ota_idle(self) -> bool:
        return self.alarm_allows() and self._session_task is None and not self._candidates

    def _request_ota(self, satellite: _Satellite, version: object) -> None:
        if satellite.ota_task is not None and not satellite.ota_task.done():
            return
        if not self._ota_idle() or satellite.announcement_seconds or satellite.timer_alert_until > time.monotonic():
            satellite.control("ota_denied", reason="alarm_locked" if not self.alarm_allows() else "busy")
            return
        if not isinstance(version, str) or satellite.version is None:
            satellite.control("ota_denied", reason="invalid_request")
            return
        try:
            if parse_version(version) <= parse_version(satellite.version):
                raise OtaError("Version is not newer.")
        except OtaError:
            satellite.control("ota_denied", reason="invalid_version")
            return
        satellite.ota_interrupted = False
        satellite.ota_task = asyncio.create_task(self._serve_ota(satellite, version))

    async def _serve_ota(self, satellite: _Satellite, version: str) -> None:
        started = completed = False

        def allowed() -> bool:
            return not satellite.ota_interrupted and self._ota_idle() and self._verify_link(satellite)

        try:
            release = await asyncio.to_thread(
                load_hub_ota_release, self.settings.ota_dir, public_key_path=self.settings.ota_public_key_path,
            )
            if release is None or release[0].version != version or release[0].min_protocol > satellite.protocol:
                satellite.control("ota_denied", reason="release_unavailable")
                return
            manifest, raw, sig, wheel = release
            async with satellite.send_lock:
                if not allowed():
                    if not satellite.detached:
                        await self._send_frame(satellite, encode_control("ota_abort", reason="interrupted"))
                    return
                with open_ota_file(wheel) as file:
                    started = True
                    self._emit("hub_ota_started", room=satellite.room)
                    await self._send_frame(satellite, encode_control(
                        "ota_begin", manifest_b64=base64.b64encode(raw).decode("ascii"),
                        sig_b64=sig.decode("ascii"), size=manifest.size,
                    ))
                    remaining = manifest.size
                    while remaining and allowed():
                        chunk = await asyncio.to_thread(file.read, min(remaining, MAX_OTA_CHUNK))
                        if not chunk or not allowed():
                            break
                        await self._send_frame(satellite, pack_ota_chunk(chunk))
                        remaining -= len(chunk)
                        await asyncio.sleep(0)  # Let wake and alarm handlers run between writes.
                    if not remaining and allowed():
                        await self._send_frame(satellite, encode_control("ota_end", sha256=manifest.sha256))
                        completed = True
                    elif not satellite.detached:
                        await self._send_frame(satellite, encode_control("ota_abort", reason="interrupted"))
        except (ConnectionClosed, TimeoutError):
            satellite.overloaded.set()
        except (OtaError, OSError):
            satellite.control("ota_abort" if started else "ota_denied", reason="release_unavailable")
        finally:
            if satellite.ota_task is asyncio.current_task():
                satellite.ota_task = None
            if started:
                self._emit("hub_ota_completed" if completed else "hub_ota_aborted", room=satellite.room)

    async def _arbitrate(self) -> None:
        await asyncio.sleep(self.settings.hub_arbitration_ms / 1000)
        self._arbitration_task = None
        self._choose_winner()

    def _cancel_arbitration(self) -> None:
        if self._arbitration_task is not None:
            self._arbitration_task.cancel()
            self._arbitration_task = None
        for candidate in self._candidates:
            if isinstance(candidate, _EsphomeWake) and not candidate.decision.done():
                candidate.decision.set_result(False)
        self._candidates.clear()

    @staticmethod
    def _deny_wake(candidate: _Satellite | _EsphomeWake, reason: str) -> None:
        if isinstance(candidate, _Satellite):
            candidate.control("session_denied", reason=reason)
        elif not candidate.decision.done():
            candidate.decision.set_result(False)

    def _choose_winner(self) -> None:
        candidates, self._candidates = self._candidates, {}
        candidates = {
            candidate: rms for candidate, rms in candidates.items()
            if (self._verify_link(candidate) if isinstance(candidate, _Satellite) else not candidate.decision.done())
        }
        if not candidates:
            return
        if not self.alarm_allows():
            for candidate in candidates:
                self._deny_wake(candidate, "alarm_locked")
            return
        winner = max(candidates, key=candidates.__getitem__)
        self._emit("hub_wake_arbitration", winner_room=winner.room, candidates=len(candidates))
        for candidate in candidates:
            if candidate is not winner:
                self._deny_wake(candidate, "lost_arbitration")
        bridge: RemoteAudioBridge | EsphomeAudioBridge
        if isinstance(winner, _Satellite):
            winner.announcement_seconds = 0.0
            bridge = RemoteAudioBridge(
                winner.outbound, vad_rms=self.settings.voice_id_vad_rms, output_end=winner.output_end,
            )
            if not winner.control("session_start", play_chime=self.settings.wake_chime_enabled):
                return
            winner.bridge = bridge
        else:
            bridge = winner.bridge
            if not bridge.start_session():
                self._deny_wake(winner, "unavailable")
                return
            winner.decision.set_result(True)
        self._active = winner
        task = self._session_task = asyncio.create_task(self._run_session(winner, bridge))
        task.add_done_callback(self._release_session)

    def _release_session(self, task: asyncio.Task[None]) -> None:
        if self._session_task is task:
            self._session_task = None
            self._active = None

    def _cancel_session(self) -> None:
        task = self._session_task
        if task is not None and not task.done() and not task.cancelling():
            task.cancel()

    async def _run_session(
        self, satellite: _Satellite | _EsphomeWake, bridge: RemoteAudioBridge | EsphomeAudioBridge,
    ) -> None:
        completed = False
        self._emit("hub_session_started", room=satellite.room)
        try:
            if not self.alarm_allows() or (isinstance(satellite, _Satellite) and not self._verify_link(satellite)):
                return
            if self._last_room != satellite.room and self.voice_verifier is not None:
                self.voice_verifier.clear_grace()
            self._last_room = satellite.room
            live = LiveClient(
                self.settings.model_copy(update={"default_room": satellite.room}), self.ha, google=self.google,
                alarm_guard=self.alarm_guard, voice_verifier=self.voice_verifier, telemetry=self.telemetry,
                manage_alarm_callback=False, timers=self.timers, reminders=self.reminders,
                mcp_router=self.mcp_router,
            )
            ignore_before = time.monotonic() + (
                0.15 if isinstance(satellite, _Satellite) and self.settings.wake_chime_enabled else 0.0
            )
            completed = await live.run_session(audio=bridge, ignore_voice_before_ts=ignore_before)
        except Exception as exc:
            log.warning("Hub Live session failed (%s).", type(exc).__name__)
        finally:
            if satellite.bridge is bridge:
                self._end_session(satellite, completed=completed)
            if isinstance(bridge, RemoteAudioBridge) and bridge.dropped_output_chunks:
                self._emit("hub_output_dropped", room=satellite.room, dropped_chunks=bridge.dropped_output_chunks,
                           dropped_bytes=bridge.dropped_output_bytes)
            self._emit("hub_session_ended", room=satellite.room)

    def _end_session(
        self, satellite: _Satellite | _EsphomeWake, *, completed: bool, output_cleared: bool = False,
    ) -> None:
        if isinstance(satellite, _EsphomeWake):
            satellite.bridge.end_run()
            return
        bridge = satellite.bridge
        if bridge is None:
            return
        satellite.bridge = None
        normal_end = completed and self.alarm_allows()
        if not normal_end and not output_cleared:
            bridge.clear_output()
        satellite.control("session_end", play_sleep_chime=normal_end and self.settings.wake_chime_enabled)

    async def _on_alarm_armed(self, _state: str) -> None:
        self._announcement_epoch += 1
        for satellite in self._satellites.values():
            if satellite.ota_task is not None:
                satellite.ota_interrupted = True
            satellite.playback_epoch += 1
            satellite.timer_alert_until = 0.0
            satellite.announcement_seconds = 0.0
            queued: list[str] = []
            while not satellite.outbound.empty():
                frame = satellite.outbound.get_nowait()
                if isinstance(frame, str) and _control_type(frame) not in {
                    "clear_output", "session_start", "output_end",
                } | _ALERT_CONTROLS:
                    queued.append(_SILENT_END if frame == _SLEEP_END else frame)
            # Prioritise the kill switch over queued control messages. If
            # controls alone saturate the link, close it rather than lose one.
            satellite.outbound.put_nowait(_CLEAR_OUTPUT)
            for frame in queued:
                if satellite.outbound.full():
                    satellite.overloaded.set()
                    break
                satellite.outbound.put_nowait(frame)
        for candidate in self._candidates:
            self._deny_wake(candidate, "alarm_locked")
        self._cancel_arbitration()
        if self.esphome is not None:
            self.esphome.clear_timer_chimes()
        if self.voice_verifier is not None:
            self.voice_verifier.clear_grace()
        if self._active is not None:
            self._end_session(self._active, completed=False, output_cleared=True)
        self._cancel_session()
