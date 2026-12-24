"""Thin satellite: local wake detection and PCM over a pinned-CA TLS link."""

import asyncio
import base64
import hashlib
import hmac
import logging
import re
import time
from collections import deque
from collections.abc import Callable
from contextlib import AsyncExitStack
from typing import Any
from urllib.parse import urlsplit

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.protocol import State

from . import PROTOCOL_VERSION, __version__
from .audio import MIC_RATE, AudioEngine
from .config import Settings
from .ota import MAX_OTA_WHEEL_BYTES, OTA_RESTART_EXIT_CODE, OtaError, OtaSlotManager, parse_version, verify_ota_manifest
from .satellite_protocol import (
    AUDIO_ANNOUNCEMENT, AUDIO_DOWN, AUDIO_UP, MAX_AUDIO_FRAME, OTA_CHUNK, WIRE_LOGGER, decode_control, encode_control,
    make_client_ssl_context, pack_audio, unpack_audio, unpack_ota_chunk,
)
from .telemetry import TelemetryRecorder, pcm_stats
from .tts import MAX_ALERT_PCM_BYTES
from .wake_word import (
    WakeWordDetector, drain_cooldown, make_sleep_chime, make_timer_chime, make_wake_chime, wait_for_wake_word,
)

log = logging.getLogger(__name__)
_OTA_FAILURE_BACKOFF_S = 300.0
_ANNOUNCEMENT_CONTROLS = ("announcement_start", "announcement_end")


class _NoRedirect(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        # A redirect must not move the bearer token to another endpoint.
        return exc


async def _send(socket: ClientConnection, frame: str | bytes) -> None:
    async with asyncio.timeout(5.0):
        await socket.send(frame)


def _discard_mic(audio: AudioEngine) -> None:
    while not audio.mic_queue.empty():
        audio.mic_queue.get_nowait()


class SatelliteClient:
    def __init__(
        self, settings: Settings, *, telemetry: TelemetryRecorder | None = None,
        ota_slot_manager: OtaSlotManager | None = None, on_ota_restart: Callable[[], None] | None = None,
    ):
        self.settings = settings
        self.telemetry = telemetry
        self.ota_slot_manager = ota_slot_manager
        if self.ota_slot_manager is None and settings.ota_enabled:
            self.ota_slot_manager = OtaSlotManager(settings.ota_root)
        self.on_ota_restart = on_ota_restart
        self.ota_busy = False
        self._ota_retry_after: dict[tuple[int, int, int], float] = {}
        self._wake_chime_enabled = settings.wake_chime_enabled
        self._timer_playing = False
        self._announcement: bytearray | None = None
        self._announcement_size = 0

    async def run(self) -> int:
        settings = self.settings
        token = settings.resolve_satellite_token()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", token):
            raise ValueError("Set SATELLITE_TOKEN or install the systemd satellite_token credential.")
        url = urlsplit(settings.satellite_hub_url)
        if (url.scheme != "wss" or not url.hostname or url.username is not None or url.password is not None
                or url.query or url.fragment or url.port == 0):
            raise ValueError("Use a wss:// hub URL without credentials, query or fragment.")
        tls = make_client_ssl_context(settings.satellite_ca_cert_path)
        delay = 1.0
        slots = self.ota_slot_manager
        health_deadline = (
            time.monotonic() + 60 if slots is not None and slots.state["pending_slot"] is not None else None
        )
        confirmed = False
        async with AsyncExitStack() as stack:
            detector = stack.enter_context(
                WakeWordDetector(settings.wake_word, probability_cutoff=settings.wake_word_threshold),
            )
            audio = await stack.enter_async_context(AudioEngine(
                settings.audio_device_match, settings.input_device_index, settings.output_device_index,
                vad_rms=settings.voice_id_vad_rms,
            ))
            while True:
                if health_deadline is not None and time.monotonic() >= health_deadline:
                    raise OtaError("The pending OTA slot could not connect to the hub.")
                connected_at = None
                try:
                    async with _NoRedirect(
                        settings.satellite_hub_url, ssl=tls, proxy=None,
                        additional_headers={"Authorization": f"Bearer {token}"},
                        max_size=MAX_AUDIO_FRAME, max_queue=8, compression=None, close_timeout=2, logger=WIRE_LOGGER,
                    ) as socket:
                        await _send(socket, encode_control(
                            "hello", version=__version__, protocol=PROTOCOL_VERSION, timer_alerts=True, output_end=True,
                            announcements=True,
                        ))
                        offer = None
                        if slots is not None and not confirmed:
                            offer = await self._confirm_link(socket, detector, slots)
                            confirmed = True
                            health_deadline = None
                        connected_at = time.monotonic()
                        _discard_mic(audio)
                        detector.reset()
                        log.info("Satellite connected. Listening for '%s'.", detector.phrase)
                        if await self._run_link(socket, audio, detector, initial_offer=offer):
                            return OTA_RESTART_EXIT_CODE
                except (ConnectionClosed, InvalidHandshake, OSError, TimeoutError, ValueError) as exc:
                    # Do not log socket errors, URLs, headers, or server payloads.
                    log.warning("Satellite link unavailable (%s); reconnecting.", type(exc).__name__)
                finally:
                    audio.clear_output()
                    self._timer_playing = False
                    self._announcement = None
                    detector.reset()
                if connected_at is not None and time.monotonic() - connected_at >= 15:
                    delay = 1.0
                await asyncio.sleep(delay)
                delay = min(15.0, delay * 2)

    async def _confirm_link(
        self, socket: ClientConnection, detector: WakeWordDetector, slots: OtaSlotManager,
    ) -> dict[str, Any] | None:
        async with asyncio.timeout(10):
            raw = await socket.recv()
        message = decode_control(raw) if isinstance(raw, str) else {}
        kind = message.get("type")
        if kind not in ("config", "pong", "ota_available"):
            raise ValueError("Hub did not acknowledge the satellite's hello.")
        if kind == "config":
            self._apply_config(detector, message)
        try:
            async with asyncio.timeout(self.settings.ota_health_confirm_s):
                await socket.wait_closed()
        except TimeoutError:
            if socket.state is State.OPEN:
                slots.confirm_healthy(__version__)
                return message if kind == "ota_available" else None
        raise OSError("Hub disconnected before OTA health was confirmed.")

    async def _wait_for_wake(
        self, socket: ClientConnection, audio: AudioEngine, detector: WakeWordDetector,
    ) -> tuple[float, float] | dict[str, Any]:
        rms = 0.0

        def measure(pcm: bytes) -> None:
            nonlocal rms
            rms, _ = pcm_stats(pcm)

        wake = asyncio.create_task(wait_for_wake_word(
            audio, detector, telemetry=self.telemetry, on_detected=measure,
        ))
        incoming = asyncio.create_task(socket.recv())
        try:
            while True:
                done, _ = await asyncio.wait((wake, incoming), return_when=asyncio.FIRST_COMPLETED)
                if incoming in done:
                    offer = self._idle_frame(incoming.result(), audio, detector, allow_timer=wake not in done)
                    if wake not in done and offer is not None:
                        return offer
                    if wake not in done:
                        incoming = asyncio.create_task(socket.recv())
                        continue
                return wake.result(), rms
        finally:
            wake.cancel()
            incoming.cancel()
            await asyncio.gather(wake, incoming, return_exceptions=True)

    def _idle_frame(
        self, frame: str | bytes, audio: AudioEngine, detector: WakeWordDetector, *, allow_timer: bool = True,
    ) -> dict[str, Any] | None:
        if isinstance(frame, bytes):
            if frame and frame[0] == AUDIO_ANNOUNCEMENT:
                _, pcm = unpack_audio(frame)
                if allow_timer and self._announcement is not None:
                    if len(self._announcement) + len(pcm) > self._announcement_size:
                        raise ValueError("Announcement exceeded its declared size.")
                    self._announcement.extend(pcm)
            elif frame and frame[0] == AUDIO_DOWN:
                unpack_audio(frame)
            elif frame and frame[0] == OTA_CHUNK:
                unpack_ota_chunk(frame)
            else:
                raise ValueError("Unexpected idle satellite binary frame.")
            return None
        message = decode_control(frame)
        kind = message.get("type")
        if kind == "clear_output":
            self._clear_output(audio)
        elif kind == "announcement_start":
            size = message.get("size")
            if type(size) is not int or not 0 < size <= MAX_ALERT_PCM_BYTES or size % 2:
                raise ValueError("Invalid announcement size.")
            self._announcement = bytearray() if allow_timer else None
            self._announcement_size = size
        elif kind == "announcement_end":
            pcm_buffer, self._announcement = self._announcement, None
            if allow_timer and pcm_buffer is not None and len(pcm_buffer) == self._announcement_size:
                self._clear_output(audio)
                audio.enqueue_announcement(bytes(pcm_buffer))
                self._timer_playing = True
        elif kind == "config":
            self._apply_config(detector, message)
        elif kind == "ota_available":
            if self._can_update(message):
                return message
        elif kind == "timer_alert":
            if allow_timer and (pcm := make_timer_chime(self.settings.timer_chime_path)):
                self._play_clip(audio, pcm)
                self._timer_playing = True
        elif kind not in ("pong", "session_end", "output_end", "ota_begin", "ota_end", "ota_abort", "ota_denied"):
            raise ValueError("Unexpected idle satellite response.")
        return None

    async def _cooldown(
        self, socket: ClientConnection, audio: AudioEngine, detector: WakeWordDetector,
    ) -> dict[str, Any] | None:
        drain = asyncio.create_task(drain_cooldown(audio, detector, self.settings.wake_word_cooldown_s))
        incoming = asyncio.create_task(socket.recv())
        offer = None
        try:
            while True:
                done, _ = await asyncio.wait((drain, incoming), return_when=asyncio.FIRST_COMPLETED)
                if incoming in done:
                    offer = self._idle_frame(incoming.result(), audio, detector) or offer
                if drain in done:
                    drain.result()
                    return offer
                incoming = asyncio.create_task(socket.recv())
        finally:
            drain.cancel()
            incoming.cancel()
            await asyncio.gather(drain, incoming, return_exceptions=True)

    def _clear_output(self, audio: AudioEngine) -> None:
        self._announcement = None
        if self._timer_playing:
            self._stop_timer_audio(audio)
        else:
            audio.clear_output()

    @staticmethod
    def _finish_playback(audio: AudioEngine) -> None:
        if (finish := getattr(audio, "finish_response", None)) is not None:
            finish()

    @classmethod
    def _play_clip(cls, audio: AudioEngine, pcm: bytes) -> None:
        audio.enqueue_output(pcm)
        cls._finish_playback(audio)

    async def _request_session(
        self, socket: ClientConnection, audio: AudioEngine, prob: float, rms: float,
        *, detector: WakeWordDetector,
    ) -> tuple[dict[str, object], deque[bytes]]:
        buffered: deque[bytes] = deque()

        async def collect() -> None:
            size = 0
            while True:
                pcm, _ = await audio.mic_queue.get()
                if not pcm:
                    continue
                buffered.append(pcm)
                size += len(pcm)
                while size > 2 * MIC_RATE * 2:
                    size -= len(buffered.popleft())

        collector = asyncio.create_task(collect())
        try:
            async with asyncio.timeout(2):
                await _send(socket, encode_control("wake", rms=rms, prob=prob))
                while True:
                    raw = await socket.recv()
                    if isinstance(raw, bytes) and raw and raw[0] == AUDIO_ANNOUNCEMENT:
                        unpack_audio(raw)
                        continue
                    if not isinstance(raw, str):
                        raise ValueError("Expected a satellite session decision.")
                    decision = decode_control(raw)
                    if decision.get("type") == "clear_output":
                        self._clear_output(audio)
                    elif decision.get("type") == "config":
                        self._apply_config(detector, decision)
                    elif decision.get("type") in (
                        "ota_available", "ota_begin", "ota_end", "ota_abort", "ota_denied", "timer_alert", "output_end",
                        *_ANNOUNCEMENT_CONTROLS,
                    ):
                        continue
                    elif decision.get("type") == "session_end":
                        # The alarm can cancel an accepted wake before session_start is sent.
                        return {"type": "session_denied"}, buffered
                    elif decision.get("type") in ("session_start", "session_denied"):
                        return decision, buffered
                    else:
                        raise ValueError("Unexpected satellite session decision.")
        finally:
            collector.cancel()
            await asyncio.gather(collector, return_exceptions=True)

    async def _stream(
        self, socket: ClientConnection, audio: AudioEngine, buffered: deque[bytes], *, detector: WakeWordDetector,
    ) -> bool:
        async def upload() -> None:
            while buffered:
                await _send(socket, pack_audio(AUDIO_UP, buffered.popleft()))
            while True:
                pcm, _ = await audio.mic_queue.get()
                if pcm:
                    await _send(socket, pack_audio(AUDIO_UP, pcm))

        async def download() -> bool:
            while True:
                frame = await socket.recv()
                if isinstance(frame, bytes):
                    direction, pcm = unpack_audio(frame)
                    if direction == AUDIO_ANNOUNCEMENT:
                        continue
                    if direction != AUDIO_DOWN:
                        raise ValueError("Expected playback PCM.")
                    audio.enqueue_output(pcm)
                    continue
                message = decode_control(frame)
                if message.get("type") == "clear_output":
                    self._clear_output(audio)
                elif message.get("type") == "output_end":
                    self._finish_playback(audio)
                elif message.get("type") == "config":
                    self._apply_config(detector, message)
                elif message.get("type") in (
                    "ota_available", "ota_begin", "ota_end", "ota_abort", "ota_denied", "timer_alert",
                    *_ANNOUNCEMENT_CONTROLS,
                ):
                    continue
                elif message.get("type") == "session_end":
                    return message.get("play_sleep_chime") is True
                else:
                    raise ValueError("Unexpected active satellite control message.")

        sender, receiver = asyncio.create_task(upload()), asyncio.create_task(download())
        try:
            done, _ = await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
            if sender in done:
                sender.result()
            return receiver.result()
        finally:
            sender.cancel()
            receiver.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)

    def _apply_config(self, detector: WakeWordDetector, message: dict[str, Any]) -> None:
        threshold = message.get("wake_threshold")
        if isinstance(threshold, (int, float)) and not isinstance(threshold, bool) and 0.0 <= threshold <= 1.0:
            detector.probability_cutoff = float(threshold)
        chime = message.get("wake_chime_enabled")
        if isinstance(chime, bool):
            self._wake_chime_enabled = chime

    def _can_update(self, offer: dict[str, Any]) -> bool:
        if not self.settings.ota_enabled or self.ota_busy or not self.settings.ota_public_key_path.is_file():
            return False
        if self.ota_slot_manager is None:
            return False
        offered = offer.get("version")
        if not isinstance(offered, str):
            return False
        try:
            version = parse_version(offered)
            if version <= parse_version(__version__) or self._ota_retry_after.get(version, 0) > time.monotonic():
                return False
            return all(
                version != parse_version(failed) for failed in self.ota_slot_manager.state["failed_versions"]
            )
        except OtaError:
            return False

    async def _receive_ota(
        self, socket: ClientConnection, offer: dict[str, Any], *, audio: AudioEngine | None = None,
    ) -> bool:
        slots = self.ota_slot_manager
        version = offer.get("version")
        if slots is None or not isinstance(version, str):
            return False
        try:
            version_key = parse_version(version)
        except OtaError:
            return False

        async def recv_frame() -> dict[str, Any] | bytes:
            raw = await socket.recv()
            if isinstance(raw, bytes):
                return raw
            message = decode_control(raw)
            if message.get("type") == "clear_output":
                if audio is not None:
                    self._clear_output(audio)
                raise OtaError("OTA interrupted by a playback clear.")
            return message

        self.ota_busy = True
        try:
            async with asyncio.timeout(60):
                await _send(socket, encode_control("ota_request", version=version))
                frame = await recv_frame()
                begin = frame if isinstance(frame, dict) else {}
                size, encoded, signature = begin.get("size"), begin.get("manifest_b64"), begin.get("sig_b64")
                if (begin.get("type") != "ota_begin" or type(size) is not int
                        or not 1 <= size <= MAX_OTA_WHEEL_BYTES or size != offer.get("size")
                        or not isinstance(encoded, str) or not isinstance(signature, str)):
                    raise OtaError("OTA transfer was denied or had an invalid header.")
                manifest_bytes = base64.b64decode(encoded, validate=True)
                manifest = await asyncio.to_thread(
                    verify_ota_manifest, manifest_bytes, signature, self.settings.ota_public_key_path,
                    current_version=__version__,
                )
                if (manifest.version != version or manifest.size != size or manifest.sha256 != offer.get("sha256")
                        or manifest.filename != offer.get("filename")):
                    raise OtaError("OTA offer does not match its signed manifest.")
                digest = hashlib.sha256()
                payload = bytearray()
                while True:
                    frame = await recv_frame()
                    if isinstance(frame, bytes):
                        chunk = unpack_ota_chunk(frame)
                        if len(payload) + len(chunk) > size:
                            raise OtaError("OTA transfer exceeded the declared size.")
                        digest.update(chunk)
                        payload.extend(chunk)
                        continue
                    if frame.get("type") != "ota_end" or len(payload) != size or frame.get("sha256") != manifest.sha256:
                        raise OtaError("OTA transfer was interrupted.")
                    break
            if not hmac.compare_digest(digest.hexdigest(), manifest.sha256.lower()):
                raise OtaError("OTA wheel digest does not match the signed manifest.")
            await asyncio.to_thread(slots.stage_and_activate, manifest, bytes(payload))
        except (OtaError, TimeoutError, ValueError, OSError, ConnectionClosed) as exc:
            now = time.monotonic()
            self._ota_retry_after = {key: expiry for key, expiry in self._ota_retry_after.items() if expiry > now}
            if len(self._ota_retry_after) >= 64:
                self._ota_retry_after.pop(next(iter(self._ota_retry_after)))
            self._ota_retry_after[version_key] = now + _OTA_FAILURE_BACKOFF_S
            if isinstance(exc, ConnectionClosed):
                raise
            log.warning("Satellite OTA failed; keeping the current version.")
            return False
        finally:
            self.ota_busy = False
        log.info("Satellite OTA staged; restarting.")
        if self.on_ota_restart is not None:
            self.on_ota_restart()
        return True

    async def _run_link(
        self, socket: ClientConnection, audio: AudioEngine, detector: WakeWordDetector, *,
        initial_offer: dict[str, Any] | None = None,
    ) -> bool:
        while True:
            wake = (initial_offer if initial_offer is not None and self._can_update(initial_offer)
                    else await self._wait_for_wake(socket, audio, detector))
            initial_offer = None
            if isinstance(wake, dict):
                self._stop_timer_audio(audio)
                if await self._receive_ota(socket, wake, audio=audio):
                    return True
                _discard_mic(audio)
                detector.reset()
                continue
            prob, rms = wake
            self._stop_timer_audio(audio)
            decision, buffered = await self._request_session(socket, audio, prob, rms, detector=detector)
            if decision["type"] == "session_denied":
                _discard_mic(audio)
                detector.reset()
                continue
            if self._wake_chime_enabled and decision.get("play_chime") is True:
                self._play_clip(audio, make_wake_chime())
            play_sleep_chime = await self._stream(socket, audio, buffered, detector=detector)
            self._finish_playback(audio)
            if play_sleep_chime and self._wake_chime_enabled:
                self._play_clip(audio, make_sleep_chime())
            initial_offer = await self._cooldown(socket, audio, detector)

    def _stop_timer_audio(self, audio: AudioEngine) -> None:
        self._announcement = None
        if self._timer_playing:
            self._timer_playing = False
            audio.clear_output()
