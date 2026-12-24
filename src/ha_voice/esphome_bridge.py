"""Encrypted ESPHome native-API transport for voice satellites."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from collections import deque
from collections.abc import Callable, Collection
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from aioesphomeapi import APIClient, APIConnectionError, ReconnectLogic, VoiceAssistantAudioSettings
from aioesphomeapi import VoiceAssistantEventType as Event

from .audio import MAX_CLIP_SECONDS, MIC_RATE, PLAY_RATE, is_voiced, resample_pcm16
from .policy import KNOWN_ROOMS, normalize_room

if TYPE_CHECKING:
    from .hub_server import VoiceHubServer

log = logging.getLogger(__name__)
_HOST = re.compile(r"[A-Za-z0-9._:-]{1,253}")
_CHUNK_BYTES = 1024
_MAX_OUTPUT_CHUNKS = 128  # About four seconds of PCM queued at most.


@dataclass(frozen=True, slots=True)
class EsphomeSatelliteConfig:
    host: str
    noise_psk: str = field(repr=False)
    port: int = 6053

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not _HOST.fullmatch(self.host):
            raise ValueError("Invalid ESPHome host.")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("Invalid ESPHome port.")
        if not isinstance(self.noise_psk, str) or len(self.noise_psk) != 44:
            raise ValueError("ESPHome requires a base64-encoded 32-byte Noise key.")
        try:
            key = base64.b64decode(self.noise_psk, validate=True)
        except ValueError:
            raise ValueError("ESPHome requires a base64-encoded 32-byte Noise key.") from None
        if len(key) != 32 or base64.b64encode(key).decode("ascii") != self.noise_psk:
            raise ValueError("ESPHome requires a base64-encoded 32-byte Noise key.")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key in ESPHome satellite configuration.")
        result[key] = value
    return result


def load_esphome_satellites(path: Path, *, known_rooms: Collection[str] = KNOWN_ROOMS) -> dict[str, EsphomeSatelliteConfig]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except FileNotFoundError:
        return {}
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("Invalid ESPHome satellite JSON.") from None
    if not isinstance(raw, dict):
        raise ValueError("Expected a room mapping for ESPHome satellites.")
    satellites: dict[str, EsphomeSatelliteConfig] = {}
    for room, item in raw.items():
        if room != normalize_room(room, known_rooms=known_rooms):
            raise ValueError("ESPHome room keys must be canonical.")
        if (not isinstance(item, dict) or not {"host", "noise_psk"} <= item.keys()
                or item.keys() - {"host", "port", "noise_psk"}):
            raise ValueError("Each ESPHome satellite requires a host and Noise key, with an optional port.")
        satellites[room] = EsphomeSatelliteConfig(host=item["host"], port=item.get("port", 6053),
                                                 noise_psk=item["noise_psk"])
    return satellites


class EsphomeAudioBridge:
    """Bounded PCM queues and playback state, owned by the hub event loop."""

    def __init__(
        self, send_audio: Callable[[bytes], None],
        send_event: Callable[[Event, dict[str, str] | None], None],
        *, vad_rms: float = 90.0, alarm_allows: Callable[[], bool] | None = None,
    ):
        self.mic_queue: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=60)
        self._send_audio = send_audio
        self._send_event = send_event
        self._vad_rms = vad_rms
        self._alarm_allows = alarm_allows
        self._last_speech = time.monotonic()
        self._playback_until = 0.0
        self._outbound: deque[bytes | None] = deque()
        self._output_task: asyncio.Task[None] | None = None
        self._streaming = False
        self._running = False
        self._uplink = False
        self._timer_run: object | None = None

    @property
    def playing_timer(self) -> bool:
        return self._timer_run is not None

    def _allowed(self) -> bool:
        return self._alarm_allows is None or self._alarm_allows()

    def start_session(self) -> bool:
        if not self._allowed():
            return False
        self.end_run()
        self._last_speech = time.monotonic()
        self._running = self._uplink = True
        try:
            self._send_event(Event.VOICE_ASSISTANT_RUN_START, None)
            self._send_event(Event.VOICE_ASSISTANT_STT_START, None)
        except (APIConnectionError, OSError):
            self.end_run()
            return False
        return True

    def stop_mic(self) -> None:
        self._uplink = False

    def feed_mic(self, pcm16: bytes, captured_ts: float) -> None:
        if not pcm16 or len(pcm16) % 2 or len(pcm16) > 2 * MIC_RATE:
            return
        if is_voiced(pcm16, self._vad_rms):
            self._last_speech = captured_ts
        if self.mic_queue.full():
            self.mic_queue.get_nowait()
        self.mic_queue.put_nowait((pcm16, captured_ts))

    def receive_audio(self, pcm16: bytes) -> None:
        if self._uplink and self._allowed():
            self.feed_mic(pcm16, time.monotonic())

    def enqueue_output(self, pcm24k_bytes: bytes) -> None:
        if not pcm24k_bytes or len(pcm24k_bytes) % 2 or not self._allowed():
            return
        # Keep a slot for the response boundary; existing markers also count.
        available = _MAX_OUTPUT_CHUNKS - len(self._outbound) - 1
        if available <= 0:
            return
        # Clip the input before resampling so a single frame cannot defeat the bound.
        pcm = resample_pcm16(pcm24k_bytes[:available * _CHUNK_BYTES * PLAY_RATE // MIC_RATE], PLAY_RATE, MIC_RATE)
        for start in range(0, len(pcm), _CHUNK_BYTES):
            self._outbound.append(pcm[start:start + _CHUNK_BYTES])
        if self._outbound and self._output_task is None:
            self._output_task = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        try:
            while self._outbound and self._allowed():
                chunk = self._outbound.popleft()
                if chunk is None:
                    self._end_stream()
                    continue
                if not self._streaming:
                    self._send_event(Event.VOICE_ASSISTANT_TTS_STREAM_START, None)
                    self._streaming = True
                self._send_audio(chunk)
                seconds = len(chunk) / (2 * MIC_RATE)
                self._playback_until = time.monotonic() + seconds
                await asyncio.sleep(seconds)
        except Exception:
            log.warning("ESPHome audio delivery failed.")
            self._end_stream()
        finally:
            if self._output_task is asyncio.current_task():
                self._outbound.clear()
                self._output_task = None
                if not self._allowed():
                    self._end_stream()

    def finish_response(self) -> None:
        """End the stream after the last queued chunk, not during a generation gap."""
        if self._output_task is None:
            self._end_stream()
        elif len(self._outbound) < _MAX_OUTPUT_CHUNKS and (not self._outbound or self._outbound[-1] is not None):
            self._outbound.append(None)

    def _end_stream(self) -> None:
        if self._streaming:
            self._streaming = False
            with suppress(APIConnectionError, OSError):
                self._send_event(Event.VOICE_ASSISTANT_TTS_STREAM_END, None)

    def clear_output(self) -> None:
        self._outbound.clear()
        self._playback_until = 0.0
        task, self._output_task = self._output_task, None
        if task is not None:
            task.cancel()
        self._end_stream()

    def end_run(self) -> None:
        self.stop_mic()
        while not self.mic_queue.empty():
            self.mic_queue.get_nowait()
        self.clear_output()
        self._timer_run = None
        if self._running:
            self._running = False
            with suppress(APIConnectionError, OSError):
                self._send_event(Event.VOICE_ASSISTANT_RUN_END, None)

    @property
    def is_running(self) -> bool:
        return self._running

    def output_pending(self) -> bool:
        return bool(self._outbound) or time.monotonic() < self._playback_until

    def is_playback_echo(self, captured_ts: float, tail_s: float = 0.16) -> bool:
        return self._playback_until > 0.0 and captured_ts < self._playback_until + tail_s

    def last_speech_time(self) -> float:
        return self._last_speech

    async def play_announcement(self, pcm24k_bytes: bytes) -> bool:
        if (not pcm24k_bytes or len(pcm24k_bytes) % 2 or len(pcm24k_bytes) > MAX_CLIP_SECONDS * PLAY_RATE * 2
                or self._running or not self._allowed()):
            return False
        alert = self._timer_run = object()
        self._running = True
        try:
            pcm = resample_pcm16(pcm24k_bytes, PLAY_RATE, MIC_RATE)
            self._send_event(Event.VOICE_ASSISTANT_RUN_START, None)
            self._send_event(Event.VOICE_ASSISTANT_TTS_STREAM_START, None)
            self._streaming = True
            # Pace complete clips directly, rather than truncating them to the
            # bounded live-response backlog.
            for start in range(0, len(pcm), _CHUNK_BYTES):
                if self._timer_run is not alert or not self._streaming or not self._allowed():
                    return False
                chunk = pcm[start:start + _CHUNK_BYTES]
                self._send_audio(chunk)
                duration = len(chunk) / (2 * MIC_RATE)
                self._playback_until = time.monotonic() + duration
                await asyncio.sleep(duration)
            return self._timer_run is alert and self._streaming and self._allowed()
        except (APIConnectionError, OSError):
            return False
        finally:
            if self._timer_run is alert:
                self.end_run()

    async def play_timer_chime(self, pcm24k_bytes: bytes) -> None:
        await self.play_announcement(pcm24k_bytes)


class _Peer:
    def __init__(self, room: str, config: EsphomeSatelliteConfig, hub: VoiceHubServer):
        self.room = room
        self.hub = hub
        self.connected = False
        self._starting = False
        self._unsubscribe: Callable[[], None] | None = None
        self.client = APIClient(config.host, config.port, password=None, noise_psk=config.noise_psk)
        self.bridge = EsphomeAudioBridge(
            self.client.send_voice_assistant_audio, self.client.send_voice_assistant_event,
            vad_rms=hub.settings.voice_id_vad_rms,
            alarm_allows=lambda: self.connected and hub.alarm_allows(),
        )
        self.reconnect = ReconnectLogic(
            client=self.client, on_connect=self._connect, on_disconnect=self._disconnect, allow_plaintext_fallback=False,
        )

    async def _connect(self) -> None:
        self._unsubscribe = self.client.subscribe_voice_assistant(
            handle_start=self._handle_start, handle_stop=self._handle_stop, handle_audio=self._handle_audio,
        )
        self.connected = True

    async def _disconnect(self, _expected: bool) -> None:
        self.connected = False
        self.hub.stop_esphome_wake(self.bridge)
        if self._unsubscribe is not None:
            with suppress(APIConnectionError, OSError):
                self._unsubscribe()
            self._unsubscribe = None
        self.bridge.end_run()

    async def _handle_start(
        self, _conversation_id: str, _flags: int, _audio_settings: VoiceAssistantAudioSettings,
        _wake_word_phrase: str | None,
    ) -> int:
        if self._starting:
            return 0
        self._starting = True
        try:
            if self.bridge.playing_timer:
                self.bridge.end_run()
            # Native API wake requests do not carry PCM/RMS on this subscription.
            if not self.connected or not await self.hub.request_esphome_wake(self.room, self.bridge, rms=0.0):
                with suppress(APIConnectionError, OSError):
                    self.client.send_voice_assistant_event(
                        Event.VOICE_ASSISTANT_ERROR, {"code": "wake-denied", "message": "Voice session unavailable."},
                    )
                    self.client.send_voice_assistant_event(Event.VOICE_ASSISTANT_RUN_END, None)
            return 0  # Audio uses the encrypted API stream, not UDP.
        finally:
            self._starting = False

    async def _handle_stop(self, abort: bool) -> None:
        self.bridge.stop_mic()
        if abort:
            self.hub.stop_esphome_wake(self.bridge)
            self.bridge.end_run()

    async def _handle_audio(self, data: bytes, _data2: bytes | None = None) -> None:
        self.bridge.receive_audio(data)

    async def aclose(self) -> None:
        try:
            await self.reconnect.stop()
            await self._disconnect(True)
        finally:
            await self.client.disconnect()


class EsphomeSatelliteManager:
    def __init__(self, configs: dict[str, EsphomeSatelliteConfig], hub: VoiceHubServer):
        self._peers = {room: _Peer(room, config, hub) for room, config in configs.items()}

    @property
    def connected_count(self) -> int:
        return sum(peer.connected for peer in self._peers.values())

    @property
    def connected_rooms(self) -> frozenset[str]:
        return frozenset(room for room, peer in self._peers.items() if peer.connected)

    async def start(self) -> None:
        for peer in self._peers.values():
            await peer.reconnect.start()

    async def aclose(self) -> None:
        await asyncio.gather(*(peer.aclose() for peer in self._peers.values()), return_exceptions=True)

    async def play_timer_chime(self, room: str, pcm24k_bytes: bytes) -> None:
        await self.play_announcement(room, pcm24k_bytes)

    async def play_announcement(self, room: str, pcm24k_bytes: bytes) -> bool:
        peer = self._peers.get(room)
        if peer is not None and peer.connected and not peer._starting:
            return await peer.bridge.play_announcement(pcm24k_bytes)
        return False

    def clear_timer_chimes(self) -> None:
        for peer in self._peers.values():
            if peer.bridge.playing_timer:
                peer.bridge.end_run()
