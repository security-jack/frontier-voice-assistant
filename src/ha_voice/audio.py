import asyncio
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import soxr

MIC_RATE = 16_000
PLAY_RATE = 24_000
MAX_CLIP_SECONDS = 16


class AudioBackendError(RuntimeError):
    """PortAudio is unavailable on this host."""


class _LazySoundDevice:
    def __getattr__(self, name: str) -> Any:
        try:
            import sounddevice
        except (ImportError, OSError):
            raise AudioBackendError("PortAudio is not available.") from None
        return getattr(sounddevice, name)


sd = _LazySoundDevice()


class SessionAudio(Protocol):
    mic_queue: asyncio.Queue[tuple[bytes, float]]

    def enqueue_output(self, pcm24k_bytes: bytes) -> None: ...
    def clear_output(self) -> None: ...
    def output_pending(self) -> bool: ...
    def is_playback_echo(self, captured_ts: float, tail_s: float = 0.16) -> bool: ...
    def last_speech_time(self) -> float: ...


def is_voiced(pcm: bytes, rms: float = 220.0) -> bool:
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    return bool(samples.size and np.mean(samples**2) >= rms**2)


@dataclass(frozen=True, slots=True)
class AudioDevice:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float


def list_audio_devices() -> list[AudioDevice]:
    hosts = sd.query_hostapis()
    return [
        AudioDevice(i, d["name"], hosts[d["hostapi"]]["name"], d["max_input_channels"],
                    d["max_output_channels"], d["default_samplerate"])
        for i, d in enumerate(sd.query_devices())
    ]


def resolve_devices(
    match: str = "Jabra", input_idx: int | None = None, output_idx: int | None = None
) -> tuple[AudioDevice, AudioDevice]:
    devices = list_audio_devices()

    def pick(direction: str, index: int | None) -> AudioDevice:
        def channels(device: AudioDevice) -> int:
            return device.max_input_channels if direction == "input" else device.max_output_channels

        if index is not None:
            for device in devices:
                if device.index == index and channels(device):
                    return device
            raise ValueError(f"Device {index} has no {direction} channels or does not exist.")
        matches = [
            device for device in devices
            if match.strip() and match.casefold() in device.name.casefold()
            and "sonar" not in device.name.casefold() and channels(device)
        ]
        if not matches:
            raise ValueError(f"No {direction} device matches {match!r}; use --list-devices and an index override.")

        def preference(device: AudioDevice) -> tuple[int, int, int]:
            host = device.hostapi.casefold()
            rank = 0 if "wasapi" in host else 1 if "mme" in host else 2
            return rank, int(device.name.casefold() != match.casefold()), device.index

        return min(matches, key=preference)

    return pick("input", input_idx), pick("output", output_idx)


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    if len(pcm) % 2:
        raise ValueError("PCM16 must contain whole samples.")
    if src_rate == dst_rate or not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.int16, copy=False)
    return soxr.resample(samples, src_rate, dst_rate, quality="HQ").astype("<i2", copy=False).tobytes()


class StreamingResampler:
    def __init__(self, src_rate: int, dst_rate: int):
        self._stream = None if src_rate == dst_rate else soxr.ResampleStream(
            src_rate, dst_rate, num_channels=1, dtype="int16", quality="HQ",
        )

    def process(self, pcm16: bytes) -> bytes:
        if len(pcm16) % 2:
            raise ValueError("PCM16 must contain whole samples.")
        if self._stream is None or not pcm16:
            return pcm16
        samples = np.frombuffer(pcm16, dtype="<i2").astype(np.int16, copy=False)
        return self._stream.resample_chunk(samples).astype("<i2", copy=False).tobytes()

    def finish(self) -> bytes:
        if self._stream is None:
            return b""
        try:
            return self._stream.resample_chunk(np.empty(0, dtype=np.int16), last=True).astype("<i2", copy=False).tobytes()
        finally:
            self.reset()

    def reset(self) -> None:
        if self._stream is not None:
            self._stream.clear()


def _open_stream(
    device: AudioDevice, desired_rate: int, *, input_stream: bool, callback: Any
) -> Any:
    stream_type = sd.RawInputStream if input_stream else sd.RawOutputStream
    max_channels = device.max_input_channels if input_stream else device.max_output_channels
    error: Exception | None = None
    for rate in dict.fromkeys((desired_rate, round(device.default_samplerate))):
        for channels in range(1, min(2, max_channels) + 1):
            try:
                return stream_type(
                    device=device.index, samplerate=rate, channels=channels,
                    dtype="int16", blocksize=round(rate * (0.05 if input_stream else 0.02)),
                    latency="low", callback=callback,
                )
            except (sd.PortAudioError, ValueError) as exc:
                error = exc
    raise RuntimeError(f"Cannot open {device.name} ({device.hostapi}): {error}") from error


class AudioEngine:
    max_playback_bytes = PLAY_RATE * 2 * 2 * 10

    def __init__(
        self, match: str = "Jabra", input_idx: int | None = None, output_idx: int | None = None,
        *, vad_rms: float = 220.0,
    ):
        self._selection = match, input_idx, output_idx
        self._vad_rms = vad_rms
        self.mic_queue: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=10)
        self._playback: deque[bytes] = deque()
        self._playback_bytes = 0
        self._playback_lock = threading.Lock()
        self._last_speech = time.monotonic()
        self._playback_until = 0.0
        self._active = False
        self._mic_resampler: StreamingResampler | None = None
        self._speaker_resampler: StreamingResampler | None = None

    async def __aenter__(self) -> "AudioEngine":
        self._loop = asyncio.get_running_loop()
        microphone, speaker = resolve_devices(*self._selection)
        self._mic = _open_stream(microphone, MIC_RATE, input_stream=True, callback=self._record)
        try:
            self._speaker = _open_stream(speaker, PLAY_RATE, input_stream=False, callback=self._play)
            try:
                self._mic_resampler = StreamingResampler(round(self._mic.samplerate), MIC_RATE)
                self._speaker_resampler = StreamingResampler(PLAY_RATE, round(self._speaker.samplerate))
                self._last_speech = time.monotonic()
                self._active = True
                self._speaker.start()
                self._mic.start()
            except BaseException:
                self._speaker.close()
                raise
        except BaseException:
            self._active = False
            self._mic.close()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._active = False
        self.clear_output()
        try:
            self._mic.close()
        finally:
            self._speaker.close()

    def _record(self, indata: Any, frames: int, timing: Any, status: Any) -> None:
        captured_ts = time.monotonic()
        self._loop.call_soon_threadsafe(self._ingest, bytes(indata), captured_ts)

    def _ingest(self, data: bytes, captured_ts: float) -> None:
        if not self._active or self._mic_resampler is None:
            return
        if self._mic.channels > 1:
            data = np.frombuffer(data, dtype="<i2").reshape(-1, self._mic.channels).mean(axis=1).astype("<i2").tobytes()
        data = self._mic_resampler.process(data)
        if not data:
            return
        if is_voiced(data, self._vad_rms):
            self._last_speech = captured_ts
        if self.mic_queue.full():
            self.mic_queue.get_nowait()
        self.mic_queue.put_nowait((data, captured_ts))

    def _play(self, outdata: Any, frames: int, timing: Any, status: Any) -> None:
        output = memoryview(outdata).cast("B")
        output[:] = b"\0" * len(output)
        with self._playback_lock:
            offset = 0
            while offset < len(output) and self._playback:
                chunk = self._playback.popleft()
                used = min(len(chunk), len(output) - offset)
                output[offset:offset + used] = chunk[:used]
                offset += used
                if used < len(chunk):
                    self._playback.appendleft(chunk[used:])
            self._playback_bytes -= offset
            if offset:
                self._playback_until = time.monotonic() + max(
                    frames / self._speaker.samplerate,
                    timing.outputBufferDacTime - timing.currentTime + frames / self._speaker.samplerate,
                )

    def enqueue_output(self, pcm24k_bytes: bytes) -> None:
        with self._playback_lock:
            data = (self._speaker_resampler.process(pcm24k_bytes) if self._speaker_resampler is not None
                    else resample_pcm16(pcm24k_bytes, PLAY_RATE, round(self._speaker.samplerate)))
            self._queue_playback(data)

    def finish_response(self) -> None:
        """Drain the resampler's tail only at a normal end of a playback stream."""
        with self._playback_lock:
            if self._speaker_resampler is not None:
                self._queue_playback(self._speaker_resampler.finish())

    def enqueue_announcement(self, pcm: bytes) -> None:
        """Queue one bounded clip without truncating it at the live-audio backlog limit."""
        if len(pcm) > MAX_CLIP_SECONDS * PLAY_RATE * 2:
            raise ValueError("Announcement clip exceeds the playback limit.")
        rate = round(self._speaker.samplerate)
        data = resample_pcm16(pcm, PLAY_RATE, rate)
        with self._playback_lock:
            limit = max(len(data) * self._speaker.channels, MAX_CLIP_SECONDS * rate * self._speaker.channels * 2)
            self._queue_playback(data, limit=limit)

    def _queue_playback(self, data: bytes, *, limit: int | None = None) -> None:
        if not data:
            return
        if limit is None:
            limit = self.max_playback_bytes
        if self._speaker.channels > 1:
            data = np.repeat(np.frombuffer(data, dtype="<i2"), self._speaker.channels).astype("<i2", copy=False).tobytes()
        data = data[-limit:]
        self._playback.append(data)
        self._playback_bytes += len(data)
        while self._playback_bytes > limit:
            self._playback_bytes -= len(self._playback.popleft())

    def clear_output(self) -> None:
        with self._playback_lock:
            self._playback.clear()
            self._playback_bytes = 0
            self._playback_until = 0.0
            if self._speaker_resampler is not None:
                self._speaker_resampler.reset()

    def last_speech_time(self) -> float:
        return self._last_speech

    def output_pending(self) -> bool:
        with self._playback_lock:
            return bool(self._playback) or time.monotonic() < self._playback_until

    def is_playback_echo(self, captured_ts: float, tail_s: float = 0.16) -> bool:
        with self._playback_lock:
            if self._playback:
                return True
            return self._playback_until > 0.0 and captured_ts < self._playback_until + tail_s


async def run_loopback_test(
    seconds: float = 3.0, match: str = "Jabra", input_idx: int | None = None, output_idx: int | None = None
) -> None:
    if not math.isfinite(seconds) or seconds < 1 / MIC_RATE:
        raise ValueError("Recording duration must be positive and finite.")
    print(f"Recording for {seconds:g} seconds; speak now.")
    async with AudioEngine(match, input_idx, output_idx) as audio:
        recording = await collect_pcm(audio, seconds)
        samples = np.frombuffer(recording, dtype="<i2").astype(np.float32) / 32768

        def dbfs(level: float) -> float:
            return 20 * math.log10(level) if level > 0 else -math.inf

        print(f"Peak: {dbfs(float(np.max(np.abs(samples)))):.1f} dBFS; "
              f"RMS: {dbfs(float(np.sqrt(np.mean(samples**2)))):.1f} dBFS. Playing back.")
        audio.enqueue_output(resample_pcm16(recording, MIC_RATE, PLAY_RATE))
        audio.finish_response()
        async with asyncio.timeout(seconds + 2):
            while audio.output_pending():
                await asyncio.sleep(0.02)


async def collect_pcm(audio: AudioEngine, seconds: float, *, voiced_only: bool = False) -> bytes:
    remaining = round(seconds * MIC_RATE) * 2
    chunks: list[bytes] = []
    while remaining:
        pcm, _ = await asyncio.wait_for(audio.mic_queue.get(), timeout=2)
        data = pcm[:remaining]
        if not voiced_only or is_voiced(data, audio._vad_rms):
            chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)
