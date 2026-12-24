import asyncio
import logging
import wave
from collections.abc import Callable
from pathlib import Path
from time import monotonic
from typing import Self

import numpy as np
from pymicro_wakeword import MicroWakeWord, MicroWakeWordFeatures, Model

from .audio import PLAY_RATE, AudioEngine
from .telemetry import TelemetryRecorder, pcm_stats

log = logging.getLogger(__name__)
TIMER_CHIME_MAX_SECONDS = 3
WAKE_MODELS = {
    "alexa": Model.ALEXA,
    "hey_jarvis": Model.HEY_JARVIS,
    "okay_nabu": Model.OKAY_NABU,
    "hey_mycroft": Model.HEY_MYCROFT,
}


class WakeWordDetector:
    def __init__(self, model_name: str = "alexa", *, probability_cutoff: float | None = None):
        self.name = model_name.lower()
        if self.name not in WAKE_MODELS:
            raise ValueError(f"Unknown wake word model: {model_name!r}")
        self._features: MicroWakeWordFeatures | None = MicroWakeWordFeatures()
        self._detector = MicroWakeWord.from_builtin(WAKE_MODELS[self.name])
        if probability_cutoff is not None:
            self._detector.probability_cutoff = probability_cutoff
        self.phrase: str = self._detector.wake_word
        self.last_max_prob = 0.0
        self._last_near_miss_ts = float("-inf")

    @property
    def probability_cutoff(self) -> float:
        return self._detector.probability_cutoff

    @probability_cutoff.setter
    def probability_cutoff(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("Wake probability cutoff must be between zero and one.")
        self._detector.probability_cutoff = value

    def process_pcm16(self, pcm16: bytes) -> float | None:
        if self._features is None:
            raise RuntimeError("Wake word detector is closed.")
        self.last_max_prob = 0.0
        trigger = None
        for features in self._features.process_streaming(pcm16):
            prob = self._detector.process_streaming_prob(features)
            if prob is not None:
                self.last_max_prob = max(self.last_max_prob, prob)
                if trigger is None and prob > self.probability_cutoff:
                    trigger = prob
        return trigger

    def reset(self) -> None:
        if self._features is not None:
            self._features.reset()
            self._detector.reset()
        self.last_max_prob = 0.0

    def close(self) -> None:
        if self._features is not None:
            self._features = None
            self._detector.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _chime(frequencies: tuple[int, int], seconds: float, peak: float) -> bytes:
    t = np.arange(round(PLAY_RATE * seconds / 2)) / PLAY_RATE
    fade = (1 - np.cos(np.pi * np.minimum(np.minimum(t, t[-1] - t) / 0.008, 1))) / 2
    notes = [np.sin(2 * np.pi * hz * t) * fade for hz in frequencies]
    return np.rint(np.concatenate(notes) * (32767 * peak)).astype("<i2").tobytes()


def make_wake_chime() -> bytes:
    return _chime((660, 880), 0.07, 0.16)


def make_sleep_chime() -> bytes:
    return _chime((660, 440), 0.10, 0.12)


def make_timer_chime(path: Path | None = None) -> bytes:
    """Load an optional 24 kHz mono PCM16 WAV, or synthesize a 3-pulse timer alert."""
    if path is None:
        pulse = _chime((659, 988), 0.24, 0.20)
        gap = b"\x00\x00" * round(PLAY_RATE * 0.16)
        return pulse + gap + pulse + gap + pulse
    try:
        with wave.open(str(path), "rb") as sound:
            frames = sound.getnframes()
            if (sound.getnchannels(), sound.getsampwidth(), sound.getframerate()) != (1, 2, PLAY_RATE):
                raise ValueError("Invalid timer WAV format.")
            if not 0 < frames <= TIMER_CHIME_MAX_SECONDS * PLAY_RATE:
                raise ValueError("Invalid timer WAV duration.")
            pcm = sound.readframes(frames)
            if len(pcm) != frames * 2:
                raise ValueError("Truncated timer WAV.")
            return pcm
    except (OSError, ValueError, EOFError, wave.Error):
        log.warning("Timer chime unavailable; check the configured WAV format.")
        return b""


async def wait_for_wake_word(
    audio: AudioEngine, detector: WakeWordDetector, *,
    alarm_allows: Callable[[], bool] | None = None, on_alarm_blocked: Callable[[], None] | None = None,
    telemetry: TelemetryRecorder | None = None,
    on_detected: Callable[[bytes], None] | None = None,
) -> float:
    locked = False
    recorder = telemetry if telemetry is not None and telemetry.enabled else None

    def alarm_locked() -> bool:
        nonlocal locked
        if alarm_allows is not None and not alarm_allows():
            if not locked:
                locked = True
                detector.reset()
                if recorder is not None:
                    recorder.emit("wake_alarm_blocked")
                if on_alarm_blocked is not None:
                    on_alarm_blocked()
            return True
        locked = False
        return False

    while True:
        chunk, _ = await audio.mic_queue.get()
        if alarm_locked():
            continue
        prob = detector.process_pcm16(chunk)
        # A confirmation may have expired during inference.
        if prob is not None and not alarm_locked():
            if on_detected is not None:
                on_detected(chunk)
            if recorder is not None:
                rms, dbfs = pcm_stats(chunk)
                recorder.emit("wake_detected", phrase=detector.phrase, prob=prob,
                              threshold=detector.probability_cutoff, rms=rms, dbfs=dbfs)
            detector.reset()
            return prob
        if recorder is not None and prob is None and detector.last_max_prob >= 0.40:
            now = monotonic()
            if now - detector._last_near_miss_ts >= 0.8:
                detector._last_near_miss_ts = now
                rms, dbfs = pcm_stats(chunk)
                recorder.emit("wake_near_miss", prob=detector.last_max_prob,
                              threshold=detector.probability_cutoff, rms=rms, dbfs=dbfs)


async def drain_cooldown(audio: AudioEngine, detector: WakeWordDetector, seconds: float) -> None:
    clock = asyncio.get_running_loop().time
    deadline = clock() + seconds
    cap = deadline + 0.5
    try:
        while True:
            now = clock()
            remaining = deadline - now
            if remaining <= 0:
                if now >= cap or not audio.output_pending():
                    break
                remaining = min(0.02, cap - now)
            try:
                async with asyncio.timeout(remaining):
                    await audio.mic_queue.get()
            except TimeoutError:
                pass
        while not audio.mic_queue.empty():
            audio.mic_queue.get_nowait()
    finally:
        detector.reset()
