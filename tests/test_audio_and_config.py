from types import SimpleNamespace

import numpy as np
import pytest

from ha_voice import audio
from ha_voice.config import Settings


def test_device_selection_prefers_jabra_wasapi(monkeypatch):
    monkeypatch.setattr(audio, "list_audio_devices", lambda: [
        audio.AudioDevice(0, "Jabra SPEAK 410 USB", "MME", 1, 2, 44100),
        audio.AudioDevice(1, "SteelSeries Sonar (Jabra)", "Windows WASAPI", 1, 2, 48000),
        audio.AudioDevice(2, "Jabra SPEAK 410 USB", "Windows WASAPI", 0, 2, 48000),
        audio.AudioDevice(3, "Jabra SPEAK 410 USB", "Windows WASAPI", 2, 0, 48000),
    ])
    assert [d.index for d in audio.resolve_devices("jabra")] == [3, 2]
    assert [d.index for d in audio.resolve_devices(input_idx=0)] == [0, 2]
    with pytest.raises(ValueError, match="no input channels"):
        audio.resolve_devices(input_idx=2)


def test_pcm_resampling():
    samples = np.arange(2400, dtype="<i2")
    result = audio.resample_pcm16(samples.tobytes(), 48_000, 16_000)
    downsampled = np.frombuffer(result, dtype="<i2")
    assert len(downsampled) == 800
    np.testing.assert_allclose(downsampled[50:-50], samples[::3][50:-50], atol=2)
    result = audio.resample_pcm16(samples.tobytes(), 24_000, 48_000)
    assert len(result) == 2 * len(samples.tobytes())
    samples = np.array([-200, 0, 200], dtype="<i2").tobytes()
    assert len(audio.resample_pcm16(samples, 24_000, 48_000)) == 2 * len(samples)
    assert audio.resample_pcm16(samples, 16_000, 16_000) == samples
    assert audio.resample_pcm16(b"", 48_000, 16_000) == b""


async def test_native_rate_fallback_and_immediate_flush(monkeypatch):
    device = audio.AudioDevice(29, "Jabra", "Windows WASAPI", 1, 2, 48000)
    monkeypatch.setattr(audio, "resolve_devices", lambda *args: (device, device))
    seen_rates = []

    class Stream:
        def __init__(self, *, samplerate, channels, callback, **kwargs):
            seen_rates.append(samplerate)
            if samplerate != 48000:
                raise ValueError("Unsupported rate")
            self.samplerate, self.channels, self.callback = samplerate, channels, callback

        def start(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(audio, "sd", SimpleNamespace(
        RawInputStream=Stream, RawOutputStream=Stream, PortAudioError=audio.AudioBackendError,
    ))
    async with audio.AudioEngine() as engine:
        for _ in range(4):
            engine._ingest(np.full(2400, 800, dtype="<i2").tobytes(), 123.0)
        pcm, captured = engine.mic_queue.get_nowait()
        assert pcm and len(pcm) % 2 == 0 and captured == 123.0
        engine.enqueue_output(np.full(1200, 500, dtype="<i2").tobytes())
        engine.finish_response()
        buffer = bytearray(960 * 2)
        timing = SimpleNamespace(outputBufferDacTime=10, currentTime=0)
        engine._play(buffer, 960, timing, None)
        assert any(buffer)
        assert engine.output_pending()
        engine.clear_output()
        assert not engine.output_pending()
        engine._play(buffer, 960, timing, None)
        assert not any(buffer)
    assert seen_rates == [16_000, 48_000, 24_000, 24_000, 48_000]


def test_playback_queue_is_byte_bounded_and_evicts_oldest(monkeypatch):
    engine = audio.AudioEngine()
    engine._speaker = SimpleNamespace(samplerate=audio.PLAY_RATE, channels=2)
    assert engine.max_playback_bytes == 960_000
    monkeypatch.setattr(engine, "max_playback_bytes", 16)
    for value in (1, 2, 3):
        engine.enqueue_output(bytes((value, 0)) * 2)
    assert engine._playback_bytes == 16
    assert list(engine._playback) == [b"\x02\0" * 4, b"\x03\0" * 4]

    out = bytearray(4)
    engine._play(out, 1, SimpleNamespace(outputBufferDacTime=1, currentTime=0), None)
    assert out == b"\x02\0" * 2 and engine._playback_bytes == 12
    engine.enqueue_output(b"\x04\0" * 12)
    assert list(engine._playback) == [b"\x04\0" * 8]
    assert engine._playback_bytes == 16
    engine.clear_output()
    assert engine._playback_bytes == 0


@pytest.mark.parametrize(("session", "silence", "expected"), [
    (999, 0, (600, 5)), (0, 999, (15, 120)), (300, 25, (300, 25)),
    (15, 120, (15, 120)), (600, 5, (600, 5)),
])
def test_session_settings_are_clamped(session, silence, expected):
    settings = Settings(max_session_seconds=session, silence_timeout_seconds=silence)
    assert (settings.max_session_seconds, settings.silence_timeout_seconds) == expected


def test_default_model_and_thinking_config(tmp_path):
    from google.genai import types

    from ha_voice.live_client import LiveClient

    settings = Settings()
    client = LiveClient(settings, None)
    assert settings.gemini_model == "gemini-live-1"
    assert client._config().thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
    settings.gemini_model = "gemini-2.5-flash-native-audio-latest"
    assert client._config().thinking_config is None
    settings.gemini_model = "gemini-live-1"
    for value in ("", "none"):
        settings.gemini_thinking_level = value
        assert client._config().thinking_config is None


def test_cli_disallows_voice_id_bypass_with_live_ha(monkeypatch, capsys):
    import sys

    from ha_voice.cli import main

    monkeypatch.setenv("HA_DRY_RUN", "false")
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--run", "--no-voice-id"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
    assert "--no-voice-id requires Home Assistant dry-run mode" in capsys.readouterr().err
