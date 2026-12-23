import asyncio
import sys
import time
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from pydantic import ValidationError
from pymicro_wakeword import Model

from ha_voice import cli, live_client, wake_word
from ha_voice.alarm_guard import AlarmGuard
from ha_voice.audio import MIC_RATE, PLAY_RATE, AudioEngine
from ha_voice.config import Settings
from ha_voice.live_client import LiveClient
from ha_voice.wake_word import (
    WAKE_MODELS,
    WakeWordDetector,
    drain_cooldown,
    make_sleep_chime,
    make_wake_chime,
    wait_for_wake_word,
)


@pytest.mark.parametrize(("name", "model", "phrase"), [
    ("alexa", Model.ALEXA, "Alexa"),
    ("hey_jarvis", Model.HEY_JARVIS, "Hey Jarvis"),
    ("okay_nabu", Model.OKAY_NABU, "Okay Nabu"),
    ("hey_mycroft", Model.HEY_MYCROFT, "Hey Mycroft"),
])
def test_builtin_load_silence_reset_and_close(name, model, phrase):
    assert WAKE_MODELS[name] is model
    with WakeWordDetector(name.upper()) as detector:
        assert (detector.name, detector.phrase) == (name, phrase)
        assert 0 < detector.probability_cutoff <= 1
        for _ in range(20):
            assert detector.process_pcm16(b"\0" * (MIC_RATE // 10)) is None
        assert detector.last_max_prob <= detector.probability_cutoff
        detector.reset()
        assert detector.last_max_prob == 0
        assert detector.process_pcm16(b"\0" * (MIC_RATE // 10)) is None
    detector.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        detector.process_pcm16(b"")


def test_detector_cutoff_peak_and_resource_lifecycle(monkeypatch):
    features = Mock()
    features.process_streaming.return_value = iter(range(5))
    backend = Mock(wake_word="Alexa")
    backend.process_streaming_prob.side_effect = [None, 0.5, 0.6, 0.8, 0.2]
    monkeypatch.setattr(wake_word, "MicroWakeWordFeatures", Mock(return_value=features))
    monkeypatch.setattr(wake_word.MicroWakeWord, "from_builtin", Mock(return_value=backend))
    with WakeWordDetector(probability_cutoff=0.5) as detector:
        assert detector.probability_cutoff == backend.probability_cutoff == 0.5
        assert detector.process_pcm16(b"sample") == 0.6
        assert detector.last_max_prob == 0.8
        features.process_streaming.assert_called_once_with(b"sample")
        assert backend.process_streaming_prob.call_args_list == [call(i) for i in range(5)]
        detector.reset()
        features.reset.assert_called_once_with()
        backend.reset.assert_called_once_with()
    backend.close.assert_called_once_with()


def test_unknown_detector_model():
    with pytest.raises(ValueError, match="Unknown wake word model"):
        WakeWordDetector("unknown")


@pytest.mark.parametrize(("make_chime", "seconds", "peak", "frequencies"), [
    (make_wake_chime, 0.07, 0.16, (660, 880)),
    (make_sleep_chime, 0.10, 0.12, (660, 440)),
])
def test_chimes_are_faded_non_clipping_pcm16(make_chime, seconds, peak, frequencies):
    samples = np.frombuffer(make_chime(), dtype="<i2").astype(float)
    assert len(samples) == round(PLAY_RATE * seconds)
    assert np.max(np.abs(samples)) / 32767 == pytest.approx(peak, abs=0.005)
    for note, frequency in zip(np.split(samples, 2), frequencies, strict=True):
        assert note[0] == note[-1] == 0
        dominant_hz = np.argmax(np.abs(np.fft.rfft(note))) * PLAY_RATE / len(note)
        assert dominant_hz == pytest.approx(frequency, abs=20)


async def test_wait_for_wake_word_returns_only_probability():
    audio = AudioEngine()
    detector = Mock()
    detector.process_pcm16.side_effect = [None, None, 0.95]
    for chunk, ts in zip(b"abc", (1.0, 2.0, 3.0), strict=True):
        audio.mic_queue.put_nowait((bytes([chunk, 0]) * 1200, ts))
    assert await wait_for_wake_word(audio, detector) == 0.95
    detector.reset.assert_called_once_with()


async def test_alarm_blocks_wake_until_disarmed():
    audio = AudioEngine()
    detector = Mock()
    detector.process_pcm16.side_effect = [None, None, 0.96]
    blocked = Mock()
    disarmed = True
    task = asyncio.create_task(wait_for_wake_word(
        audio, detector, alarm_allows=lambda: disarmed, on_alarm_blocked=blocked,
    ))
    try:
        audio.mic_queue.put_nowait((b"a\0", 1.0))
        await asyncio.sleep(0)
        detector.reset.assert_not_called()
        disarmed = False
        for ts in (2.0, 3.0):
            audio.mic_queue.put_nowait((b"locked", ts))
        await asyncio.sleep(0)
        assert not task.done()
        assert audio.mic_queue.empty()
        detector.process_pcm16.assert_called_once_with(b"a\0")
        detector.reset.assert_called_once_with()
        blocked.assert_called_once_with()

        disarmed = True
        audio.mic_queue.put_nowait((b"partial", 4.0))
        await asyncio.sleep(0)
        disarmed = False
        audio.mic_queue.put_nowait((b"locked again", 5.0))
        await asyncio.sleep(0)
        assert not task.done()
        assert blocked.call_count == detector.reset.call_count == 2
        disarmed = True
        audio.mic_queue.put_nowait((b"fresh wake", 6.0))
        assert await asyncio.wait_for(task, 1) == 0.96
        assert detector.process_pcm16.call_args_list == [call(b"a\0"), call(b"partial"), call(b"fresh wake")]
        assert detector.reset.call_count == 3
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_cooldown_drains_while_waiting_for_playback():
    audio = AudioEngine()
    detector = Mock()
    pending_checked = asyncio.Event()
    pending = True

    def output_pending():
        pending_checked.set()
        return pending

    audio.output_pending = output_pending
    audio.mic_queue.put_nowait((b"initial echo", 0.0))
    task = asyncio.create_task(drain_cooldown(audio, detector, 0.01))
    await asyncio.wait_for(pending_checked.wait(), 1)
    assert not task.done()
    assert audio.mic_queue.empty()
    audio.mic_queue.put_nowait((b"later echo", 0.01))
    pending = False
    await asyncio.wait_for(task, 1)
    assert audio.mic_queue.empty()
    detector.reset.assert_called_once_with()
    detector.process_pcm16.assert_not_called()


@pytest.mark.parametrize(("handshake_count", "chime"), [(12, False), (65, False), (1, True)])
async def test_external_audio_replay_and_voice_id_chime_filter(tmp_path, monkeypatch, handshake_count, chime):
    verifier = Mock()
    verifier.completed_verdict.return_value = None
    settings = Settings(
        wake_word="hey_jarvis", ha_dry_run=True, alarm_guard_enabled=False, voice_id_enabled=True,
        usage_ledger_path=tmp_path / "usage.json",
    )
    live = LiveClient(settings, None, voice_verifier=verifier)
    forbidden = Mock(side_effect=AssertionError("Live does not own external audio"))
    monkeypatch.setattr(live_client, "AudioEngine", forbidden)

    class ExternalAudio(AudioEngine):
        async def __aenter__(self):
            assert not self._active
            self._active = True
            return self

        async def __aexit__(self, *exc):
            self._active = False

    audio = ExternalAudio()
    speech_checked = asyncio.Event()
    stop_session = asyncio.Event()
    sent = []
    now = time.monotonic()
    voiced = b"\x00\x04" * 800
    silence = b"\0" * len(voiced)
    audio.mic_queue.put_nowait((voiced, now - 0.05))  # Wake utterance is consumed before Live starts.
    await wait_for_wake_word(audio, Mock(process_pcm16=Mock(return_value=0.97)))
    handshake = [(bytes([i, 4]) * 800, now + i * 0.05) for i in range(handshake_count)]
    handshake.append((silence, now + handshake_count * 0.05))
    retained = handshake[-60:]  # 3 seconds of 50 ms chunks
    live_echo = (b"\xfe\x04" * 800, handshake[-1][1] + 0.05)
    live_command = (b"\xff\x04" * 800, live_echo[1] + 0.05)
    cutoff = now + 0.14 if chime else 0.0
    live_chunk_sent = asyncio.Event()

    def last_speech_time():
        speech_checked.set()
        return now - 1000  # Persistent stream may report old speech.

    audio.last_speech_time = last_speech_time

    class Session:
        async def send_realtime_input(self, *, audio):
            sent.append(audio.data)
            if audio.data == live_command[0]:
                live_chunk_sent.set()

        async def receive(self):
            assert sent == [retained[0][0]]  # Receiving starts before replay is finished.
            audio.mic_queue.put_nowait(live_echo)
            audio.mic_queue.put_nowait(live_command)
            await stop_session.wait()
            if False:
                yield

    @asynccontextmanager
    async def connect(**kwargs):
        assert "activated by 'Hey Jarvis'" in kwargs["config"].system_instruction
        assert live._active_audio is audio
        for item in handshake[:-1]:
            audio.mic_queue.put_nowait(item)
            await asyncio.sleep(0)
        audio.mic_queue.put_nowait(handshake[-1])
        yield Session()

    @asynccontextmanager
    async def client():
        yield SimpleNamespace(live=SimpleNamespace(connect=connect))

    monkeypatch.setattr(live_client, "_client", lambda _: SimpleNamespace(aio=client()))
    async with audio:
        task = asyncio.create_task(live.run_session(audio=audio, ignore_voice_before_ts=cutoff))
        try:
            await asyncio.wait_for(speech_checked.wait(), 1)
            await asyncio.wait_for(live_chunk_sent.wait(), 1)
            assert not task.done()
            stop_session.set()
            assert await asyncio.wait_for(task, 1)
            assert audio._active
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert sent == [pcm for pcm, _ in [*retained, live_echo, live_command]]
    assert verifier.feed_pcm16.call_args_list == [
        call(pcm, voiced=True, captured_ts=ts)
        for pcm, ts in ([live_command] if chime else [*retained[:-1], live_echo, live_command])
    ]
    forbidden.assert_not_called()
    verifier.reset_turn.assert_called_once_with()
    assert live._active_audio is None


async def test_alarm_clears_idle_persistent_playback(tmp_path):
    settings = Settings(ha_dry_run=True)
    guard = AlarmGuard(settings)
    live = LiveClient(settings, None, alarm_guard=guard)
    audio = AudioEngine()
    audio._playback.append(b"sleep chime")
    live.set_persistent_audio(audio)
    await guard._update("disarmed", connected=True)
    assert live._active_session is None and audio.output_pending()
    await guard._update("arming", connected=True)
    assert not audio.output_pending()
    live.set_persistent_audio(None)
    audio._playback.append(b"no longer owned")
    await guard._update("disarmed", connected=True)
    await guard._update("arming", connected=True)
    assert audio.output_pending()


@pytest.mark.parametrize("phase", ["handshake", "replay"])
async def test_alarm_stops_handshake_or_replay(tmp_path, monkeypatch, phase):
    settings = Settings(ha_dry_run=True, voice_id_enabled=True, usage_ledger_path=tmp_path / "usage.json")
    guard = AlarmGuard(settings)
    await guard._update("disarmed", connected=True)
    verifier = Mock(completed_verdict=Mock(return_value=None))
    live = LiveClient(settings, None, alarm_guard=guard, voice_verifier=verifier)
    audio = AudioEngine()
    audio._playback.append(b"wake chime")
    live.set_persistent_audio(audio)
    frames = [b"\x00\x04" * 800, b"\x01\x04" * 800]
    sent = []
    exited = []

    class Session:
        async def send_realtime_input(self, *, audio):
            sent.append(audio.data)

        async def receive(self):
            assert sent == frames[:1]
            await guard._update("armed_away", connected=True)
            await asyncio.Future()
            yield

    @asynccontextmanager
    async def connect(**kwargs):
        try:
            for pcm in frames:
                audio.mic_queue.put_nowait((pcm, time.monotonic()))
                await asyncio.sleep(0)
            assert audio.mic_queue.empty()
            if phase == "handshake":
                await guard._update("armed_away", connected=True)
                await asyncio.Future()
            yield Session()
        finally:
            exited.append("connect")

    @asynccontextmanager
    async def client():
        try:
            yield SimpleNamespace(live=SimpleNamespace(connect=connect))
        finally:
            exited.append("client")

    monkeypatch.setattr(live_client, "_client", lambda _: SimpleNamespace(aio=client()))
    assert not await asyncio.wait_for(live.run_session(audio=audio), 1)
    assert sent == ([] if phase == "handshake" else frames[:1])
    # Wake chime is still queued in audio._playback during this test, so echo suppression
    # keeps it out of Voice ID while still forwarding audio to Gemini.
    assert verifier.feed_pcm16.call_args_list == []
    assert exited == ["connect", "client"]
    assert not audio.output_pending()
    assert live._active_session is None
    # A cancelled handshake collector must not keep consuming the persistent stream.
    next_chunk = (b"next", time.monotonic())
    audio.mic_queue.put_nowait(next_chunk)
    await asyncio.sleep(0)
    assert audio.mic_queue.get_nowait() == next_chunk


def test_wake_settings_validation():
    settings = Settings(wake_word="HeY_JaRvIs")
    assert settings.wake_word == "hey_jarvis"
    assert settings.wake_word_enabled and settings.wake_chime_enabled
    assert settings.wake_word_threshold == 0.80
    assert (settings.voice_id_vad_rms, settings.voice_id_threshold) == (90.0, 0.46)
    assert (settings.wake_word_cooldown_s, settings.silence_timeout_seconds) == (0.8, 15)
    for invalid in ({"wake_word": "other"}, {"wake_word_threshold": -0.1},
                    {"wake_word_cooldown_s": 5.1}):
        with pytest.raises(ValidationError):
            Settings(**invalid)


async def test_playback_echo_excluded_from_voice_id_but_streamed_to_gemini(tmp_path):
    settings = Settings(ha_dry_run=True, voice_id_enabled=True)
    verifier = Mock(completed_verdict=Mock(return_value=None))
    live = LiveClient(settings, None, voice_verifier=verifier)
    audio = AudioEngine()
    now = time.monotonic()
    audio._playback_until = now + 0.20
    echo_chunk = (b"\x00\x04" * 800, now + 0.10)
    tail_chunk = (b"\x01\x04" * 800, now + 0.35)
    clean_chunk = (b"\x02\x04" * 800, now + 0.50)
    assert audio.is_playback_echo(echo_chunk[1])
    assert audio.is_playback_echo(tail_chunk[1])
    assert not audio.is_playback_echo(clean_chunk[1])
    sent = []
    done = asyncio.Event()

    class Session:
        async def send_realtime_input(self, *, audio):
            sent.append(audio.data)
            if len(sent) == 3:
                done.set()

        async def receive(self):
            await done.wait()
            if False:
                yield

    for item in (echo_chunk, tail_chunk, clean_chunk):
        audio.mic_queue.put_nowait(item)
    await asyncio.wait_for(live._session(Session(), audio), 1)
    assert sent == [echo_chunk[0], tail_chunk[0], clean_chunk[0]]
    assert verifier.feed_pcm16.call_args_list == [call(clean_chunk[0], voiced=True, captured_ts=clean_chunk[1])]


@pytest.mark.parametrize(("args", "error"), [
    (["--run", "--add"], "--add requires --enroll"),
    (["--test-wake-word", "--push-to-talk"], "--push-to-talk requires --run"),
    (["--run", "--wake-word", "other"], "invalid choice"),
    (["--run", "--wake-threshold", "invalid"], "invalid float value"),
    (["--run", "--wake-threshold", "1.2"], "--wake-threshold must be between"),
    (["--run", "--test-wake-word"], "not allowed with argument"),
])
def test_cli_rejects_invalid_wake_args(args, error, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ha-voice", *args])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


@pytest.mark.parametrize("action", [["--run", "--push-to-talk"], ["--test-wake-word"]])
def test_cli_accepts_wake_overrides(action, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "ha-voice", *action, "--wake-word", "OKAY_NABU", "--wake-threshold", "0.0", "--no-chime",
    ])

    async def run(args, settings):
        assert args.test_wake_word == ("--test-wake-word" in action)
        assert args.push_to_talk == ("--push-to-talk" in action)
        assert settings.wake_word == "okay_nabu"
        assert settings.wake_word_threshold == 0.0
        assert not settings.wake_chime_enabled
        return 0

    monkeypatch.setattr(cli, "_run", run)
    assert cli.main() == 0


def test_cli_passes_add_to_enrollment(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--enroll", "Alex", "--add"])

    async def voice_sample(settings, name, *, append, telemetry):
        assert name == "Alex" and append is True and telemetry is None
        return 0

    monkeypatch.setattr(cli, "_voice_sample", voice_sample)
    assert cli.main() == 0


def test_wake_diagnostic_reports_detections_without_live_services(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--test-wake-word", "--wake-threshold", "0.6"])
    events = []
    detector = SimpleNamespace(phrase="Alexa", probability_cutoff=0.6)

    @asynccontextmanager
    async def audio_engine(match, *args, **kwargs):
        events.append(match)
        try:
            yield object()
        finally:
            events.append("closed")

    make_detector = Mock(return_value=nullcontext(detector))
    monkeypatch.setattr(cli, "AudioEngine", audio_engine)
    monkeypatch.setattr(cli, "WakeWordDetector", make_detector)
    live = Mock(side_effect=AssertionError("The diagnostic is local only"))
    monkeypatch.setattr(cli, "LiveClient", live)
    monkeypatch.setattr(cli, "HomeAssistantClient", live)

    async def detect(audio, used_detector, *, telemetry):
        assert used_detector is detector and telemetry is None
        if "detected" in events:
            raise KeyboardInterrupt
        events.append("detected")
        return 0.92

    monkeypatch.setattr(cli, "wait_for_wake_word", detect)
    assert cli.main() == 130
    assert "Alexa detected: probability=0.920 threshold=0.600" in capsys.readouterr().out
    assert events == ["Jabra", "detected", "closed"]
    make_detector.assert_called_once_with("alexa", probability_cutoff=0.6)
    live.assert_not_called()
