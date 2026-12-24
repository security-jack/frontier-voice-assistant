"""Focused regression tests for recent alarm, audio, registry and CLI hardening."""

import asyncio
import hashlib
import json
import logging
import os
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
import soxr
from pydantic import ValidationError

from ha_voice import audio, cli, config, esphome_bridge, ha_client, hub_server, safety, satellite_client, satellite_protocol
from ha_voice.audio import PLAY_RATE, AudioEngine, StreamingResampler, resample_pcm16
from ha_voice.config import Settings
from ha_voice.ha_client import HomeAssistantClient
from ha_voice.house_config import KNOWN_ROOMS, HouseConfig
from ha_voice.hub_server import RemoteAudioBridge, VoiceHubServer, _Satellite
from ha_voice.live_client import LiveClient
from ha_voice.policy import OFFICE_ONLY_TOOLS, UnknownRoomError, normalize_room, tools_for_room
from ha_voice.satellite_client import SatelliteClient
from ha_voice.satellite_protocol import (
    AUDIO_DOWN,
    MAX_AUDIO_PCM,
    SatelliteRegistry,
    decode_control,
    encode_control,
    pack_audio,
    pack_ota_chunk,
)

UNAVAILABLE_NOTE = "Entity is currently unavailable or unknown; do not claim it is off or on."


async def _wait_until(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Condition was not met before timeout.")
        await asyncio.sleep(0.005)


def _settings(tmp_path: Path, **overrides) -> Settings:
    base = {
        "ha_dry_run": True,
        "alarm_guard_enabled": False,
        "voice_id_enabled": False,
        "house_config_path": tmp_path / "house_config.json",
        "debug_log_path": tmp_path / "debug.jsonl",
        "google_client_secret_path": tmp_path / "google_secret.json",
        "google_tokens_path": tmp_path / "google_tokens.json",
        "usage_ledger_path": tmp_path / "usage.json",
        "satellites_path": tmp_path / "satellites.json",
        "esphome_satellites_path": tmp_path / "esphome_satellites.json",
        "hub_tls_cert_path": tmp_path / "tls" / "hub_server.crt",
        "hub_tls_key_path": tmp_path / "tls" / "hub_server.key",
        "hub_ca_cert_path": tmp_path / "tls" / "hub_ca.crt",
        "satellite_ca_cert_path": tmp_path / "tls" / "hub_ca.crt",
        "ota_dir": tmp_path / "ota",
        "ota_private_key_dir": tmp_path / "ota_keys",
        "ota_public_key_path": tmp_path / "ota" / "ota_signing.pub",
        "ota_root": tmp_path / "ota_slots",
        "voiceprints_path": tmp_path / "voiceprints.json",
        "voice_id_model_path": tmp_path / "model.onnx",
        "data_dir": tmp_path,
    }
    base.update(overrides)
    return Settings(**base)


def _write_house_config(path: Path, *, custom_rooms=("study",)) -> Path:
    path.write_text(json.dumps({
        "write_entities": ["light.living_room", "media_player.living_room"],
        "read_entities": [
            "light.living_room", "media_player.living_room",
            "sensor.living_room_temperature", "alarm_control_panel.home_alarm",
        ],
        "read_prefixes": ["sensor.local_"],
        "room_device_hints": {room: "light.living_room" for room in custom_rooms},
        "device_cheatsheet": "Living room: light.living_room.",
    }), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Bug #1: Alarm arming flushes buffered playback on every connected satellite
# ---------------------------------------------------------------------------


async def test_alarm_arming_flushes_all_idle_satellites_and_prioritises_clear_output(tmp_path):
    hub = VoiceHubServer(_settings(tmp_path))
    await hub.alarm_guard._update("disarmed", connected=True)
    assert hub._active is None and hub._session_task is None
    assert hub._candidates == {}
    assert hub.timers.list_timers()["timers"] == []

    satellites = {}
    for index, room in enumerate(("living_room", "kitchen")):
        satellite = _Satellite(
            room, SimpleNamespace(), hashlib.sha256(f"token-{index}".encode()).hexdigest(),
            timer_alerts=True,
        )
        satellite.playback_epoch = index + 3
        satellite.timer_alert_until = 99.0
        satellite.outbound.put_nowait(pack_audio(AUDIO_DOWN, b"\x01\x00" * 100))
        satellite.outbound.put_nowait(encode_control("session_start", play_chime=True))
        satellite.outbound.put_nowait(encode_control("timer_alert", label="Tea"))
        satellite.outbound.put_nowait(encode_control("output_end"))
        satellite.outbound.put_nowait(encode_control("session_end", play_sleep_chime=True))
        satellite.outbound.put_nowait(encode_control("pong"))
        hub._satellites[room] = satellite
        satellites[room] = satellite

    try:
        await hub.alarm_guard._update("armed_away", connected=True)
        for index, satellite in enumerate(satellites.values()):
            frames = []
            while not satellite.outbound.empty():
                frame = satellite.outbound.get_nowait()
                assert isinstance(frame, str)
                frames.append(decode_control(frame))
            assert frames == [
                {"type": "clear_output"},
                {"type": "session_end", "play_sleep_chime": False},
                {"type": "pong"},
            ]
            assert satellite.playback_epoch == index + 4
            assert satellite.timer_alert_until == 0.0
    finally:
        await hub.timers.aclose()


async def test_alarm_arming_marks_overloaded_if_controls_cannot_fit_after_clear_output(tmp_path):
    hub = VoiceHubServer(_settings(tmp_path))
    await hub.alarm_guard._update("disarmed", connected=True)
    satellite = _Satellite("living_room", SimpleNamespace(), "0" * 64)
    satellite.outbound = asyncio.Queue(maxsize=1)
    satellite.outbound.put_nowait(encode_control("pong"))
    hub._satellites["living_room"] = satellite
    try:
        await hub.alarm_guard._update("armed_away", connected=True)
        frames = _drain_controls(satellite)
        assert frames == [{"type": "clear_output"}]
        assert satellite.overloaded.is_set()
    finally:
        await hub.timers.aclose()


def _drain_controls(satellite: _Satellite) -> list[dict]:
    frames = []
    while not satellite.outbound.empty():
        raw = satellite.outbound.get_nowait()
        assert isinstance(raw, str)
        frames.append(decode_control(raw))
    return frames


class _QueueSocket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.sent = []

    async def recv(self):
        return await self.incoming.get()

    async def send(self, frame):
        self.sent.append(frame)


class _SatelliteAudio:
    def __init__(self):
        self.mic_queue = asyncio.Queue()
        self.enqueued = []
        self.clear_count = 0

    def enqueue_output(self, pcm):
        self.enqueued.append(pcm)

    def clear_output(self):
        self.clear_count += 1

    def output_pending(self):
        return False


class _DrainingAudio(_SatelliteAudio):
    def __init__(self):
        super().__init__()
        self.pending = True
        self.pending_checked = asyncio.Event()

    def clear_output(self):
        self.clear_count += 1
        self.pending = False

    def output_pending(self):
        self.pending_checked.set()
        return self.pending


class _FakeDetector:
    def __init__(self, wake_pcm):
        self.wake_pcm = wake_pcm
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def process_pcm16(self, pcm):
        return 0.9 if pcm == self.wake_pcm else None


async def test_satellite_wait_for_wake_processes_clear_output_and_stays_connected(monkeypatch):
    monkeypatch.setattr(satellite_client, "make_timer_chime", lambda _: b"\x00\x00")
    wake_pcm = b"\x00\x04" * 800
    audio = _SatelliteAudio()
    detector = _FakeDetector(wake_pcm)
    socket = _QueueSocket()
    client = SatelliteClient(Settings())
    task = asyncio.create_task(client._wait_for_wake(socket, audio, detector))
    try:
        socket.incoming.put_nowait(encode_control("clear_output"))
        await _wait_until(lambda: audio.clear_count == 1)
        assert not task.done()

        socket.incoming.put_nowait(encode_control("timer_alert", label="Tea"))
        await _wait_until(lambda: audio.enqueued and client._timer_playing)
        socket.incoming.put_nowait(encode_control("clear_output"))
        await _wait_until(lambda: audio.clear_count == 2 and not client._timer_playing)
        assert not task.done()

        audio.mic_queue.put_nowait((wake_pcm, 1.0))
        prob, rms = await asyncio.wait_for(task, 1)
        assert prob == 0.9
        assert rms > 0
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_satellite_cooldown_clear_output_stops_drain_without_value_error():
    audio = _DrainingAudio()
    detector = _FakeDetector(b"")
    socket = _QueueSocket()
    client = SatelliteClient(Settings(wake_word_cooldown_s=0.0))
    task = asyncio.create_task(client._cooldown(socket, audio, detector))
    try:
        await asyncio.wait_for(audio.pending_checked.wait(), 1)
        assert not task.done()
        socket.incoming.put_nowait(encode_control("clear_output"))
        assert await asyncio.wait_for(task, 0.2) is None
        assert audio.clear_count == 1
        assert audio.pending is False
        assert detector.reset_count == 1
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_satellite_cooldown_discards_late_downlink_audio_without_disconnect():
    audio = _DrainingAudio()
    socket = _QueueSocket()
    client = SatelliteClient(Settings(wake_word_cooldown_s=0))
    cooldown = asyncio.create_task(client._cooldown(socket, audio, _FakeDetector(b"")))
    try:
        await asyncio.wait_for(audio.pending_checked.wait(), 1)
        socket.incoming.put_nowait(pack_audio(AUDIO_DOWN, b"\x00\x00"))
        socket.incoming.put_nowait(encode_control("clear_output"))
        assert await asyncio.wait_for(cooldown, 1) is None
        assert not audio.enqueued
        assert audio.clear_count == 1
    finally:
        cooldown.cancel()
        await asyncio.gather(cooldown, return_exceptions=True)


@pytest.mark.parametrize("frame", [b"", bytes([AUDIO_DOWN, 0]), b"\xff\x00\x00"])
def test_satellite_idle_rejects_malformed_or_unknown_binary_frames(frame):
    with pytest.raises(ValueError):
        SatelliteClient(Settings())._idle_frame(frame, _SatelliteAudio(), _FakeDetector(b""))


@pytest.mark.parametrize("during_transfer", [False, True])
async def test_satellite_ota_clear_output_silences_playback_and_aborts(tmp_path, monkeypatch, during_transfer):
    socket = _QueueSocket()
    audio = _SatelliteAudio()
    slots = Mock()
    client = SatelliteClient(_settings(tmp_path), ota_slot_manager=slots)
    client._timer_playing = True
    offer = {"version": "99.0.0", "filename": "sample.whl", "size": 2, "sha256": "0" * 64}
    verify = Mock(return_value=SimpleNamespace(**offer))
    monkeypatch.setattr(satellite_client, "verify_ota_manifest", verify)
    if during_transfer:
        socket.incoming.put_nowait(encode_control("ota_begin", size=2, manifest_b64="e30=", sig_b64="fixture"))
        socket.incoming.put_nowait(pack_ota_chunk(b"x"))
    socket.incoming.put_nowait(encode_control("clear_output"))
    assert await client._receive_ota(socket, offer, audio=audio) is False
    assert audio.clear_count == 1
    assert not client._timer_playing and not client.ota_busy
    assert socket.incoming.empty()
    assert verify.call_count == int(during_transfer)
    slots.stage_and_activate.assert_not_called()


async def test_esphome_finish_response_reserves_space_for_boundary(monkeypatch):
    bridge = esphome_bridge.EsphomeAudioBridge(Mock(), Mock())
    bridge.enqueue_output(bytes(200_000))
    task = bridge._output_task
    assert task is not None
    try:
        assert len(bridge._outbound) == esphome_bridge._MAX_OUTPUT_CHUNKS - 1
        bridge.finish_response()
        assert bridge._outbound[-1] is None
        resample = Mock(side_effect=AssertionError("Full queue must not resample input."))
        monkeypatch.setattr(esphome_bridge, "resample_pcm16", resample)
        for _ in range(3):
            bridge.enqueue_output(b"\x00\x00" * 4)
            bridge.finish_response()
        assert len(bridge._outbound) == esphome_bridge._MAX_OUTPUT_CHUNKS
        assert bridge._outbound.count(None) == 1
        resample.assert_not_called()
    finally:
        bridge.clear_output()
        await asyncio.gather(task, return_exceptions=True)


# ---------------------------------------------------------------------------
# Bug #2 + Quick Win #1: Stateful soxr resampling
# ---------------------------------------------------------------------------


def test_resample_pcm16_uses_soxr_and_suppresses_out_of_band_aliasing(monkeypatch):
    calls = []
    real_resample = soxr.resample

    def spy(samples, src_rate, dst_rate, **kwargs):
        calls.append((len(samples), src_rate, dst_rate, kwargs))
        return real_resample(samples, src_rate, dst_rate, **kwargs)

    monkeypatch.setattr(audio.soxr, "resample", spy)
    passthrough = b"\x01\x00" * 100
    assert resample_pcm16(passthrough, 16_000, 16_000) == passthrough
    assert calls == []

    t = np.arange(4800) / 48_000
    high_tone = np.rint(16_000 * np.sin(2 * np.pi * 12_000 * t)).astype("<i2").tobytes()
    high_out = resample_pcm16(high_tone, 48_000, 16_000)
    assert len(calls) == 1
    assert calls[0][1:3] == (48_000, 16_000)
    assert calls[0][3] == {"quality": "HQ"}
    high_samples = np.frombuffer(high_out, dtype="<i2").astype(np.float64)
    assert len(high_samples) == 1600
    interior_high = high_samples[100:-100]
    assert np.sqrt(np.mean(interior_high ** 2)) < 100.0

    low_tone = np.rint(16_000 * np.sin(2 * np.pi * 1_000 * t)).astype("<i2").tobytes()
    low_samples = np.frombuffer(resample_pcm16(low_tone, 48_000, 16_000), dtype="<i2").astype(np.float64)
    interior_low = low_samples[100:-100]
    assert np.sqrt(np.mean(interior_low ** 2)) > 0.7 * 16_000 / np.sqrt(2)


@pytest.mark.parametrize(("src_rate", "dst_rate"), [(48_000, 16_000), (24_000, 48_000)])
def test_streaming_resampler_preserves_continuity_across_chunk_boundaries(src_rate, dst_rate):
    frame_count = int(src_rate * 0.25)
    t = np.arange(frame_count) / src_rate
    pcm = np.rint(14_000 * np.sin(2 * np.pi * 440 * t)).astype("<i2").tobytes()
    expected = resample_pcm16(pcm, src_rate, dst_rate)
    chunk_samples = [37, 401, 128, 999, 256, 64, 3000, 512]

    resampler = StreamingResampler(src_rate, dst_rate)
    pieces = []
    offset = 0
    index = 0
    while offset < len(pcm):
        size = chunk_samples[index % len(chunk_samples)] * 2
        pieces.append(resampler.process(pcm[offset:offset + size]))
        offset += size
        index += 1
    pieces.append(resampler.finish())
    streamed = b"".join(pieces)

    streamed_samples = np.frombuffer(streamed, dtype="<i2")
    expected_samples = np.frombuffer(expected, dtype="<i2")
    assert len(streamed_samples) == len(expected_samples)
    np.testing.assert_allclose(streamed_samples, expected_samples, atol=2)


def test_streaming_resampler_identity_passthrough_and_empty_chunks():
    resampler = StreamingResampler(16_000, 16_000)
    for chunk in (b"", b"\x01\x00\x02\x00", b"\xff\x7f", b"\x00\x00"):
        assert resampler.process(chunk) == chunk
    assert resampler.finish() == b""
    resampler.reset()


@pytest.mark.parametrize("dst_rate", [16_000, 48_000])
def test_resamplers_reject_odd_pcm_before_passthrough_or_resampling(dst_rate):
    with pytest.raises(ValueError, match="whole samples"):
        resample_pcm16(b"\x00", 16_000, dst_rate)
    with pytest.raises(ValueError, match="whole samples"):
        StreamingResampler(16_000, dst_rate).process(b"\x00")


async def test_loopback_finishes_playback_before_checking_pending(monkeypatch):
    engine = SimpleNamespace(enqueue_output=Mock(), finish_response=Mock(), output_pending=Mock(return_value=False))
    calls = Mock()
    calls.attach_mock(engine.enqueue_output, "enqueue")
    calls.attach_mock(engine.finish_response, "finish")
    calls.attach_mock(engine.output_pending, "pending")

    class FakeEngine:
        def __init__(self, *_args):
            pass

        async def __aenter__(self):
            return engine

        async def __aexit__(self, *_args):
            pass

    async def collect(_engine, _seconds):
        return bytes(3200)

    monkeypatch.setattr(audio, "AudioEngine", FakeEngine)
    monkeypatch.setattr(audio, "collect_pcm", collect)
    await audio.run_loopback_test(0.1)
    assert [call[0] for call in calls.mock_calls] == ["enqueue", "finish", "pending"]


def test_audio_engine_clear_output_resets_streaming_speaker_resampler(monkeypatch):
    engine = AudioEngine()
    engine._speaker = SimpleNamespace(samplerate=48_000, channels=1)
    resampler = StreamingResampler(PLAY_RATE, 48_000)
    resets = []
    original_reset = resampler.reset

    def counting_reset():
        resets.append(True)
        original_reset()

    monkeypatch.setattr(resampler, "reset", counting_reset)
    engine._speaker_resampler = resampler
    engine.enqueue_output(np.full(24_000, 1_000, dtype="<i2").tobytes())
    assert engine._playback
    engine.clear_output()
    assert resets == [True]
    assert not engine.output_pending()
    assert engine._playback_bytes == 0


# ---------------------------------------------------------------------------
# Bug #3: Cached satellite registry off the audio path
# ---------------------------------------------------------------------------


async def test_registry_refresh_async_runs_off_loop_and_updates_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "satellites.json"
    registry = SatelliteRegistry(path)
    token = registry.provision("living_room")
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    main_thread = threading.get_ident()
    load_threads = []
    original_load = registry._load

    def observed_load(*, force_read=False):
        load_threads.append(threading.get_ident())
        return original_load(force_read=force_read)

    monkeypatch.setattr(registry, "_load", observed_load)
    registry._snapshot = {}
    registry._snapshot_ts = float("-inf")
    await registry.refresh_async()

    assert load_threads and main_thread not in load_threads
    assert registry.is_digest_valid_cached("living_room", digest) is True
    assert registry.authenticate_cached(token) == "living_room"


async def test_registry_cached_hot_path_never_calls_path_stat(tmp_path, monkeypatch):
    hub = VoiceHubServer(_settings(tmp_path))
    token = hub.registry.provision("living_room")
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    satellite = _Satellite("living_room", SimpleNamespace(), digest)

    def fail_stat(*args, **kwargs):
        raise AssertionError("Path.stat must not run per audio frame")

    monkeypatch.setattr(Path, "stat", fail_stat)
    try:
        assert hub.registry.is_digest_valid_cached("living_room", digest) is True
        assert hub.registry.is_digest_valid_cached("living_room", "f" * 64) is False
        assert hub.registry.authenticate_cached(token) == "living_room"
        assert hub._verify_link(satellite) is True
        assert satellite.detached is False
        assert not satellite.revoked.is_set()
    finally:
        await hub.timers.aclose()


async def test_registry_cached_checks_fail_closed_when_stale(tmp_path, monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(
        satellite_protocol, "time", SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    registry = SatelliteRegistry(tmp_path / "satellites.json")
    token = registry.provision("living_room")
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    assert registry.is_digest_valid_cached("living_room", digest, max_age_s=5.0) is True
    assert registry.authenticate_cached(token) == "living_room"

    clock["now"] = 105.0
    assert registry.is_digest_valid_cached("living_room", digest, max_age_s=5.0) is True
    clock["now"] = 105.001
    assert registry.is_digest_valid_cached("living_room", digest, max_age_s=5.0) is False
    assert registry.authenticate_cached(token) is None

    clock["now"] = 100.0
    hub = VoiceHubServer(_settings(tmp_path))
    hub_token = hub.registry.provision("living_room")
    hub_digest = hashlib.sha256(hub_token.encode("utf-8")).hexdigest()
    satellite = _Satellite("living_room", SimpleNamespace(), hub_digest)
    hub._satellites["living_room"] = satellite
    try:
        clock["now"] = 106.0
        assert hub._verify_link(satellite) is False
        assert satellite.detached is True
        assert satellite.revoked.is_set()
    finally:
        await hub.timers.aclose()


async def test_registry_refresh_parse_error_immediately_invalidates_snapshot(tmp_path, monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(
        satellite_protocol, "time", SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    path = tmp_path / "satellites.json"
    registry = SatelliteRegistry(path)
    token = registry.provision("living_room")
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid satellite registry"):
        await registry.refresh_async()
    assert registry.is_digest_valid_cached("living_room", digest) is False
    assert registry.authenticate_cached(token) is None
    assert registry._snapshot is None


async def test_registry_refresh_reads_even_when_metadata_is_unchanged(tmp_path, monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(
        satellite_protocol, "time", SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    registry = SatelliteRegistry(tmp_path / "satellites.json")
    token = registry.provision("living_room")
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    assert registry.authenticate(token) == "living_room"  # Populate the synchronous cache.
    assert registry.is_digest_valid_cached("living_room", digest)

    read_text = Path.read_text

    def unreadable(path, *args, **kwargs):
        if path == registry.path:
            raise PermissionError("simulated registry read failure")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable)
    assert registry.authenticate(token) == "living_room"
    with pytest.raises(OSError, match="simulated registry read failure"):
        await registry.refresh_async()
    assert registry.is_digest_valid_cached("living_room", digest) is False
    assert registry.authenticate_cached(token) is None


async def test_slow_registry_refresh_never_renews_snapshot_at_completion(tmp_path, monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(satellite_protocol, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    registry = SatelliteRegistry(tmp_path / "satellites.json")
    token = registry.provision("office")
    digest = hashlib.sha256(token.encode()).hexdigest()

    async def slow_load(load, **kwargs):
        snapshot = load(**kwargs)
        clock["now"] += 6.0
        return snapshot

    monkeypatch.setattr(satellite_protocol, "asyncio", SimpleNamespace(to_thread=slow_load))
    await registry.refresh_async()
    assert registry._snapshot_ts == 100.0
    assert not registry.is_digest_valid_cached("office", digest)


@pytest.mark.parametrize("old_error", [False, True])
async def test_registry_ignores_superseded_refresh_even_with_same_clock_tick(tmp_path, monkeypatch, old_error):
    monkeypatch.setattr(satellite_protocol, "time", SimpleNamespace(monotonic=lambda: 100.0))
    registry = SatelliteRegistry(tmp_path / "satellites.json")
    loads = asyncio.Queue()

    async def delayed_load(load, **kwargs):
        result = asyncio.get_running_loop().create_future()
        loads.put_nowait(result)
        return await result

    monkeypatch.setattr(satellite_protocol, "asyncio", SimpleNamespace(to_thread=delayed_load))
    old_refresh = asyncio.create_task(registry.refresh_async())
    old = await loads.get()
    new_refresh = asyncio.create_task(registry.refresh_async())
    new = await loads.get()
    new.set_result({"office": {"token_sha256": "2" * 64}})
    await new_refresh
    if old_error:
        old.set_exception(ValueError("Invalid registry fixture."))
        with pytest.raises(ValueError):
            await old_refresh
    else:
        old.set_result({"office": {"token_sha256": "1" * 64}})
        await old_refresh
    assert registry.is_digest_valid_cached("office", "2" * 64)
    assert not registry.is_digest_valid_cached("office", "1" * 64)


async def test_registry_refresh_timeout_revokes_links(tmp_path, monkeypatch):
    hub = VoiceHubServer(_settings(tmp_path))
    token = hub.registry.provision("office")
    peer = _Satellite("office", SimpleNamespace(), hashlib.sha256(token.encode()).hexdigest())
    hub._satellites[peer.room] = peer

    async def hang():
        await asyncio.Future()

    monkeypatch.setattr(hub.registry, "refresh_async", hang)
    monkeypatch.setattr(hub_server, "_AUTH_RECHECK_S", 0.01)
    monkeypatch.setattr(hub_server, "_REGISTRY_REFRESH_TIMEOUT_S", 0.01)
    refresh = asyncio.create_task(hub._refresh_registry())
    try:
        await asyncio.wait_for(peer.revoked.wait(), 1)
        assert hub.registry.authenticate_cached(token) is None
    finally:
        await hub._stop_registry_refresh(refresh)


# ---------------------------------------------------------------------------
# Bug #4: Outbound audio backpressure accounting and telemetry
# ---------------------------------------------------------------------------


def test_remote_audio_bridge_counts_drops_and_rate_limits_warning(monkeypatch, caplog):
    now = 100.0
    monkeypatch.setattr(hub_server, "time", SimpleNamespace(monotonic=lambda: now))
    queue = asyncio.Queue(maxsize=4)
    bridge = RemoteAudioBridge(queue)
    pcm = b"\x01\x00" * (MAX_AUDIO_PCM // 2 * 5)

    with caplog.at_level(logging.WARNING, logger="ha_voice.hub_server"):
        bridge.enqueue_output(pcm)
        assert queue.qsize() == 2
        assert bridge.dropped_output_chunks == 3
        assert bridge.dropped_output_bytes == 3 * MAX_AUDIO_PCM
        warning = "Hub output queue congested; dropping satellite audio."
        assert caplog.messages.count(warning) == 1

        bridge.enqueue_output(pcm)
        assert bridge.dropped_output_chunks == 8
        assert bridge.dropped_output_bytes == 8 * MAX_AUDIO_PCM
        assert caplog.messages.count(warning) == 1

        bridge.finish_response()
        bridge.enqueue_output(pcm)
        assert bridge.dropped_output_chunks == 13
        assert bridge.dropped_output_bytes == 13 * MAX_AUDIO_PCM
        assert caplog.messages.count(warning) == 2


async def test_hub_session_emits_hub_output_dropped_telemetry(tmp_path, monkeypatch):
    events = []

    class RecordingTelemetry:
        enabled = False

        def emit(self, event, **fields):
            events.append((event, fields))

    hub = VoiceHubServer(_settings(tmp_path), telemetry=RecordingTelemetry())
    hub.ha = SimpleNamespace()
    hub.google = SimpleNamespace()
    await hub.alarm_guard._update("disarmed", connected=True)
    satellite = _Satellite("living_room", SimpleNamespace(), "0" * 64)
    bridge = RemoteAudioBridge(asyncio.Queue(maxsize=4))
    satellite.bridge = bridge
    pcm = b"\x00\x00" * (MAX_AUDIO_PCM // 2 * 5)

    async def fake_run_session(self, *, audio=None, ignore_voice_before_ts=0.0):
        audio.enqueue_output(pcm)
        return True

    monkeypatch.setattr(LiveClient, "run_session", fake_run_session)
    monkeypatch.setattr(hub, "_verify_link", lambda _satellite: True)
    try:
        await hub._run_session(satellite, bridge)
    finally:
        await hub.timers.aclose()

    dropped = [fields for event, fields in events if event == "hub_output_dropped"]
    assert dropped == [{
        "room": "living_room",
        "dropped_chunks": 3,
        "dropped_bytes": 3 * MAX_AUDIO_PCM,
    }]
    assert any(event == "hub_session_started" for event, _ in events)
    assert any(event == "hub_session_ended" for event, _ in events)


# ---------------------------------------------------------------------------
# Bug #5: Secrets excluded from Settings serialization
# ---------------------------------------------------------------------------


def test_settings_secrets_are_excluded_from_repr_str_and_model_dumps(tmp_path):
    gemini_secret = "SYNTHETIC_GEMINI_SECRET_CANARY_9F3A"
    ha_secret = "SYNTHETIC_HA_SECRET_CANARY_7C2B"
    satellite_secret = "SYNTHETIC_SATELLITE_SECRET_CANARY_4D1E"
    settings = _settings(
        tmp_path,
        gemini_api_key=gemini_secret,
        ha_token=ha_secret,
        satellite_token=satellite_secret,
    )
    assert settings.gemini_api_key == gemini_secret
    assert settings.ha_token == ha_secret
    assert settings.satellite_token == satellite_secret

    surfaces = {
        "repr": repr(settings),
        "str": str(settings),
        "model_dump": repr(settings.model_dump()),
        "model_dump_json": settings.model_dump_json(),
    }
    for surface, output in surfaces.items():
        for secret in (gemini_secret, ha_secret, satellite_secret):
            assert secret not in output, surface
    dumped = settings.model_dump()
    dumped_json = json.loads(settings.model_dump_json())
    for field in ("gemini_api_key", "ha_token", "satellite_token"):
        assert field not in dumped
        assert field not in dumped_json


# ---------------------------------------------------------------------------
# Bug #7: Dynamic rooms from house_config and removed completion surface
# ---------------------------------------------------------------------------


def test_custom_house_room_is_accepted_by_policy_and_registry(tmp_path):
    house_path = _write_house_config(tmp_path / "house_config.json")
    settings = _settings(
        tmp_path,
        house_config_path=house_path,
        default_room=" STUDY ",
        satellites_path=tmp_path / "satellites.json",
    )
    house = settings.house_config
    assert settings.default_room == "study"
    assert "study" not in KNOWN_ROOMS
    assert "study" in house.rooms
    assert normalize_room(" STUDY ", known_rooms=house.rooms) == "study"
    with pytest.raises(UnknownRoomError):
        normalize_room("study")
    assert normalize_room("office", known_rooms=house.rooms) == "office"
    assert tools_for_room("study", house=house) == tools_for_room("living_room")
    assert tools_for_room("study", house=house).isdisjoint(OFFICE_ONLY_TOOLS)

    registry = SatelliteRegistry(settings.satellites_path, known_rooms=house.rooms)
    token = registry.provision(" STUDY ")
    assert registry.authenticate(token) == "study"
    raw = json.loads(settings.satellites_path.read_text(encoding="utf-8"))
    assert set(raw) == {"study"}

    hub = VoiceHubServer(settings)
    assert "study" in hub._known_rooms
    hub_token = hub.registry.provision("study")
    assert hub.registry.authenticate(hub_token) == "study"


@pytest.mark.parametrize("room", ["Study", "living room", "study-1", "", "x" * 65])
def test_house_config_rejects_invalid_custom_room_keys(room):
    with pytest.raises(ValidationError):
        HouseConfig(room_device_hints={room: "light.living_room"})


def test_completion_callback_surface_is_removed():
    assert not hasattr(HomeAssistantClient, "send_completion_callback")
    assert "ha_completion_notify_service" not in Settings.model_fields
    assert "quiet_hours_start" not in Settings.model_fields
    assert "quiet_hours_end" not in Settings.model_fields
    assert "room_speakers" not in HouseConfig.model_fields
    assert not hasattr(HouseConfig(), "room_speakers")
    assert not hasattr(ha_client, "is_quiet_hour")
    assert not hasattr(safety, "check_completion_speaker")
    assert not hasattr(safety, "COMPLETION_TTS_PATH")
    assert not hasattr(safety, "COMPLETION_TTS_ENTITY")


# ---------------------------------------------------------------------------
# Quick Win #3: systemd credentials and non-TTY provisioning guard
# ---------------------------------------------------------------------------


def _write_test_credential(tmp_path: Path, content: bytes) -> Path:
    credentials = tmp_path / "credentials"
    credentials.mkdir()
    path = credentials / "satellite_token"
    path.write_bytes(content)
    path.chmod(0o600)
    return path


def test_satellite_token_loads_from_systemd_credentials_directory(tmp_path, monkeypatch):
    path = _write_test_credential(tmp_path, b"credential-token-value_123\r\n")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(path.parent))
    monkeypatch.delenv("SATELLITE_TOKEN", raising=False)

    settings = _settings(tmp_path)
    assert "satellite_token" not in settings.model_fields_set
    assert settings.resolve_satellite_token() == "credential-token-value_123"
    assert Settings(satellite_token="explicit-token").resolve_satellite_token() == "explicit-token"


@pytest.mark.parametrize("content", [b"", b"x" * 131, b"\xff\xfe\n"])
def test_satellite_token_rejects_invalid_credentials(tmp_path, monkeypatch, content):
    path = _write_test_credential(tmp_path, content)
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(path.parent))
    monkeypatch.delenv("SATELLITE_TOKEN", raising=False)
    assert _settings(tmp_path).resolve_satellite_token() == ""


def test_satellite_token_rejects_relative_credentials_directory(tmp_path, monkeypatch):
    path = _write_test_credential(tmp_path, b"synthetic-token\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", path.parent.name)
    monkeypatch.delenv("SATELLITE_TOKEN", raising=False)
    assert _settings(tmp_path).resolve_satellite_token() == ""


@pytest.mark.parametrize("link_directory", [False, True])
def test_satellite_token_rejects_symlink(tmp_path, monkeypatch, link_directory):
    path = _write_test_credential(tmp_path, b"synthetic-token\n")
    link = tmp_path / "credentials-link" if link_directory else tmp_path / "satellite_token"
    try:
        link.symlink_to(path.parent if link_directory else path, target_is_directory=link_directory)
    except OSError:
        pytest.skip("Creating symlinks is not available.")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(link if link_directory else link.parent))
    monkeypatch.delenv("SATELLITE_TOKEN", raising=False)
    assert _settings(tmp_path).resolve_satellite_token() == ""


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_satellite_token_rejects_file_readable_by_others(tmp_path, monkeypatch):
    path = _write_test_credential(tmp_path, b"synthetic-token\n")
    path.chmod(0o604)
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(path.parent))
    monkeypatch.delenv("SATELLITE_TOKEN", raising=False)
    assert _settings(tmp_path).resolve_satellite_token() == ""


@pytest.mark.parametrize(("mode", "uid", "accepted"), [
    (stat.S_IFREG | 0o600, 1000, True),
    (stat.S_IFREG | 0o440, 0, True),
    (stat.S_IFREG | 0o620, 1000, False),
    (stat.S_IFREG | 0o604, 1000, False),
    (stat.S_IFREG | 0o600, 2000, False),
    (stat.S_IFIFO | 0o600, 1000, False),
])
def test_posix_credential_uses_safe_descriptor_relative_open(tmp_path, monkeypatch, mode, uid, accepted):
    settings = _settings(tmp_path)
    directory = tmp_path / "credentials"
    posix = SimpleNamespace(
        name="posix", environ={"CREDENTIALS_DIRECTORY": str(directory)},
        O_RDONLY=0, O_NOFOLLOW=1, O_NONBLOCK=2, O_CLOEXEC=4, O_DIRECTORY=8,
        open=Mock(side_effect=[10, 11]), fstat=Mock(return_value=SimpleNamespace(st_mode=mode, st_uid=uid)),
        geteuid=Mock(return_value=1000),
        read=Mock(return_value=b"synthetic-token\n"), close=Mock(),
    )
    monkeypatch.setattr(config, "os", posix)
    assert settings.resolve_satellite_token() == ("synthetic-token" if accepted else "")
    assert posix.open.call_args_list[0].args == (directory, 15)
    posix.open.assert_called_with("satellite_token", 7, dir_fd=10)
    posix.fstat.assert_called_once_with(11)
    if accepted:
        posix.read.assert_called_once_with(11, 131)
    else:
        posix.read.assert_not_called()
    assert [call.args[0] for call in posix.close.call_args_list] == [11, 10]


def test_satellite_token_missing_credential_returns_empty(tmp_path, monkeypatch):
    credentials = tmp_path / "credentials"
    credentials.mkdir()
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(credentials))
    monkeypatch.delenv("SATELLITE_TOKEN", raising=False)
    assert _settings(tmp_path).resolve_satellite_token() == ""


async def test_satellite_client_uses_credential_token_without_environment_variable(
    tmp_path, monkeypatch,
):
    path = _write_test_credential(tmp_path, b"credential-token-value_123\n")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(path.parent))
    monkeypatch.delenv("SATELLITE_TOKEN", raising=False)
    settings = _settings(tmp_path, satellite_hub_url="http://voice-hub.example.test:8765")
    with pytest.raises(ValueError, match="Use a wss:// hub URL"):
        await SatelliteClient(settings).run()


def test_cli_satellite_uses_systemd_credential_without_environment_variable(
    tmp_path, monkeypatch, capsys,
):
    path = _write_test_credential(tmp_path, b"credential-token-value_123\n")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(path.parent))
    monkeypatch.delenv("SATELLITE_TOKEN", raising=False)
    import sys
    monkeypatch.setattr(sys, "argv", [
        "ha-voice", "--satellite", "--hub-url", "http://voice-hub.example.test:8765",
    ])
    assert cli.main() == 1
    assert "Operation failed (ValueError)" in capsys.readouterr().out


class _Pipe:
    def __init__(self, *, tty: bool):
        self.tty = tty
        self.text = ""

    def isatty(self):
        return self.tty

    def write(self, text):
        self.text += text

    def flush(self):
        pass


async def test_provision_satellite_refuses_non_tty_stdout_without_explicit_flag(
    tmp_path, monkeypatch,
):
    stdout, stderr = _Pipe(tty=False), _Pipe(tty=False)
    monkeypatch.setattr(cli.sys, "stdout", stdout)
    monkeypatch.setattr(cli.sys, "stderr", stderr)
    monkeypatch.setattr(
        cli, "SatelliteRegistry", Mock(side_effect=AssertionError("must not provision")),
    )
    args = SimpleNamespace(
        init_hub_tls=False, provision_satellite="office", allow_non_tty_token=False,
    )
    assert await cli._run(args, _settings(tmp_path)) == 1
    assert stdout.text == ""
    assert "Refusing to print a satellite token to non-TTY stdout." in stderr.text
    assert "--allow-non-tty-token" in stderr.text


async def test_provision_satellite_allows_tty_stdout_without_explicit_flag(tmp_path, monkeypatch):
    stdout, stderr = _Pipe(tty=True), _Pipe(tty=True)
    monkeypatch.setattr(cli.sys, "stdout", stdout)
    monkeypatch.setattr(cli.sys, "stderr", stderr)
    calls = {}

    class FakeRegistry:
        def __init__(self, path, *, known_rooms):
            calls["path"] = path
            calls["known_rooms"] = known_rooms

        def provision(self, room):
            calls["room"] = room
            return "SYNTHETIC_TOKEN_CANARY"

    monkeypatch.setattr(cli, "SatelliteRegistry", FakeRegistry)
    args = SimpleNamespace(
        init_hub_tls=False, provision_satellite="OFFICE", allow_non_tty_token=False,
    )
    assert await cli._run(args, _settings(tmp_path)) == 0
    assert calls["room"] == "office"
    assert calls["path"].name == "satellites.json"
    assert "SYNTHETIC_TOKEN_CANARY" in stdout.text
    assert stderr.text == ""


# ---------------------------------------------------------------------------
# Quick Win #5: Conservative unavailable/unknown state and bounded attributes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("state", "expected_state", "unconfirmed"), [
    ("unavailable", "unavailable", True),
    ("unknown", "unknown", True),
    (" UNAVAILABLE ", " UNAVAILABLE ", True),
    ("bad\nstate", "unknown", True),
    ("", "unknown", True),
    ("   ", "unknown", True),
    ("s" * 121, "unknown", True),
    ("playing", "playing", False),
    ("on", "on", False),
])
async def test_get_state_marks_unavailable_and_unknown_states_unconfirmed(
    tmp_path, state, expected_state, unconfirmed,
):
    settings = _settings(tmp_path, ha_url="http://ha.test", ha_token="test-token", ha_dry_run=False)

    def route(request):
        return httpx.Response(200, json={"state": state, "attributes": {}})

    async with HomeAssistantClient(settings, transport=httpx.MockTransport(route)) as ha:
        result = await ha.get_state("media_player.living_room")
    assert result["state"] == expected_state
    if unconfirmed:
        assert result["availability"] == "unconfirmed"
        assert result["note"] == UNAVAILABLE_NOTE
    else:
        assert "availability" not in result
        assert "note" not in result


async def test_dry_run_unknown_alarm_state_is_marked_unconfirmed_in_summary(tmp_path):
    async with HomeAssistantClient(_settings(tmp_path, ha_dry_run=True)) as ha:
        state = await ha.get_state("alarm_control_panel.home_alarm")
        assert state["state"] == "unknown"
        assert state["availability"] == "unconfirmed"
        assert state["note"] == UNAVAILABLE_NOTE
        assert state["attributes"] == {}
        summary = await ha.get_home_summary()
    entry = summary["entities"]["alarm_control_panel.home_alarm"]
    assert entry["state"] == "unknown"
    assert entry["availability"] == "unconfirmed"
    assert entry["note"] == UNAVAILABLE_NOTE


async def test_get_state_sanitizes_and_strictly_bounds_string_attributes(tmp_path):
    settings = _settings(tmp_path, ha_url="http://ha.test", ha_token="test-token", ha_dry_run=False)
    attributes = {
        "friendly_name": "F" * 200,
        "media_title": "M" * 120,
        "message": "bad\nmessage",
        "hvac_action": "h" * 121,
        "temperature_unit": "°C",
        "unit_of_measurement": "u" * 120,
        "start_time": "2026-01-01T00:00:00Z",
        "end_time": "bad\tvalue",
        "source_list": ["A" * 100, "B" * 101, "bad\nentry", 7, "C" * 120, "   ", "Sample source"],
        "volume_level": 0.25,
        "entity_picture": "/private-token",
    }

    def route(request):
        return httpx.Response(200, json={"state": "playing", "attributes": attributes})

    async with HomeAssistantClient(settings, transport=httpx.MockTransport(route)) as ha:
        result = await ha.get_state("media_player.living_room")
    safe = result["attributes"]
    assert "friendly_name" not in safe
    assert safe["media_title"] == "M" * 120
    assert "message" not in safe
    assert "hvac_action" not in safe
    assert safe["temperature_unit"] == "°C"
    assert safe["unit_of_measurement"] == "u" * 120
    assert safe["start_time"] == "2026-01-01T00:00:00Z"
    assert "end_time" not in safe
    assert safe["source_list"] == ["A" * 100, "Sample source"]
    assert safe["volume_level"] == 0.25
    assert "entity_picture" not in safe
    for value in safe.values():
        if isinstance(value, str):
            assert 0 < len(value) <= 120 and value.isprintable()
        elif isinstance(value, list):
            for item in value:
                assert isinstance(item, str) and 0 < len(item) <= 100 and item.isprintable()


async def test_get_state_rejects_non_finite_floats_and_blank_text(tmp_path):
    settings = _settings(tmp_path, ha_url="http://ha.test", ha_dry_run=False)
    payload = json.dumps({"state": " \t", "attributes": {
        "temperature": float("nan"), "humidity": float("inf"), "volume_level": float("-inf"),
        "message": "   ", "media_title": "   ", "brightness": 50.5,
    }})
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=payload))
    async with HomeAssistantClient(settings, transport=transport) as ha:
        result = await ha.get_state("media_player.living_room")
    assert result["state"] == "unknown"
    assert result["availability"] == "unconfirmed"
    assert result["attributes"] == {"brightness": 50.5}
