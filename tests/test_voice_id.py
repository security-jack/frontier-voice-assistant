import asyncio
import hashlib
import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest
from google.genai import types

from ha_voice import live_client, voice_id
from ha_voice.alarm_guard import AlarmGuard
from ha_voice.config import Settings
from ha_voice.live_client import LiveClient, _TurnLatency
from ha_voice.voice_id import ParallelVoiceVerifier, VoiceProfileStore, VoiceVerdict, ensure_model

GENUINE = np.array([1, 0, 0], dtype=np.float32)
IMPOSTOR = np.array([0, 1, 0], dtype=np.float32)


def _speech(seconds):
    return np.full(round(seconds * 16000), 2000, dtype="<i2").tobytes()


@pytest.fixture
def enrolled(tmp_path):
    store = VoiceProfileStore(tmp_path / "voiceprints.json", "testing.onnx")
    store.enroll("Alex", [GENUINE])
    return store


def test_enrollment_roundtrip_normalization_and_cosine(tmp_path):
    path = tmp_path / "data" / "voiceprints.json"
    store = VoiceProfileStore(path, "testing.onnx")
    assert not store.enrolled
    consistency = store.enroll("Alex", [GENUINE * 3, np.array([1, 0.1, 0])])
    assert consistency > 0.99
    data = json.loads(path.read_text())
    profile = data["speakers"]["Alex"]
    assert profile["created_at"] and data["model_name"] == "testing.onnx"
    assert np.allclose(np.linalg.norm(profile["embeddings"], axis=1), 1)
    assert np.isclose(np.linalg.norm(profile["centroid"]), 1)
    reloaded = VoiceProfileStore(path, "testing.onnx")
    assert reloaded.enrolled and reloaded.match(GENUINE)[0] == "Alex"
    assert reloaded.match(GENUINE)[1] > 0.99
    assert reloaded.match(IMPOSTOR)[1] < 0.58
    with pytest.raises(ValueError, match="different"):
        VoiceProfileStore(path, "another.onnx")


def test_append_enrollment_preserves_samples_and_keeps_newest_16(tmp_path):
    path = tmp_path / "voiceprints.json"
    store = VoiceProfileStore(path, "testing.onnx")
    angles = np.linspace(0, 1, 20, dtype=np.float32)
    samples = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    def saved_samples():
        return json.loads(path.read_text(encoding="utf-8"))["speakers"]["Alex"]["embeddings"]

    store.enroll("Alex", list(samples[:4]), append=True)
    first_batch = saved_samples()
    store.enroll("Alex", list(samples[4:8]), append=True)
    assert store.sample_count("Alex") == 8
    assert saved_samples()[:4] == first_batch
    store.enroll("Alex", list(samples[8:]), append=True)
    assert VoiceProfileStore(path, "testing.onnx").sample_count("Alex") == 16
    np.testing.assert_allclose(saved_samples(), samples[-16:], atol=1e-6)

    with pytest.raises(ValueError, match="dimensions"):
        store.enroll("Alex", [GENUINE], append=True)
    np.testing.assert_allclose(saved_samples(), samples[-16:], atol=1e-6)
    store.enroll("Alex", list(samples[:4]))
    assert store.sample_count("Alex") == 4
    np.testing.assert_allclose(saved_samples(), samples[:4], atol=1e-6)


def test_multidistance_match_uses_top_two_and_keeps_small_profiles_centroid_only(tmp_path):
    path = tmp_path / "voiceprints.json"
    store = VoiceProfileStore(path, "testing.onnx")
    near = np.array([0.6, -0.8, 0], dtype=np.float32)
    far = IMPOSTOR
    unrelated = np.array([0, 0, 1], dtype=np.float32)
    threshold = Settings().voice_id_threshold

    store.enroll("Alex", [near, far])
    assert store.match(far)[1] == pytest.approx(0.3162278)
    store.enroll("Alex", [near, near, near, far])  # One high-scoring outlier is not enough here.
    assert store.match(far)[1] == pytest.approx(0.1)
    store.enroll("Alex", [near] * 4)
    assert store.enroll("Alex", [far] * 4, append=True) == pytest.approx(1.0)

    store = VoiceProfileStore(path, "testing.onnx")
    centroid = json.loads(path.read_text(encoding="utf-8"))["speakers"]["Alex"]["centroid"]
    name, score = store.match(far)
    assert name == "Alex" and np.dot(far, centroid) < threshold < score
    assert score == pytest.approx(1.0)
    assert store.match(near)[1] == pytest.approx(1.0)
    assert store.match(unrelated)[1] == pytest.approx(0.0)


async def test_model_download_streams_only_when_missing(tmp_path):
    path = tmp_path / "models" / "test.onnx"
    get = Mock(return_value=httpx.Response(200, content=b"fake model"))
    for _ in range(2):
        assert await ensure_model(path, "https://models.test/model", transport=httpx.MockTransport(get)) == path
    assert path.read_bytes() == b"fake model"
    get.assert_called_once()


async def test_model_validates_https_redirect_size_and_timeout(tmp_path, monkeypatch):
    path = tmp_path / "test.onnx"
    handler = Mock(return_value=httpx.Response(302, headers={"location": "http://models.test/binary"}))
    with pytest.raises(ValueError, match="HTTPS"):
        await ensure_model(path, "http://models.test/model", transport=httpx.MockTransport(handler))
    handler.assert_not_called()
    with pytest.raises(ValueError, match="HTTPS"):
        await ensure_model(path, "https://models.test/model", transport=httpx.MockTransport(handler))
    handler.assert_called_once()

    class OverLimit(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"x" * 65537

    monkeypatch.setattr(voice_id, "_MAX_MODEL_BYTES", 65536)
    with pytest.raises(ValueError, match="exceeded"):
        await ensure_model(path, "https://models.test/model", transport=httpx.MockTransport(
            lambda _: httpx.Response(200, stream=OverLimit()),
        ))
    assert not list(tmp_path.iterdir())

    async def stuck(_):
        await asyncio.Future()

    monkeypatch.setattr(voice_id, "_DOWNLOAD_TIMEOUT_S", 0.01)
    with pytest.raises(TimeoutError):
        await ensure_model(path, "https://models.test/model", transport=httpx.MockTransport(stuck))
    assert not path.exists()


async def test_model_hash_checks_cached_and_downloaded_files(tmp_path):
    path = tmp_path / "test.onnx"
    valid = b"official test model"
    digest = hashlib.sha256(valid).hexdigest()
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=valid))
    with pytest.raises(ValueError, match="Downloaded.*SHA-256"):
        await ensure_model(path, sha256="0" * 64, transport=transport)
    assert not list(tmp_path.iterdir())
    assert await ensure_model(path, sha256=digest, transport=transport) == path
    assert await ensure_model(path, sha256=digest.upper(), transport=transport) == path
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Cached.*SHA-256"):
        await ensure_model(path, sha256=digest, transport=transport)


async def test_already_scored_adds_no_wait_and_new_turn_has_no_verdict(enrolled):
    def extract(audio):
        assert audio == _speech(1.4)
        assert threading.current_thread() is not threading.main_thread()
        return GENUINE

    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(1.4))
        async with asyncio.timeout(2):
            while verifier.completed_verdict() is None:
                await asyncio.sleep(0.001)
        assert (await verifier.verify_for_action(timeout_s=0)).verified
        verifier.reset_turn()
        verifier.feed_pcm16(b"\0" * 64000)
        assert (await verifier.verify_for_action()).reason == "insufficient_audio"
    finally:
        verifier.close()


@pytest.mark.parametrize("timeout", [False, True])
async def test_inflight_scoring_waits_or_times_out_closed(enrolled, timeout):
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()

    def extract(audio):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(3)
        return GENUINE

    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(1.4))
        await asyncio.wait_for(entered.wait(), 2)
        waiter = asyncio.create_task(verifier.verify_for_action(timeout_s=0.02 if timeout else 2))
        await asyncio.sleep(0)
        assert not waiter.done()
        if not timeout:
            release.set()
        verdict = await waiter
        assert verdict.verified is not timeout
        assert verdict.reason == ("timeout" if timeout else "matched")
    finally:
        release.set()
        verifier.close()


async def test_short_utterance_fallback_scores_and_denies_impostor(enrolled):
    extract = Mock(return_value=IMPOSTOR)
    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(0.59))
        assert (await verifier.verify_for_action()).reason == "insufficient_audio"
        extract.assert_not_called()
        verifier.feed_pcm16(_speech(0.01))
        assert verifier.completed_verdict() is None
        verdict = await verifier.verify_for_action()
        extract.assert_called_once_with(_speech(0.6))
        assert not verdict.verified and verdict.reason == "no_match"
    finally:
        verifier.close()


async def test_new_speech_supersedes_earlier_speaker_and_closed_is_safe(enrolled):
    loop = asyncio.get_running_loop()
    replacement_started = asyncio.Event()
    release = threading.Event()
    second_speaker = np.full(16000, -230, dtype="<i2").tobytes()

    def extract(pcm):
        if pcm == _speech(1.4):
            return GENUINE
        assert pcm == second_speaker
        loop.call_soon_threadsafe(replacement_started.set)
        assert release.wait(2)
        return IMPOSTOR

    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(1.4))
        assert (await verifier.verify_for_action()).verified
        verifier.feed_pcm16(second_speaker[:8000])
        assert verifier.voiced_since_last_score_s == 0.25
        verifier.feed_pcm16(second_speaker[8000:])
        await asyncio.wait_for(replacement_started.wait(), 2)
        assert verifier.completed_verdict() is None
        assert (await verifier.verify_for_action(timeout_s=0.01)).reason == "timeout"
        release.set()
        verdict = await verifier.verify_for_action()
        assert not verdict.verified and verdict.reason == "no_match"
    finally:
        release.set()
        verifier.close()
    verifier.close()
    verifier.feed_pcm16(_speech(2))
    assert (await verifier.verify_for_action()).reason == "closed"


async def test_verdict_ages_out_until_recent_audio_is_scored(enrolled, monkeypatch):
    now = 100.0
    monkeypatch.setattr(voice_id, "time", SimpleNamespace(
        monotonic=lambda: now, perf_counter=time.perf_counter,
    ))
    verifier = ParallelVoiceVerifier(Settings(), enrolled, lambda _: GENUINE)
    try:
        verifier.feed_pcm16(_speech(1.4))
        assert (await verifier.verify_for_action()).verified
        assert verifier.verdict_timestamp == 100.0
        now = 110.0
        assert not (await verifier.verify_for_action()).verified
        assert verifier.completed_verdict().reason == "stale"
        verifier.feed_pcm16(_speech(1))
        assert (await verifier.verify_for_action()).verified
        assert verifier.verdict_timestamp == 110.0
    finally:
        verifier.close()


@pytest.mark.parametrize("duration", [0.4, 0.65])
async def test_action_rescores_short_speaker_switch(enrolled, duration):
    impostor = np.full(round(duration * 16000), -1200, dtype="<i2").tobytes()
    extract = Mock(side_effect=[GENUINE, IMPOSTOR])
    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(1.4))
        assert (await verifier.verify_for_action()).verified
        verifier.feed_pcm16(impostor)
        assert verifier.completed_verdict().verified
        assert verifier.voiced_since_last_score_s == duration
        verdict = await verifier.verify_for_action()
        assert not verdict.verified and verdict.reason == "no_match"
        assert extract.call_count == 2
        assert extract.call_args.args[0].endswith(impostor)
        assert len(extract.call_args.args[0]) >= round(1.4 * 16000) * 2
        assert verifier.voiced_since_last_score_s == 0
    finally:
        verifier.close()


@pytest.mark.parametrize("blank", [False, True])
async def test_unenrolled_policy(tmp_path, blank):
    settings = Settings(default_room="office")
    path = tmp_path / "voiceprints.json"
    if blank:
        path.touch()
    store = VoiceProfileStore(path, "testing.onnx")
    extract = Mock()
    verifier = ParallelVoiceVerifier(settings, store, extract)
    ha = SimpleNamespace(control_entity=AsyncMock(return_value={"accepted": True}),
                         get_camera_snapshot=AsyncMock(return_value=None))
    google = SimpleNamespace(search_emails=AsyncMock())
    guard = AlarmGuard(settings)
    await guard._update("disarmed", connected=True)
    try:
        live = LiveClient(settings, ha, google=google, alarm_guard=guard, voice_verifier=verifier)
        verdict = await verifier.verify_for_action()
        assert not verdict.verified and verdict.reason == "not_enrolled"
        result, _ = await live._call("ha_control_entity", {"entity_id": "light.upstairs", "action": "turn_on"})
        assert result["ok"] is False
        result, _ = await live._call("gmail_search", {"query": "notes"})
        assert result["ok"] is False
        result, _ = await live._call("ha_get_camera_snapshot", {"camera_entity_id": "camera.front_door"})
        assert result["snapshot_available"] is False
        ha.control_entity.assert_not_awaited()
        google.search_emails.assert_not_awaited()
        extract.assert_not_called()
    finally:
        verifier.close()


async def test_readonly_bypasses_voice_but_alarm_and_hard_denylist_win(tmp_path):
    settings = Settings(default_room="office")
    guard = AlarmGuard(settings)
    ha = SimpleNamespace(get_state=AsyncMock(return_value={"state": "on"}),
                         get_home_summary=AsyncMock(return_value={"entities": {}}),
                         control_entity=AsyncMock(return_value={"accepted": True}))
    google = SimpleNamespace(search_emails=AsyncMock())
    verifier = SimpleNamespace(
        completed_verdict=Mock(return_value=None),
        verify_for_action=AsyncMock(return_value=VoiceVerdict(False, "Alex", 0.2, 25, "no_match")),
        clear_grace=Mock(),
    )
    live = LiveClient(settings, ha, google=google, alarm_guard=guard, voice_verifier=verifier)
    light = {"entity_id": "light.upstairs", "action": "turn_on"}
    await guard._update("disarmed", connected=True)
    assert (await live._call("ha_get_state", light))[0] == {"state": "on"}
    assert (await live._call("ha_list_home_summary", {}))[0] == {"entities": {}}
    for entity in ("switch.fireplace", "climate.main_thermostat", "lock.front", "alarm_control_panel.home_alarm",
                   "switch.smoke_hall"):
        result, _ = await live._call("ha_control_entity", {**light, "entity_id": entity})
        assert result["ok"] is False
    verifier.verify_for_action.assert_not_awaited()
    for call in (live._call("ha_control_entity", light), live._call("gmail_search", {"query": "notes"})):
        denied = (await call)[0]
        assert denied["ok"] is False and "Voice not verified" in denied["error"]
    ha.control_entity.assert_not_awaited()
    google.search_emails.assert_not_awaited()
    await guard._update("unavailable", connected=True)
    assert (await live._call("ha_get_state", light))[0]["ok"] is False
    assert (await live._call("gmail_search", {"query": "notes"}))[0]["ok"] is False
    assert verifier.verify_for_action.await_count == 2


@pytest.mark.parametrize(("last_voiced_ts", "reason"), [(1.0, "no_match"), (None, "insufficient_audio")])
async def test_voice_refusal_latched_until_new_speech_or_turn(tmp_path, last_voiced_ts, reason):
    rejected = VoiceVerdict(False, None, 0.0, 0.0, reason)
    matched = VoiceVerdict(True, "Alex", 0.8, 0.0, "matched", tier="high")
    verifier = SimpleNamespace(
        completed_verdict=Mock(return_value=None),
        verify_for_action=AsyncMock(side_effect=[rejected, rejected, matched]),
    )
    ha = SimpleNamespace(control_entity=AsyncMock(return_value={"accepted": True}))
    settings = Settings(ha_dry_run=True, alarm_guard_enabled=False, voice_id_enabled=True, default_room="office")
    guard = AlarmGuard(settings)
    await guard._update("disarmed", connected=True)
    live = LiveClient(settings, ha, alarm_guard=guard, voice_verifier=verifier)
    light = {"entity_id": "light.upstairs", "action": "turn_on"}
    turn = _TurnLatency(last_voiced_ts=last_voiced_ts)

    result, _ = await live._call("ha_control_entity", light, latency=turn)
    assert result["ok"] is False and result["error"].startswith("Voice not verified for this turn.")
    for _ in range(3):
        result, _ = await live._call("ha_control_entity", light, latency=turn)
        assert result["ok"] is False and result["error"].startswith("Voice verification already failed")
    result, _ = await live._call("gmail_search", {"query": "notes"}, latency=turn)
    assert result["error"].startswith("Voice verification already failed")
    verifier.verify_for_action.assert_awaited_once()
    ha.control_entity.assert_not_awaited()

    turn.last_voiced_ts = 2.0
    result, _ = await live._call("ha_control_entity", light, latency=turn)
    assert result["error"].startswith("Voice not verified for this turn.")
    assert verifier.verify_for_action.await_count == 2

    next_turn = _TurnLatency(last_voiced_ts=turn.last_voiced_ts)
    result, _ = await live._call("ha_control_entity", light, latency=next_turn)
    assert result == {"accepted": True}
    assert verifier.verify_for_action.await_count == 3
    ha.control_entity.assert_awaited_once()


async def test_alarm_rechecked_after_voice_wait_and_parallel_latency_logged(tmp_path, caplog):
    settings = Settings()
    guard = AlarmGuard(settings)
    await guard._update("disarmed", connected=True)
    matched = VoiceVerdict(True, "Alex", 0.74, 184, "matched", tier="high")

    async def score():
        await guard._update("arming", connected=True)
        return matched

    verifier = SimpleNamespace(completed_verdict=Mock(return_value=None), verify_for_action=score, clear_grace=Mock())
    ha = SimpleNamespace(control_entity=AsyncMock(return_value={"accepted": True}))
    live = LiveClient(settings, ha, alarm_guard=guard, voice_verifier=verifier)
    light = {"entity_id": "light.upstairs", "action": "turn_on"}
    assert (await live._call("ha_control_entity", light))[0]["ok"] is False
    ha.control_entity.assert_not_awaited()
    await guard._update("disarmed", connected=True)
    verifier.completed_verdict.return_value = matched
    verifier.verify_for_action = AsyncMock(return_value=matched)
    turn = _TurnLatency(speech_end_ts=1, first_audio_ts=1.412)
    assert (await live._call("ha_control_entity", light, latency=turn))[0]["accepted"]
    with caplog.at_level(logging.INFO):
        turn.report()
    assert "TTFA: 412 ms" in caplog.text
    assert "VoiceID: 184 ms (parallel, +0 ms, matched, match='Alex' score=0.74)" in caplog.text
    assert "Tool ha_control_entity:" in caplog.text


@pytest.mark.parametrize("overlap", [False, True])
async def test_session_measures_capture_to_first_pcm(tmp_path, monkeypatch, caplog, overlap):
    now = 10.0
    monkeypatch.setattr(live_client, "time", SimpleNamespace(
        monotonic=lambda: now, perf_counter=time.perf_counter,
    ))
    sent = asyncio.Queue()
    played = []
    audio = SimpleNamespace(mic_queue=asyncio.Queue(), enqueue_output=played.append,
                            output_pending=lambda: False, last_speech_time=lambda: now)
    audio.mic_queue.put_nowait((_speech(0.05), 10.0))

    class Session:
        async def send_realtime_input(self, *, audio):
            sent.put_nowait(audio.data)

        async def receive(self):
            nonlocal now
            if played:
                return
            assert await sent.get() == _speech(0.05)
            if not overlap:
                # Loop observes silence much later than capture: TTFA still uses the capture timestamp.
                now = 10.40
                audio.mic_queue.put_nowait((b"\0" * 1600, 10.36))
                assert await sent.get() == b"\0" * 1600
            now = 10.412
            for pcm in (b"\x01\x00", b"\x02\x00"):
                yield types.LiveServerMessage(server_content=types.LiveServerContent(
                    model_turn=types.Content(parts=[types.Part(
                        inline_data=types.Blob(data=pcm, mime_type="audio/pcm;rate=24000"),
                    )]),
                ))
                now += 0.05
            if overlap:
                audio.mic_queue.put_nowait((_speech(0.05), 10.45))
                assert await sent.get() == _speech(0.05)
                now = 10.85
                audio.mic_queue.put_nowait((b"\0" * 1600, 10.81))
                assert await sent.get() == b"\0" * 1600
            yield types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True))

    settings = Settings(voice_id_enabled=False)
    live = LiveClient(settings, None)
    with caplog.at_level(logging.INFO):
        await asyncio.wait_for(live._session(Session(), audio), 2)
    assert played == [b"\x01\x00", b"\x02\x00"]
    metric = "overlap" if overlap else "412 ms"
    assert caplog.text.count(f"Latency | TTFA: {metric}") == 1


async def test_interruption_without_response_turn_invalidates_voice(tmp_path):
    verifier = SimpleNamespace(
        completed_verdict=Mock(return_value=VoiceVerdict(True, "Alex", 0.99, 2, "matched")),
        verify_for_action=AsyncMock(return_value=VoiceVerdict(False, None, 0, 0, "insufficient_audio")),
    )
    verifier.reset_turn = Mock(side_effect=lambda **_: setattr(verifier.completed_verdict, "return_value", None))
    ha = SimpleNamespace(control_entity=AsyncMock())
    audio = SimpleNamespace(mic_queue=asyncio.Queue(), clear_output=Mock(),
                            output_pending=lambda: False, last_speech_time=time.monotonic)
    responses = asyncio.Queue()

    class Session:
        async def receive(self):
            yield types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True))
            yield types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=[
                types.FunctionCall(id="1", name="ha_control_entity",
                                   args={"entity_id": "light.upstairs", "action": "turn_on"}),
                types.FunctionCall(id="2", name="end_session"),
            ]))
            await asyncio.Future()

        async def send_tool_response(self, *, function_responses):
            responses.put_nowait(function_responses)

    live = LiveClient(Settings(), ha, voice_verifier=verifier)
    await asyncio.wait_for(live._session(Session(), audio), 2)
    assert responses.get_nowait()[0].response["ok"] is False
    audio.clear_output.assert_called_once()
    ha.control_entity.assert_not_awaited()
