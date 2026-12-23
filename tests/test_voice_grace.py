import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import respx
from pydantic import ValidationError

from ha_voice import voice_id
from ha_voice.alarm_guard import AlarmGuard
from ha_voice.config import Settings
from ha_voice.ha_client import HomeAssistantClient, SafetyError
from ha_voice.house_config import DEFAULT_HOUSE
from ha_voice.live_client import LiveClient, _TurnLatency
from ha_voice.telemetry import TelemetryRecorder
from ha_voice.voice_id import ParallelVoiceVerifier, VoiceProfileStore, VoiceVerdict

FIREPLACE_ON, _, FIREPLACE_LEVEL = DEFAULT_HOUSE.fireplace_entities
GENUINE = np.array([1, 0, 0], dtype=np.float32)
SAM = np.array([0, 1, 0], dtype=np.float32)
# Normalised 3D vectors whose highest cosine with Alex is 0.40 and with Sam is 0.40 respectively.
MID_ALEX = np.array([0.4, 0.3, np.sqrt(0.75)], dtype=np.float32)
MID_SAM = np.array([0.3, 0.4, np.sqrt(0.75)], dtype=np.float32)
IMPOSTOR = np.array([0.2, 0.1, np.sqrt(0.95)], dtype=np.float32)


def _speech(seconds):
    return np.full(round(seconds * 16000), 2000, dtype="<i2").tobytes()


@pytest.fixture
def enrolled(tmp_path):
    store = VoiceProfileStore(tmp_path / "voiceprints.json", "testing.onnx")
    store.enroll("Alex", [GENUINE])
    return store


@pytest.fixture
def two_speakers(tmp_path):
    store = VoiceProfileStore(tmp_path / "voiceprints.json", "testing.onnx")
    store.enroll("Alex", [GENUINE])
    store.enroll("Sam", [SAM])
    return store


def test_grace_settings_defaults_validation_and_disable():
    settings = Settings()
    assert settings.voice_id_threshold == 0.46
    assert settings.voice_id_grace_threshold == 0.34
    assert settings.voice_id_grace_seconds == 30.0
    assert settings.voice_id_grace_min_audio_s == 0.35
    disabled = Settings(voice_id_grace_seconds=0.0)
    assert disabled.voice_id_grace_seconds == 0.0
    assert Settings(voice_id_threshold=0.40, voice_id_grace_threshold=0.40).voice_id_grace_threshold == 0.40
    for invalid in (
        {"voice_id_grace_threshold": 0.47},
        {"voice_id_threshold": 0.30, "voice_id_grace_threshold": 0.31},
        {"voice_id_grace_threshold": 1.01},
        {"voice_id_grace_seconds": -0.1},
        {"voice_id_grace_seconds": 300.1},
        {"voice_id_grace_min_audio_s": 0.19},
        {"voice_id_grace_min_audio_s": 0.61},
    ):
        with pytest.raises(ValidationError):
            Settings(**invalid)


async def test_zero_grace_seconds_disables_grace_window(enrolled):
    settings = Settings(voice_id_grace_seconds=0.0)
    extract = Mock(side_effect=[GENUINE, MID_ALEX])
    verifier = ParallelVoiceVerifier(settings, enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        high = await verifier.verify_for_action()
        assert high.verified and high.reason == "matched" and high.tier == "high"
        assert verifier.active_grace_speaker() is None
        verifier.reset_turn()

        verifier.feed_pcm16(_speech(0.6), voiced=True)
        verdict = await verifier.verify_for_action()
        assert not verdict.verified
        assert verdict.reason == "no_match"
        assert verdict.tier == "none"
        assert verdict.speaker == "Alex"
        assert verdict.score == pytest.approx(0.40, abs=1e-5)
    finally:
        verifier.close()


async def test_mid_score_is_rejected_without_active_grace(enrolled):
    extract = Mock(return_value=MID_ALEX)
    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(0.6), voiced=True)
        verdict = await verifier.verify_for_action()
        assert not verdict.verified
        assert verdict.reason == "no_match"
        assert verdict.tier == "none"
        assert verdict.speaker == "Alex"
        assert verdict.score == pytest.approx(0.40, abs=1e-5)
        extract.assert_called_once_with(_speech(0.6))
        assert verifier.active_grace_speaker() is None
    finally:
        verifier.close()


async def test_high_match_opens_grace_window_and_grace_threshold_accepts(enrolled):
    extract = Mock(side_effect=[GENUINE, MID_ALEX])
    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        high = await verifier.verify_for_action()
        assert high.verified and high.reason == "matched" and high.tier == "high"
        assert high.speaker == "Alex"
        assert high.score == pytest.approx(1.0, abs=1e-5)
        assert verifier.active_grace_speaker() == "Alex"

        verifier.reset_turn()
        assert verifier.active_grace_speaker() == "Alex"
        verifier.feed_pcm16(_speech(0.4), voiced=True)
        grace = await verifier.verify_for_action()
        assert grace.verified
        assert grace.reason == "grace_matched"
        assert grace.tier == "grace"
        assert grace.speaker == "Alex"
        assert grace.score == pytest.approx(0.40, abs=1e-5)
        assert extract.call_count == 2
    finally:
        verifier.close()


async def test_grace_match_does_not_extend_the_grace_window(enrolled, monkeypatch):
    now = 0.0
    monkeypatch.setattr(voice_id, "time", SimpleNamespace(
        monotonic=lambda: now, perf_counter=time.perf_counter,
    ))
    extract = Mock(side_effect=[GENUINE, MID_ALEX, MID_ALEX])
    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        assert (await verifier.verify_for_action()).tier == "high"
        assert verifier.active_grace_speaker() == "Alex"
        verifier.reset_turn()

        now = 20.0
        verifier.feed_pcm16(_speech(0.4), voiced=True)
        grace = await verifier.verify_for_action()
        assert grace.verified and grace.reason == "grace_matched" and grace.tier == "grace"
        assert verifier.active_grace_speaker() == "Alex"
        assert verifier.active_grace_speaker(29.9) == "Alex"
        assert verifier.active_grace_speaker(30.0) is None
        verifier.reset_turn()

        now = 31.0
        verifier.feed_pcm16(_speech(0.6), voiced=True)
        expired = await verifier.verify_for_action()
        assert not expired.verified
        assert expired.reason == "no_match"
        assert expired.tier == "none"
        assert expired.speaker == "Alex"
        assert expired.score == pytest.approx(0.40, abs=1e-5)
        assert extract.call_count == 3
    finally:
        verifier.close()


async def test_high_match_resets_grace_window(enrolled, monkeypatch):
    now = 0.0
    monkeypatch.setattr(voice_id, "time", SimpleNamespace(
        monotonic=lambda: now, perf_counter=time.perf_counter,
    ))
    extract = Mock(side_effect=[GENUINE, GENUINE, MID_ALEX])
    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        assert (await verifier.verify_for_action()).tier == "high"
        verifier.reset_turn()

        now = 20.0
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        high = await verifier.verify_for_action()
        assert high.verified and high.reason == "matched" and high.tier == "high"
        assert verifier.active_grace_speaker(29.9) == "Alex"
        assert verifier.active_grace_speaker(30.0) == "Alex"
        assert verifier.active_grace_speaker(49.9) == "Alex"
        assert verifier.active_grace_speaker(50.0) is None
        verifier.reset_turn()

        now = 45.0
        verifier.feed_pcm16(_speech(0.4), voiced=True)
        grace = await verifier.verify_for_action()
        assert grace.verified and grace.reason == "grace_matched" and grace.tier == "grace"
        assert grace.speaker == "Alex"
        assert grace.score == pytest.approx(0.40, abs=1e-5)
    finally:
        verifier.close()


async def test_different_speaker_and_impostor_rejected_during_grace(two_speakers):
    extract = Mock(side_effect=[GENUINE, MID_SAM, IMPOSTOR])
    verifier = ParallelVoiceVerifier(Settings(), two_speakers, extract)
    try:
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        high = await verifier.verify_for_action()
        assert high.verified and high.speaker == "Alex" and high.tier == "high"
        assert verifier.active_grace_speaker() == "Alex"

        verifier.reset_turn()
        verifier.feed_pcm16(_speech(0.6), voiced=True)
        sam = await verifier.verify_for_action()
        assert not sam.verified
        assert sam.reason == "no_match"
        assert sam.tier == "none"
        assert sam.speaker == "Sam"
        assert sam.score == pytest.approx(0.40, abs=1e-5)
        assert verifier.active_grace_speaker() == "Alex"

        verifier.reset_turn()
        verifier.feed_pcm16(_speech(0.6), voiced=True)
        impostor = await verifier.verify_for_action()
        assert not impostor.verified
        assert impostor.reason == "no_match"
        assert impostor.tier == "none"
        assert impostor.speaker == "Alex"
        assert impostor.score == pytest.approx(0.20, abs=1e-5)
        assert verifier.active_grace_speaker() == "Alex"
    finally:
        verifier.close()


async def test_grace_lowers_minimum_audio_but_not_for_high_tier(enrolled):
    extract = Mock(side_effect=[GENUINE, MID_ALEX])
    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(0.4), voiced=True)
        too_short = await verifier.verify_for_action()
        assert too_short.reason == "insufficient_audio"
        assert not too_short.verified and too_short.tier == "none"
        extract.assert_not_called()
        verifier.reset_turn()

        verifier.feed_pcm16(_speech(1.4), voiced=True)
        assert (await verifier.verify_for_action()).tier == "high"
        verifier.reset_turn()

        verifier.feed_pcm16(_speech(0.4), voiced=True)
        grace = await verifier.verify_for_action()
        assert grace.verified and grace.reason == "grace_matched" and grace.tier == "grace"
        assert grace.audio_ms == 400.0
        extract.assert_called_with(_speech(0.4))
        assert extract.call_count == 2

        verifier.reset_turn()
        verifier.feed_pcm16(_speech(0.4), voiced=True)
        assert verifier.active_grace_speaker() == "Alex"
        high_tier_short = await verifier.verify_for_action(require_high_tier=True)
        assert high_tier_short.reason == "insufficient_audio"
        assert not high_tier_short.verified
        assert extract.call_count == 2
    finally:
        verifier.close()


async def test_high_tier_action_rejects_grace_score_without_revoking_window(enrolled):
    extract = Mock(side_effect=[GENUINE, MID_ALEX])
    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        assert (await verifier.verify_for_action()).tier == "high"
        verifier.reset_turn()

        verifier.feed_pcm16(_speech(0.6), voiced=True)
        verdict = await verifier.verify_for_action(require_high_tier=True)
        assert not verdict.verified
        assert verdict.reason == "requires_high_confidence"
        assert verdict.tier == "none"
        assert verdict.speaker == "Alex"
        assert verdict.score == pytest.approx(0.40, abs=1e-5)
        assert verifier.active_grace_speaker() == "Alex"
    finally:
        verifier.close()


async def test_clear_grace_and_close_revoke_grace_window(enrolled):
    extract = Mock(side_effect=[GENUINE, MID_ALEX, GENUINE])
    verifier = ParallelVoiceVerifier(Settings(), enrolled, extract)
    try:
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        assert (await verifier.verify_for_action()).tier == "high"
        assert verifier.active_grace_speaker() == "Alex"
        verifier.clear_grace()
        assert verifier.active_grace_speaker() is None

        verifier.reset_turn()
        verifier.feed_pcm16(_speech(0.6), voiced=True)
        cleared = await verifier.verify_for_action()
        assert not cleared.verified
        assert cleared.reason == "no_match"
        assert cleared.tier == "none"

        verifier.reset_turn()
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        high = await verifier.verify_for_action()
        assert high.verified and high.tier == "high"
        assert verifier.active_grace_speaker() == "Alex"

        verifier.close()
        assert verifier.active_grace_speaker() is None
        closed = await verifier.verify_for_action()
        assert not closed.verified and closed.reason == "closed"
    finally:
        verifier.close()


@pytest.mark.parametrize(("score", "accepted"), [(0.33, False), (0.341, True)])
async def test_grace_threshold_boundary(enrolled, score, accepted):
    near = np.array([score, np.sqrt(1 - score**2), 0], dtype=np.float32)
    verifier = ParallelVoiceVerifier(Settings(), enrolled, Mock(side_effect=[GENUINE, near]))
    try:
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        assert (await verifier.verify_for_action()).tier == "high"
        verifier.reset_turn()
        verifier.feed_pcm16(_speech(0.6), voiced=True)
        verdict = await verifier.verify_for_action()
        assert verdict.verified is accepted
        assert verdict.reason == ("grace_matched" if accepted else "no_match")
        assert verdict.tier == ("grace" if accepted else "none")
        assert verdict.score == pytest.approx(score, abs=1e-5)
    finally:
        verifier.close()


@pytest.mark.parametrize(("score", "high_tier"), [(0.459, False), (0.461, True)])
async def test_high_threshold_boundary(enrolled, score, high_tier):
    near = np.array([score, np.sqrt(1 - score**2), 0], dtype=np.float32)
    verifier = ParallelVoiceVerifier(Settings(), enrolled, lambda _: near)
    try:
        verifier.feed_pcm16(_speech(0.6), voiced=True)
        verdict = await verifier.verify_for_action()
        assert verdict.verified is high_tier
        assert verdict.reason == ("matched" if high_tier else "no_match")
        assert verdict.tier == ("high" if high_tier else "none")
        assert (verifier.active_grace_speaker() == "Alex") is high_tier
    finally:
        verifier.close()


async def test_grace_window_policy_for_light_fireplace_and_deep_task(tmp_path, enrolled):
    path = tmp_path / "trace.jsonl"
    settings = Settings(ha_dry_run=True, alarm_guard_enabled=True, voice_id_enabled=True, default_room="office")
    guard = AlarmGuard(settings)
    ha = SimpleNamespace(control_entity=AsyncMock(return_value={"accepted": True}))
    google = SimpleNamespace(search_emails=AsyncMock())
    extract = Mock(side_effect=[GENUINE, MID_ALEX])
    verifier = ParallelVoiceVerifier(settings, enrolled, extract)
    live = LiveClient(
        settings, ha, google=google, alarm_guard=guard,
        voice_verifier=verifier, telemetry=TelemetryRecorder(True, path),
    )
    try:
        await guard._update("disarmed", connected=True)
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        high = await verifier.verify_for_action()
        assert high.verified and high.tier == "high"
        assert verifier.active_grace_speaker() == "Alex"
        verifier.reset_turn()
        verifier.feed_pcm16(_speech(0.4), voiced=True)

        light_turn = _TurnLatency()
        result, _ = await live._call(
            "ha_control_entity", {"entity_id": "light.office", "action": "turn_on"}, latency=light_turn,
        )
        assert result == {"accepted": True}
        assert light_turn.voice is not None
        assert light_turn.voice.verified and light_turn.voice.reason == "grace_matched"
        assert light_turn.voice.tier == "grace"
        assert light_turn.voice.audio_ms == 400.0
        assert light_turn.voice_refused_at_voiced_ts is None
        ha.control_entity.assert_awaited_once_with("light.office", "turn_on", None)

        for entity, action, params in (
            (FIREPLACE_ON, "press", None),
            (FIREPLACE_LEVEL, "select_option", {"option": "Level 2"}),
        ):
            turn = _TurnLatency()
            args = {"entity_id": entity, "action": action}
            if params is not None:
                args["params"] = params
            result, _ = await live._call("ha_control_entity", args, latency=turn)
            assert result["ok"] is False
            assert result["error"].startswith("Voice not verified for this turn.")
            assert turn.voice is not None
            assert not turn.voice.verified
            assert turn.voice.reason == "requires_high_confidence"
            assert turn.voice.tier == "none"
            assert turn.voice.speaker == "Alex"
            assert turn.voice.score == pytest.approx(0.40, abs=1e-5)
        ha.control_entity.assert_awaited_once()

        deep_turn = _TurnLatency()
        result, _ = await live._call("gmail_search", {"query": "notes"}, latency=deep_turn)
        assert result["ok"] is False
        assert result["error"].startswith("Voice not verified for this turn.")
        assert deep_turn.voice is not None
        assert not deep_turn.voice.verified
        assert deep_turn.voice.reason == "requires_high_confidence"
        assert deep_turn.voice.tier == "none"
        google.search_emails.assert_not_awaited()
        assert extract.call_count == 2
    finally:
        verifier.close()

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    decisions = [row for row in rows if row["event"] == "voice_id_decision"]
    assert [(row["verified"], row["reason"], row["tier"]) for row in decisions] == [
        (True, "grace_matched", "grace"),
        (False, "requires_high_confidence", "none"),
        (False, "requires_high_confidence", "none"),
        (False, "requires_high_confidence", "none"),
    ]


@pytest.mark.parametrize(("entity", "action", "params"), [
    (FIREPLACE_ON, "press", None),
    (FIREPLACE_LEVEL, "select_option", {"option": "Level 2"}),
])
async def test_ha_client_direct_fireplace_write_rejects_grace_tier(entity, action, params):
    settings = Settings(ha_url="http://ha.test", ha_token="synthetic-ha-unit-test", ha_dry_run=False)
    guard = AlarmGuard(settings)
    await guard._update("disarmed", connected=True)
    grace = VoiceVerdict(True, "Alex", 0.40, 12.0, "grace_matched", audio_ms=400.0, tier="grace")
    with respx.mock(base_url="http://ha.test", assert_all_called=False) as router:
        router.post("/api/services/button/press").respond(200)
        router.post("/api/services/select/select_option").respond(200)
        async with HomeAssistantClient(settings) as ha:
            with pytest.raises(SafetyError, match="high-confidence"):
                await ha.control_entity(entity, action, params, alarm_guard=guard, voice_verdict=grace)
        assert not router.calls


async def test_alarm_arming_revokes_grace_window_even_after_disarm(tmp_path, enrolled):
    settings = Settings()
    guard = AlarmGuard(settings)
    ha = SimpleNamespace(control_entity=AsyncMock(return_value={"accepted": True}))
    extract = Mock(side_effect=[GENUINE, MID_ALEX])
    verifier = ParallelVoiceVerifier(settings, enrolled, extract)
    live = LiveClient(settings, ha, alarm_guard=guard, voice_verifier=verifier)
    try:
        await guard._update("disarmed", connected=True)
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        assert (await verifier.verify_for_action()).tier == "high"
        assert verifier.active_grace_speaker() == "Alex"

        await guard._update("armed_away", connected=True)
        assert verifier.active_grace_speaker() is None
        await guard._update("disarmed", connected=True)
        assert guard.is_disarmed()
        assert verifier.active_grace_speaker() is None

        verifier.reset_turn()
        verifier.feed_pcm16(_speech(0.6), voiced=True)
        turn = _TurnLatency()
        result, _ = await live._call(
            "ha_control_entity", {"entity_id": "light.office", "action": "turn_on"}, latency=turn,
        )
        assert result["ok"] is False
        assert turn.voice is not None
        assert not turn.voice.verified
        assert turn.voice.reason == "no_match"
        assert turn.voice.tier == "none"
        ha.control_entity.assert_not_awaited()
        assert extract.call_count == 2
    finally:
        verifier.close()


async def test_telemetry_records_high_and_grace_decision_tiers(tmp_path, enrolled):
    path = tmp_path / "trace.jsonl"
    settings = Settings(ha_dry_run=True, alarm_guard_enabled=False, voice_id_enabled=True)
    ha = SimpleNamespace(control_entity=AsyncMock(return_value={"accepted": True}))
    extract = Mock(side_effect=[GENUINE, MID_ALEX])
    verifier = ParallelVoiceVerifier(settings, enrolled, extract)
    live = LiveClient(
        settings, ha, voice_verifier=verifier,
        telemetry=TelemetryRecorder(True, path),
    )
    try:
        verifier.feed_pcm16(_speech(1.4), voiced=True)
        high_result, _ = await live._call(
            "ha_control_entity", {"entity_id": "light.office", "action": "turn_on"},
        )
        assert high_result == {"accepted": True}

        verifier.reset_turn()
        verifier.feed_pcm16(_speech(0.4), voiced=True)
        grace_result, _ = await live._call(
            "ha_control_entity", {"entity_id": "light.office", "action": "turn_on"},
        )
        assert grace_result == {"accepted": True}
        assert extract.call_count == 2
    finally:
        verifier.close()

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    decisions = [row for row in rows if row["event"] == "voice_id_decision"]
    assert len(decisions) == 2
    assert [(row["verified"], row["reason"], row["tier"], row["speaker"]) for row in decisions] == [
        (True, "matched", "high", "Alex"),
        (True, "grace_matched", "grace", "Alex"),
    ]
    assert decisions[0]["threshold"] == 0.46
    assert decisions[1]["threshold"] == 0.46
    assert decisions[1]["score"] == pytest.approx(0.40, abs=1e-5)
    assert decisions[1]["audio_ms"] == 400.0
