"""Deterministic tests for room timers, Sonos sources and ESPHome satellites."""

import asyncio
import base64
import hashlib
import json
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import respx
import soxr
from aioesphomeapi import VoiceAssistantEventType as Event
from google.genai import types
from pydantic import ValidationError

from ha_voice import esphome_bridge, timers as timers_module
from ha_voice.alarm_guard import AlarmGuard
from ha_voice.audio import MIC_RATE, PLAY_RATE
from ha_voice.config import Settings
from ha_voice.esphome_bridge import (
    EsphomeAudioBridge,
    EsphomeSatelliteConfig,
    EsphomeSatelliteManager,
    load_esphome_satellites,
)
from ha_voice.ha_client import HomeAssistantClient, SafetyError
from ha_voice.hub_server import VoiceHubServer, _Satellite
from ha_voice.live_client import LiveClient
from ha_voice.policy import (
    KNOWN_ROOMS,
    OFFICE_ONLY_TOOLS,
    TIMER_ACTION_TOOLS,
    authorize_action,
    tools_for_room,
)
from ha_voice.safety import ACTIONS_BY_DOMAIN, check_write_allowed
from ha_voice.satellite_client import SatelliteClient
from ha_voice.satellite_protocol import decode_control, encode_control
from ha_voice.timers import TimerInfo, TimerManager
from ha_voice.voice_id import VoiceVerdict
from ha_voice.wake_word import TIMER_CHIME_MAX_SECONDS, make_timer_chime

ROLES = {"alex": "admin", "sam": "household"}
NOISE_KEY = base64.b64encode(bytes(range(32))).decode("ascii")
HA_URL = "http://ha.test"
HA_TOKEN = "synthetic-ha-unit-test"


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
        "debug_log_path": tmp_path / "debug.jsonl",
        "google_client_secret_path": tmp_path / "google_secret.json",
        "google_tokens_path": tmp_path / "google_tokens.json",
        "usage_ledger_path": tmp_path / "usage.json",
        "satellites_path": tmp_path / "satellites.json",
        "esphome_satellites_path": tmp_path / "esphome_satellites.json",
        "data_dir": tmp_path,
    }
    base.update(overrides)
    return Settings(**base)


def _timer_clock(monkeypatch, now: float = 1000.0) -> dict[str, float]:
    clock = {"now": now}
    monkeypatch.setattr(
        timers_module, "time", SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    return clock


# ---------------------------------------------------------------------------
# Local room timers
# ---------------------------------------------------------------------------


async def test_timer_set_list_is_sorted_by_soonest_expiry_and_room_scoped(monkeypatch):
    _timer_clock(monkeypatch)
    timers = TimerManager()
    try:
        later = timers.set_timer(30, room=" living_room ", label="Tea")
        sooner = timers.set_timer(10, room="living_room", label="Eggs")
        kitchen = timers.set_timer(20, room="kitchen", label="Roast")
        assert later == {
            "ok": True, "timer_id": later["timer_id"], "room": "living_room",
            "label": "Tea", "duration_seconds": 30,
        }
        assert sooner["ok"] and kitchen["ok"]

        living = timers.list_timers(room="LIVING_ROOM")
        assert [item["timer_id"] for item in living["timers"]] == [
            sooner["timer_id"], later["timer_id"],
        ]
        assert [item["remaining_seconds"] for item in living["timers"]] == [10, 30]
        assert [item["label"] for item in living["timers"]] == ["Eggs", "Tea"]
        assert all(
            set(item) == {"timer_id", "room", "label", "remaining_seconds"}
            for item in living["timers"]
        )

        all_timers = timers.list_timers()
        assert [item["timer_id"] for item in all_timers["timers"]] == [
            sooner["timer_id"], kitchen["timer_id"], later["timer_id"],
        ]
    finally:
        await timers.aclose()


@pytest.mark.parametrize("duration", [0, -1, 86_401, 1.5, "60", True])
async def test_timer_rejects_invalid_durations(monkeypatch, duration):
    _timer_clock(monkeypatch)
    timers = TimerManager()
    try:
        assert timers.set_timer(duration, room="kitchen") == {
            "ok": False,
            "error": "Duration must be a whole number from 1 to 86400 seconds.",
        }
        assert timers.list_timers()["timers"] == []
    finally:
        await timers.aclose()


@pytest.mark.parametrize("duration", [1, 86_400])
async def test_timer_accepts_duration_boundaries(monkeypatch, duration):
    _timer_clock(monkeypatch)
    timers = TimerManager()
    try:
        result = timers.set_timer(duration, room="kitchen")
        assert result["ok"] is True
        assert result["duration_seconds"] == duration
    finally:
        await timers.aclose()


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5, "3"])
def test_timer_manager_rejects_invalid_capacity(capacity):
    with pytest.raises(ValueError, match="positive integer"):
        TimerManager(max_timers=capacity)


async def test_timer_strips_control_characters_caps_labels_and_enforces_capacity(monkeypatch):
    _timer_clock(monkeypatch)
    timers = TimerManager(max_timers=2)
    try:
        assert timers.set_timer(5, room="kitchen", label=123) == {
            "ok": False, "error": "Timer label must be text.",
        }

        raw_label = "\x00Tea\n\t time\x7f" + "x" * 60
        first = timers.set_timer(5, room="kitchen", label=raw_label)
        assert first["ok"] is True
        expected_label = "Tea time" + "x" * 32
        assert first["label"] == expected_label
        assert len(first["label"]) == 40
        assert all(character.isprintable() for character in first["label"])
        assert "\x00" not in first["label"] and "\n" not in first["label"]
        assert first["label"] != raw_label

        control_only = timers.set_timer(10, room="kitchen", label="\x00\n\t")
        assert control_only["ok"] is True
        assert control_only["label"] == ""

        assert timers.set_timer(15, room="kitchen", label="Third") == {
            "ok": False, "error": "Timer limit reached.",
        }
        assert len(timers.list_timers()["timers"]) == 2
    finally:
        await timers.aclose()


async def test_timer_cancel_by_id_case_insensitive_label_and_sole_room_timer(monkeypatch):
    _timer_clock(monkeypatch)
    timers = TimerManager()
    try:
        tea = timers.set_timer(30, room="living_room", label="Tea")
        eggs = timers.set_timer(40, room="living_room", label="Eggs")
        roast = timers.set_timer(50, room="kitchen", label="Roast")

        assert timers.cancel_timer(timer_id=tea["timer_id"]) == {
            "ok": True, "timer_id": tea["timer_id"], "room": "living_room", "label": "Tea",
        }
        assert timers.cancel_timer(label="  eGgS  ") == {
            "ok": True, "timer_id": eggs["timer_id"], "room": "living_room", "label": "Eggs",
        }
        assert timers.cancel_timer(room=" KITCHEN ") == {
            "ok": True, "timer_id": roast["timer_id"], "room": "kitchen", "label": "Roast",
        }
        assert timers.list_timers()["timers"] == []
    finally:
        await timers.aclose()


async def test_timer_cancel_reports_ambiguous_missing_and_invalid_selectors(monkeypatch):
    _timer_clock(monkeypatch)
    timers = TimerManager()
    try:
        first = timers.set_timer(10, room="living_room", label="Tea")
        timers.set_timer(20, room="living_room", label="Water")
        kitchen_tea = timers.set_timer(30, room="kitchen", label="tea")

        assert timers.cancel_timer(room="living_room") == {
            "ok": False, "error": "Multiple timers match; specify the timer ID.",
        }
        assert timers.cancel_timer(label="TEA") == {
            "ok": False, "error": "Multiple timers match; specify the timer ID.",
        }
        assert timers.cancel_timer(label="tea", room="kitchen") == {
            "ok": True, "timer_id": kitchen_tea["timer_id"], "room": "kitchen", "label": "tea",
        }
        # The label-only ambiguity is gone once only one tea timer remains.
        assert timers.cancel_timer(label="TEA") == {
            "ok": True, "timer_id": first["timer_id"], "room": "living_room", "label": "Tea",
        }
        assert timers.cancel_timer(timer_id="missing") == {
            "ok": False, "error": "No matching timer found.",
        }
        assert timers.cancel_timer(room="downstairs") == {
            "ok": False, "error": "No matching timer found.",
        }
        assert timers.cancel_timer() == {
            "ok": False, "error": "Specify a timer ID, label or room.",
        }
        assert timers.cancel_timer(timer_id="") == {
            "ok": False, "error": "Timer ID must be nonempty text.",
        }
        assert timers.cancel_timer(timer_id=123) == {
            "ok": False, "error": "Timer ID must be nonempty text.",
        }
        assert timers.cancel_timer(label=123) == {
            "ok": False, "error": "Timer label must be text.",
        }
    finally:
        await timers.aclose()


async def test_timer_expiry_callback_is_awaited_and_removes_the_timer(monkeypatch):
    clock = _timer_clock(monkeypatch, 500.0)
    expired = []
    done = asyncio.Event()

    async def on_expire(timer: TimerInfo) -> None:
        expired.append(timer)
        done.set()

    timers = TimerManager(on_expire=on_expire)
    try:
        created = timers.set_timer(5, room="kitchen", label="Pasta")
        assert created["ok"] is True

        # Advance the clock before the expiry task computes its sleep duration.
        clock["now"] = 506.0
        await asyncio.wait_for(done.wait(), 1)
        await _wait_until(lambda: timers.list_timers()["timers"] == [])

        assert len(expired) == 1
        timer = expired[0]
        assert isinstance(timer, TimerInfo)
        assert (timer.timer_id, timer.room, timer.label, timer.duration_seconds) == (
            created["timer_id"], "kitchen", "Pasta", 5,
        )
        assert timer.expires_at == 505.0
    finally:
        await timers.aclose()


async def test_timer_aclose_cancels_pending_timers_cleanly(monkeypatch):
    clock = _timer_clock(monkeypatch, 100.0)
    expired = []
    timers = TimerManager(on_expire=lambda timer: expired.append(timer))
    created = timers.set_timer(60, room="kitchen", label="Long")
    assert created["ok"] is True
    await asyncio.sleep(0)  # Let the expiry task start waiting.

    await timers.aclose()
    assert timers.list_timers()["timers"] == []
    assert not timers._tasks
    assert timers.set_timer(10, room="kitchen") == {
        "ok": False, "error": "Timer service is closed.",
    }
    clock["now"] = 10_000.0
    await asyncio.sleep(0)
    assert expired == []


# ---------------------------------------------------------------------------
# Timer chimes
# ---------------------------------------------------------------------------


def test_default_timer_chime_is_three_non_clipping_pulses():
    pcm = make_timer_chime()
    assert pcm and len(pcm) % 2 == 0
    samples = np.frombuffer(pcm, dtype="<i2")
    pulse_samples = 2 * round(PLAY_RATE * 0.24 / 2)
    note_samples = pulse_samples // 2
    gap_samples = round(PLAY_RATE * 0.16)
    assert samples.size == 3 * pulse_samples + 2 * gap_samples
    assert np.max(np.abs(samples.astype(np.int32))) == pytest.approx(32767 * 0.20, abs=0.005 * 32767)
    assert np.max(np.abs(samples.astype(np.int32))) <= 32767

    offset = 0
    for pulse_index in range(3):
        pulse = samples[offset:offset + pulse_samples]
        offset += pulse_samples
        assert pulse.size == pulse_samples
        assert pulse[0] == 0 and pulse[-1] == 0
        assert np.max(np.abs(pulse.astype(np.int32))) == pytest.approx(32767 * 0.20, abs=0.005 * 32767)
        first_note, second_note = np.split(pulse, 2)
        for note, frequency in ((first_note, 659), (second_note, 988)):
            dominant_hz = np.argmax(np.abs(np.fft.rfft(note))) * PLAY_RATE / len(note)
            assert dominant_hz == pytest.approx(frequency, abs=20)
        if pulse_index < 2:
            gap = samples[offset:offset + gap_samples]
            assert np.all(gap == 0)
            offset += gap_samples
    assert offset == samples.size


def _write_wav(
    path: Path, *, rate: int = PLAY_RATE, channels: int = 1, width: int = 2,
    frames: int = 240, data: bytes | None = None,
) -> bytes:
    if data is None:
        data = bytes((index % 251 for index in range(frames * channels * width)))
    with wave.open(str(path), "wb") as sound:
        sound.setnchannels(channels)
        sound.setsampwidth(width)
        sound.setframerate(rate)
        sound.writeframes(data)
    return data


def test_timer_chime_loads_a_valid_wav(tmp_path):
    path = tmp_path / "timer.wav"
    data = _write_wav(path, frames=240)
    assert make_timer_chime(path) == data


@pytest.mark.parametrize(("rate", "channels", "width", "frames"), [
    (16_000, 1, 2, 240),  # wrong sample rate
    (PLAY_RATE, 2, 2, 240),  # stereo
    (PLAY_RATE, 1, 1, 240),  # 8-bit samples
    (PLAY_RATE, 1, 2, 0),  # empty
    (PLAY_RATE, 1, 2, TIMER_CHIME_MAX_SECONDS * PLAY_RATE + 1),  # too long
])
def test_timer_chime_rejects_invalid_wav_formats(tmp_path, rate, channels, width, frames):
    path = tmp_path / "bad.wav"
    _write_wav(path, rate=rate, channels=channels, width=width, frames=frames)
    assert make_timer_chime(path) == b""


def test_timer_chime_rejects_corrupt_and_missing_files(tmp_path):
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not a wave file")
    assert make_timer_chime(corrupt) == b""
    assert make_timer_chime(tmp_path / "missing.wav") == b""


# ---------------------------------------------------------------------------
# Policy and LiveClient timer integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("room", sorted(KNOWN_ROOMS))
def test_every_room_exposes_all_timer_tools(room):
    tools = tools_for_room(room)
    assert {"timer_set", "timer_list", "timer_cancel"} <= tools
    assert TIMER_ACTION_TOOLS <= tools


@pytest.mark.parametrize("speaker", ["Alex", "ALEX", "Sam", "sam"])
@pytest.mark.parametrize("tier", ["high", "grace"])
@pytest.mark.parametrize("tool", ["timer_set", "timer_cancel"])
def test_timer_actions_are_allowed_for_admin_and_household_at_high_or_grace(tool, speaker, tier):
    decision = authorize_action(
        tool, room="living_room", speaker=speaker, tier=tier, speaker_roles=ROLES,
    )
    assert decision.allowed is True
    assert decision.reason == ""


@pytest.mark.parametrize("speaker", [None, "", "Stranger"])
def test_timer_actions_are_denied_for_guests(speaker):
    decision = authorize_action(
        "timer_set", room="kitchen", speaker=speaker, tier="high", speaker_roles=ROLES,
    )
    assert decision.allowed is False
    assert decision.reason == "Changing timers requires a verified household speaker."


async def _make_live_with_alarm(
    tmp_path: Path, *, verdict: VoiceVerdict | None, voice_id_enabled: bool = True,
    verifier_override=None,
):
    settings = _settings(
        tmp_path, default_room="living_room", voice_id_enabled=voice_id_enabled,
    )
    guard = AlarmGuard(settings)
    await guard._update("disarmed", connected=True)
    ha = SimpleNamespace(control_entity=AsyncMock(), get_state=AsyncMock())
    verifier = verifier_override or SimpleNamespace(
        completed_verdict=Mock(return_value=None),
        verify_for_action=AsyncMock(return_value=verdict),
        clear_grace=Mock(),
    )
    live = LiveClient(settings, ha, alarm_guard=guard, voice_verifier=verifier)
    return live, guard, verifier, ha


async def test_live_timer_list_is_read_only_without_voice_id_but_requires_disarmed_alarm(
    tmp_path, monkeypatch,
):
    _timer_clock(monkeypatch)
    verifier = SimpleNamespace(
        completed_verdict=Mock(side_effect=AssertionError("timer_list must not verify")),
        verify_for_action=AsyncMock(side_effect=AssertionError("timer_list must not verify")),
        clear_grace=Mock(),
    )
    live, guard, verifier, ha = await _make_live_with_alarm(
        tmp_path, verdict=None, voice_id_enabled=False, verifier_override=verifier,
    )
    try:
        assert live.settings.voice_id_required is False
        tea = live.timers.set_timer(30, room="living_room", label="Tea")
        live.timers.set_timer(40, room="kitchen", label="Roast")

        result, media = await live._call("timer_list", {})
        assert media is None
        assert result == {
            "timers": [{
                "timer_id": tea["timer_id"], "room": "living_room",
                "label": "Tea", "remaining_seconds": 30,
            }],
        }
        verifier.completed_verdict.assert_not_called()
        verifier.verify_for_action.assert_not_awaited()
        ha.control_entity.assert_not_awaited()

        await guard._update("armed_away", connected=True)
        result, _ = await live._call("timer_list", {})
        assert result == {"ok": False, "error": "Home Assistant alarm interlock is locked."}
        verifier.verify_for_action.assert_not_awaited()
    finally:
        await live.timers.aclose()


@pytest.mark.parametrize("tool", ["timer_set", "timer_cancel"])
@pytest.mark.parametrize("speaker", ["Alex", "Sam"])
@pytest.mark.parametrize("tier", ["high", "grace"])
async def test_live_timer_actions_work_for_admin_and_household_at_high_or_grace(
    tmp_path, monkeypatch, tool, speaker, tier,
):
    _timer_clock(monkeypatch)
    verdict_reason = "grace_matched" if tier == "grace" else "matched"
    verdict = VoiceVerdict(
        True, speaker, 0.85 if tier == "high" else 0.40, 5.0, verdict_reason,
        audio_ms=500.0, tier=tier,
    )
    live, _guard, verifier, ha = await _make_live_with_alarm(tmp_path, verdict=verdict)
    try:
        if tool == "timer_set":
            result, media = await live._call(
                "timer_set", {"duration_seconds": 120, "label": "Pasta"},
            )
            assert media is None
            assert result["ok"] is True
            assert result["room"] == "living_room"
            assert result["label"] == "Pasta"
            assert result["duration_seconds"] == 120
        else:
            created = live.timers.set_timer(120, room="living_room", label="Pasta")
            result, media = await live._call("timer_cancel", {"label": " pasta "})
            assert media is None
            assert result == {
                "ok": True, "timer_id": created["timer_id"],
                "room": "living_room", "label": "Pasta",
            }
        verifier.verify_for_action.assert_awaited_once_with()
        ha.control_entity.assert_not_awaited()
    finally:
        await live.timers.aclose()


@pytest.mark.parametrize("tool", ["timer_set", "timer_cancel"])
@pytest.mark.parametrize(("verdict", "error_prefix"), [
    (
        VoiceVerdict(True, "Stranger", 0.9, 5.0, "matched", tier="high"),
        "Changing timers requires a verified household speaker.",
    ),
    (
        VoiceVerdict(True, "Alex", 0.9, 5.0, "matched", tier="none"),
        "Changing timers requires a verified household speaker.",
    ),
    (
        VoiceVerdict(False, "Alex", 0.2, 5.0, "no_match", tier="none"),
        "Voice not verified for this turn.",
    ),
])
async def test_live_timer_actions_are_rejected_for_guests_unverified_or_none_tier(
    tmp_path, monkeypatch, tool, verdict, error_prefix,
):
    _timer_clock(monkeypatch)
    live, _guard, _verifier, _ha = await _make_live_with_alarm(tmp_path, verdict=verdict)
    try:
        existing = live.timers.set_timer(60, room="living_room", label="Pasta")
        args = {"duration_seconds": 30, "label": "Tea"} if tool == "timer_set" else {"label": "Pasta"}
        result, _ = await live._call(tool, args)
        assert result["ok"] is False
        assert result["error"].startswith(error_prefix)
        remaining = live.timers.list_timers()["timers"]
        assert [item["timer_id"] for item in remaining] == [existing["timer_id"]]
    finally:
        await live.timers.aclose()


async def test_live_timer_actions_fail_closed_when_voice_id_is_bypassed(tmp_path, monkeypatch):
    _timer_clock(monkeypatch)
    live, _guard, _verifier, _ha = await _make_live_with_alarm(
        tmp_path, verdict=None, voice_id_enabled=False,
    )
    try:
        result, _ = await live._call("timer_set", {"duration_seconds": 30})
        assert result == {
            "ok": False,
            "error": "Changing timers requires a verified household speaker.",
        }
        assert live.timers.list_timers()["timers"] == []
    finally:
        await live.timers.aclose()


async def test_live_timer_tools_are_rejected_while_alarm_is_armed(tmp_path, monkeypatch):
    _timer_clock(monkeypatch)
    verdict = VoiceVerdict(True, "Alex", 0.9, 5.0, "matched", tier="high")
    live, guard, verifier, _ha = await _make_live_with_alarm(tmp_path, verdict=verdict)
    try:
        await guard._update("armed_away", connected=True)
        for tool, args in (
            ("timer_set", {"duration_seconds": 30}),
            ("timer_list", {}),
            ("timer_cancel", {}),
        ):
            result, _ = await live._call(tool, args)
            assert result == {
                "ok": False, "error": "Home Assistant alarm interlock is locked.",
            }
        verifier.verify_for_action.assert_not_awaited()
        assert live.timers.list_timers()["timers"] == []
    finally:
        await live.timers.aclose()


# ---------------------------------------------------------------------------
# Hub timer alerts and SatelliteClient timer_alert playback
# ---------------------------------------------------------------------------


def _make_hub(tmp_path: Path, **overrides):
    settings = _settings(tmp_path, **overrides)
    hub = VoiceHubServer(settings)
    hub.ha = SimpleNamespace()
    hub.google = SimpleNamespace()
    return hub, settings


def _add_ws_satellite(hub: VoiceHubServer, room: str) -> tuple[_Satellite, str]:
    token = hub.registry.provision(room)
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    satellite = _Satellite(room, SimpleNamespace(), digest, timer_alerts=True)
    hub._satellites[room] = satellite
    return satellite, digest


def _drain_controls(satellite: _Satellite) -> list[dict]:
    frames = []
    while not satellite.outbound.empty():
        frame = satellite.outbound.get_nowait()
        assert isinstance(frame, str)
        frames.append(decode_control(frame))
    return frames


async def test_hub_timer_expiry_alerts_only_the_originating_websocket_satellite_when_disarmed(
    tmp_path, monkeypatch,
):
    clock = _timer_clock(monkeypatch, 1000.0)
    hub, _settings_obj = _make_hub(tmp_path)
    living, _ = _add_ws_satellite(hub, "living_room")
    kitchen, _ = _add_ws_satellite(hub, "kitchen")
    await hub.alarm_guard._update("disarmed", connected=True)
    try:
        created = hub.timers.set_timer(5, room="living_room", label="Tea")
        assert created["ok"] is True
        clock["now"] = 1006.0
        await _wait_until(lambda: not living.outbound.empty())
        assert _drain_controls(living) == [{"type": "timer_alert", "label": "Tea"}]
        assert kitchen.outbound.empty()
    finally:
        await hub.timers.aclose()


async def test_hub_timer_expiry_alert_is_suppressed_when_alarm_is_armed(tmp_path, monkeypatch):
    clock = _timer_clock(monkeypatch, 1000.0)
    hub, _settings_obj = _make_hub(tmp_path)
    satellite, _ = _add_ws_satellite(hub, "living_room")
    await hub.alarm_guard._update("armed_away", connected=True)
    try:
        created = hub.timers.set_timer(5, room="living_room", label="Tea")
        assert created["ok"] is True
        clock["now"] = 1006.0
        await _wait_until(lambda: hub.timers.list_timers()["timers"] == [])
        assert satellite.outbound.empty()
    finally:
        await hub.timers.aclose()


async def test_hub_timer_expiry_uses_esphome_chime_when_no_websocket_satellite_exists(
    tmp_path, monkeypatch,
):
    clock = _timer_clock(monkeypatch, 1000.0)
    hub, settings = _make_hub(tmp_path)
    chimes = []

    async def play_announcement(room, pcm):
        chimes.append((room, pcm))
        return True

    hub.esphome = SimpleNamespace(
        connected_count=1, connected_rooms=frozenset({"kitchen"}),
        clear_timer_chimes=Mock(), play_timer_chime=play_announcement, play_announcement=play_announcement,
    )
    await hub.alarm_guard._update("disarmed", connected=True)
    try:
        hub.timers.set_timer(5, room="kitchen", label="Pasta")
        clock["now"] = 1006.0
        await _wait_until(lambda: chimes)
        assert chimes == [("kitchen", make_timer_chime(settings.timer_chime_path))]
    finally:
        await hub.timers.aclose()


class _TimerAudio:
    def __init__(self):
        self.mic_queue = asyncio.Queue()
        self.enqueued = []
        self.clear_count = 0

    def enqueue_output(self, pcm):
        self.enqueued.append(pcm)

    def clear_output(self):
        self.clear_count += 1


class _IdleSocket:
    def __init__(self, incoming):
        self.incoming = asyncio.Queue()
        for frame in incoming:
            self.incoming.put_nowait(frame)

    async def recv(self):
        if self.incoming.empty():
            await asyncio.Future()
        return self.incoming.get_nowait()


class _WakeDetector:
    def __init__(self, wake_pcm):
        self.wake_pcm = wake_pcm
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def process_pcm16(self, pcm):
        return 0.9 if pcm == self.wake_pcm else None


async def test_satellite_client_plays_timer_chime_on_timer_alert():
    wake_pcm = b"\x00\x04" * 800
    audio = _TimerAudio()
    detector = _WakeDetector(wake_pcm)
    socket = _IdleSocket([encode_control("timer_alert", label="Tea")])
    client = SatelliteClient(Settings())
    task = asyncio.create_task(client._wait_for_wake(socket, audio, detector))
    try:
        await _wait_until(lambda: audio.enqueued)
        assert audio.enqueued == [make_timer_chime()]
        assert client._timer_playing is True

        audio.mic_queue.put_nowait((wake_pcm, 1.0))
        prob, rms = await asyncio.wait_for(task, 1)
        assert prob == 0.9
        assert rms > 0
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


# ---------------------------------------------------------------------------
# Sonos favourites
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entity", [
    "media_player.living_room", "media_player.kitchen", "media_player.upstairs",
    "media_player.living_room_tv", "media_player.bedroom_tv",
])
def test_select_source_is_allowed_on_allowlisted_media_players(entity):
    assert "select_source" in ACTIONS_BY_DOMAIN["media_player"]
    decision = check_write_allowed(entity, "select_source", {"source": "Morning Jazz"})
    assert decision.allowed is True


def test_select_source_remains_prohibited_on_denied_alarm_panel_media_player():
    decision = check_write_allowed(
        "media_player.alarm_panel_tts", "select_source", {"source": "Morning Jazz"},
    )
    assert decision.allowed is False
    assert "prohibited" in decision.reason


@pytest.mark.parametrize("params", [
    None,
    {},
    {"source": ""},
    {"source": "   "},
    {"source": "Morning\nJazz"},
    {"source": "Morning\x00Jazz"},
    {"source": "x" * 121},
    {"source": 123},
    {"source": "Morning Jazz", "extra": 1},
    {"volume_level": 0.5},
])
async def test_ha_client_select_source_rejects_invalid_payloads(params):
    async with HomeAssistantClient(Settings()) as ha:
        with pytest.raises(
            SafetyError,
            match="Only a printable source name of 1 to 120 characters is accepted.",
        ):
            await ha.control_entity("media_player.living_room", "select_source", params)


@pytest.mark.parametrize("source", ["A", "Morning Jazz", "x" * 120])
async def test_ha_client_select_source_accepts_valid_source_names(source):
    async with HomeAssistantClient(Settings()) as ha:
        result = await ha.control_entity(
            "media_player.kitchen", "select_source", {"source": source},
        )
        assert result == {
            "accepted": True, "dry_run": True,
            "entity_id": "media_player.kitchen", "action": "select_source",
        }


async def test_ha_client_select_source_posts_the_expected_service_payload():
    settings = Settings(ha_url=HA_URL, ha_token=HA_TOKEN, ha_dry_run=False)
    with respx.mock(base_url=HA_URL) as router:
        route = router.post("/api/services/media_player/select_source").respond(200)
        async with HomeAssistantClient(settings) as ha:
            result = await ha.control_entity(
                "media_player.living_room_tv", "select_source", {"source": "Morning Jazz"},
            )
        assert result["dry_run"] is False
        assert result["action"] == "select_source"
        assert json.loads(route.calls.last.request.content) == {
            "entity_id": "media_player.living_room_tv", "source": "Morning Jazz",
        }


async def test_ha_client_select_source_denied_entity_never_sends_http():
    settings = Settings(ha_url=HA_URL, ha_token=HA_TOKEN, ha_dry_run=False)
    with respx.mock(base_url=HA_URL) as router:
        async with HomeAssistantClient(settings) as ha:
            with pytest.raises(SafetyError, match="prohibited"):
                await ha.control_entity(
                    "media_player.alarm_panel_tts", "select_source", {"source": "Morning Jazz"},
                )
        assert not router.calls


async def test_ha_client_get_state_preserves_sanitized_source_list_and_media_title():
    settings = Settings(ha_url=HA_URL, ha_token=HA_TOKEN, ha_dry_run=False)
    raw_sources = [
        "Morning Jazz", None, "", "Bad\nLine", 42, "A" * 100, "B" * 101,
        "Evening Chill", "Tab\tSource", "Night Drive",
        *[f"Source {index}" for index in range(10, 35)],
    ]
    expected_sources = [
        "Morning Jazz", "A" * 100, "Evening Chill", "Night Drive",
        *[f"Source {index}" for index in range(10, 30)],
    ]
    assert len(raw_sources) == 35
    with respx.mock(base_url=HA_URL) as router:
        route = router.get("/api/states/media_player.living_room").respond(200, json={
            "state": "playing",
            "attributes": {
                "source_list": raw_sources,
                "media_title": "Morning Jazz - Radio",
                "volume_level": 0.4,
                "entity_picture": "/private-token",
                "access_token": "synthetic-secret",
                "source": "raw-source-attribute",
            },
        })
        async with HomeAssistantClient(settings) as ha:
            state = await ha.get_state("media_player.living_room")
        assert route.call_count == 1
        assert state["state"] == "playing"
        assert state["attributes"] == {
            "source_list": expected_sources,
            "media_title": "Morning Jazz - Radio",
            "volume_level": 0.4,
        }
        assert len(state["attributes"]["source_list"]) == 24


@pytest.mark.parametrize(("title", "expected"), [
    ("Morning Jazz", "Morning Jazz"),
    ("T" * 120, "T" * 120),
    ("T" * 121, None),
    ("Bad\nTitle", None),
    (123, None),
])
async def test_ha_client_get_state_sanitizes_media_title(title, expected):
    settings = Settings(ha_url=HA_URL, ha_token=HA_TOKEN, ha_dry_run=False)
    with respx.mock(base_url=HA_URL) as router:
        router.get("/api/states/media_player.kitchen").respond(200, json={
            "state": "playing", "attributes": {"media_title": title},
        })
        async with HomeAssistantClient(settings) as ha:
            state = await ha.get_state("media_player.kitchen")
    if expected is None:
        assert state["attributes"] == {}
    else:
        assert state["attributes"] == {"media_title": expected}


async def test_ha_client_get_state_drops_media_metadata_on_non_media_players_and_non_lists():
    settings = Settings(ha_url=HA_URL, ha_token=HA_TOKEN, ha_dry_run=False)
    with respx.mock(base_url=HA_URL) as router:
        router.get("/api/states/light.upstairs").respond(200, json={
            "state": "on",
            "attributes": {"source_list": ["Morning Jazz"], "media_title": "Morning Jazz"},
        })
        router.get("/api/states/media_player.kitchen").respond(200, json={
            "state": "idle", "attributes": {"source_list": "Morning Jazz"},
        })
        async with HomeAssistantClient(settings) as ha:
            light_state = await ha.get_state("light.upstairs")
            media_state = await ha.get_state("media_player.kitchen")
    assert light_state["attributes"] == {}
    assert media_state["attributes"] == {}


@pytest.mark.parametrize("room", sorted(KNOWN_ROOMS))
def test_live_config_declares_source_parameter_and_timer_tools_in_every_room(room):
    config = LiveClient(Settings(default_room=room), None)._config()
    declarations = {tool.name: tool for tool in config.tools[0].function_declarations}
    assert {"timer_set", "timer_list", "timer_cancel"} <= declarations.keys()

    control = declarations["ha_control_entity"].parameters
    assert control is not None
    params = control.properties["params"]
    assert params is not None and params.properties is not None
    assert "source" in params.properties
    assert params.properties["source"].type == types.Type.STRING

    timer_set = declarations["timer_set"].parameters
    assert timer_set is not None
    assert {"duration_seconds", "label"} <= timer_set.properties.keys()
    assert list(timer_set.required or []) == ["duration_seconds"]

    timer_list = declarations["timer_list"].parameters
    assert timer_list is not None and not (timer_list.required or [])

    timer_cancel = declarations["timer_cancel"].parameters
    assert timer_cancel is not None
    assert {"timer_id", "label"} <= timer_cancel.properties.keys()
    assert not (timer_cancel.required or [])


# ---------------------------------------------------------------------------
# ESPHome configuration and bridge
# ---------------------------------------------------------------------------


def _esphome_item(*, host="192.0.2.21", port=None, noise_psk=NOISE_KEY):
    item = {"host": host, "noise_psk": noise_psk}
    if port is not None:
        item["port"] = port
    return item


def _write_satellites(path: Path, data) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_load_esphome_satellites_loads_encrypted_configs_and_hides_key_in_repr(tmp_path):
    path = tmp_path / "esphome_satellites.json"
    _write_satellites(path, {
        "living_room": _esphome_item(host="192.0.2.21"),
        "kitchen": _esphome_item(host="esp-kitchen.local", port=6054),
    })
    configs = load_esphome_satellites(path)
    assert set(configs) == {"living_room", "kitchen"}
    assert configs["living_room"].host == "192.0.2.21"
    assert configs["living_room"].port == 6053
    assert configs["living_room"].noise_psk == NOISE_KEY
    assert configs["kitchen"] == EsphomeSatelliteConfig(
        host="esp-kitchen.local", port=6054, noise_psk=NOISE_KEY,
    )
    assert NOISE_KEY not in repr(configs["kitchen"])
    assert NOISE_KEY not in str(configs["kitchen"])


def test_load_esphome_satellites_missing_file_is_empty(tmp_path):
    assert load_esphome_satellites(tmp_path / "missing.json") == {}


@pytest.mark.parametrize(("item", "match"), [
    ({"host": "192.0.2.21"}, "requires a host and Noise key"),
    ({"noise_psk": NOISE_KEY}, "requires a host and Noise key"),
    ({"host": "192.0.2.21", "noise_psk": ""}, "base64-encoded 32-byte Noise key"),
    ({"host": "192.0.2.21", "noise_psk": None}, "base64-encoded 32-byte Noise key"),
    ({"host": "192.0.2.21", "noise_psk": 123}, "base64-encoded 32-byte Noise key"),
    ({"host": "192.0.2.21", "noise_psk": "short"}, "base64-encoded 32-byte Noise key"),
    ({"host": "192.0.2.21", "noise_psk": "!" * 44}, "base64-encoded 32-byte Noise key"),
    (
        {"host": "192.0.2.21", "noise_psk": base64.b64encode(b"x" * 31).decode("ascii")},
        "base64-encoded 32-byte Noise key",
    ),
    (
        {"host": "192.0.2.21", "noise_psk": base64.b64encode(b"x" * 33).decode("ascii")},
        "base64-encoded 32-byte Noise key",
    ),
])
def test_load_esphome_satellites_rejects_missing_or_invalid_noise_keys(tmp_path, item, match):
    path = tmp_path / "esphome_satellites.json"
    _write_satellites(path, {"living_room": item})
    with pytest.raises(ValueError, match=match):
        load_esphome_satellites(path)


def test_load_esphome_satellites_never_leaks_the_noise_key_in_errors(tmp_path, caplog):
    raw_key = b"LEAKCANARY" + bytes(range(21))
    assert len(raw_key) == 31
    encoded = base64.b64encode(raw_key).decode("ascii")
    assert len(encoded) == 44
    path = tmp_path / "esphome_satellites.json"
    _write_satellites(path, {"living_room": _esphome_item(noise_psk=encoded)})
    with pytest.raises(ValueError) as exc_info:
        load_esphome_satellites(path)
    message = str(exc_info.value)
    assert message == "ESPHome requires a base64-encoded 32-byte Noise key."
    assert encoded not in message
    assert "LEAKCANARY" not in message
    assert encoded not in caplog.text and "LEAKCANARY" not in caplog.text


@pytest.mark.parametrize(("room", "match"), [
    ("attic", "Unknown room"),
    ("Living_Room", "room keys must be canonical"),
    ("LIVING_ROOM", "room keys must be canonical"),
    ("living room", "Unknown room"),
])
def test_load_esphome_satellites_rejects_unknown_or_noncanonical_rooms(tmp_path, room, match):
    path = tmp_path / "esphome_satellites.json"
    _write_satellites(path, {room: _esphome_item()})
    with pytest.raises(ValueError, match=match):
        load_esphome_satellites(path)


@pytest.mark.parametrize("host", [
    "", "bad host", "http://192.0.2.21", "192.0.2.21/path", "esp\nhost",
    "a" * 254, None, 123,
])
def test_load_esphome_satellites_rejects_invalid_hostnames(tmp_path, host):
    path = tmp_path / "esphome_satellites.json"
    _write_satellites(path, {"living_room": _esphome_item(host=host)})
    with pytest.raises(ValueError, match="Invalid ESPHome host"):
        load_esphome_satellites(path)


@pytest.mark.parametrize("port", [0, 65_536, -1, True, False, 6053.0, "6053", None])
def test_load_esphome_satellites_rejects_invalid_ports(tmp_path, port):
    path = tmp_path / "esphome_satellites.json"
    item = _esphome_item()
    item["port"] = port  # Explicit null must not fall back to the default port.
    _write_satellites(path, {"living_room": item})
    with pytest.raises(ValueError, match="Invalid ESPHome port"):
        load_esphome_satellites(path)


def test_load_esphome_satellites_rejects_extra_fields_bad_json_and_duplicate_keys(tmp_path):
    path = tmp_path / "esphome_satellites.json"
    extra = _esphome_item()
    extra["password"] = "not-allowed"
    _write_satellites(path, {"living_room": extra})
    with pytest.raises(ValueError, match="requires a host and Noise key"):
        load_esphome_satellites(path)

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid ESPHome satellite JSON"):
        load_esphome_satellites(path)

    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a room mapping"):
        load_esphome_satellites(path)

    path.write_text(
        '{"living_room": ' + json.dumps(_esphome_item()) + ", "
        + '"living_room": ' + json.dumps(_esphome_item()) + "}",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate key"):
        load_esphome_satellites(path)


def test_settings_rejects_debug_log_colliding_with_esphome_satellites_path(tmp_path):
    debug = tmp_path / "trace.jsonl"
    for colliding in (debug, tmp_path / "trace.jsonl.1"):
        with pytest.raises(
            ValidationError, match="cannot collide with the ESPHome satellite configuration",
        ):
            Settings(debug_log_path=debug, esphome_satellites_path=colliding)


def test_settings_accepts_distinct_debug_and_esphome_satellites_paths(tmp_path):
    debug = tmp_path / "debug.jsonl"
    esphome = tmp_path / "esphome.json"
    settings = Settings(debug_log_path=debug, esphome_satellites_path=esphome)
    assert settings.debug_log_path == debug
    assert settings.esphome_satellites_path == esphome


def _expected_resample_24k_to_16k(pcm24: bytes) -> bytes:
    samples = np.frombuffer(pcm24, dtype="<i2")
    return soxr.resample(samples, PLAY_RATE, MIC_RATE, quality="HQ").astype("<i2").tobytes()


def _ramp_pcm24(frames: int) -> bytes:
    samples = np.rint(
        12000 * np.sin(2 * np.pi * 440 * np.arange(frames) / PLAY_RATE),
    ).astype("<i2")
    return samples.tobytes()


def test_esphome_bridge_feed_mic_updates_speech_time_and_drops_oldest_when_full(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(
        esphome_bridge, "time", SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    bridge = EsphomeAudioBridge(lambda _: None, lambda _event, _data: None, vad_rms=90.0)
    assert bridge.last_speech_time() == 100.0

    voiced = np.full(800, 1024, dtype="<i2").tobytes()
    silence = b"\x00" * len(voiced)
    bridge.feed_mic(silence, 101.0)
    assert bridge.last_speech_time() == 100.0
    bridge.feed_mic(voiced, 200.0)
    assert bridge.last_speech_time() == 200.0
    assert bridge.mic_queue.get_nowait() == (silence, 101.0)
    assert bridge.mic_queue.get_nowait() == (voiced, 200.0)

    for invalid in (b"", b"\x00", b"\x00\x01\x02", b"\x00" * (2 * MIC_RATE + 2)):
        bridge.feed_mic(invalid, 300.0)
    assert bridge.mic_queue.empty()
    assert bridge.last_speech_time() == 200.0

    for index in range(70):
        bridge.feed_mic(b"\x00\x00", 300.0 + index)
    assert bridge.mic_queue.qsize() == 60
    remaining = []
    while not bridge.mic_queue.empty():
        remaining.append(bridge.mic_queue.get_nowait())
    assert [timestamp for _, timestamp in remaining] == [
        300.0 + index for index in range(10, 70)
    ]
    assert bridge.last_speech_time() == 200.0


async def test_esphome_bridge_enqueue_output_resamples_chunks_emits_events_and_sets_echo(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(
        esphome_bridge, "time", SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    sent_audio = []
    events = []
    bridge = EsphomeAudioBridge(
        sent_audio.append, lambda event, data: events.append((event, data)),
    )
    pcm24 = _ramp_pcm24(1600)
    expected = _expected_resample_24k_to_16k(pcm24)
    bridge.enqueue_output(pcm24)
    task = bridge._output_task
    assert task is not None
    bridge.finish_response()
    await asyncio.wait_for(task, 2)

    assert events == [
        (Event.VOICE_ASSISTANT_TTS_STREAM_START, None),
        (Event.VOICE_ASSISTANT_TTS_STREAM_END, None),
    ]
    assert sent_audio
    assert all(len(chunk) <= 1024 and len(chunk) % 2 == 0 for chunk in sent_audio)
    assert b"".join(sent_audio) == expected
    assert len(expected) == round(len(pcm24) / 2 * MIC_RATE / PLAY_RATE) * 2
    assert not bridge._outbound
    assert bridge._output_task is None
    assert bridge._streaming is False

    playback_until = 100.0 + len(sent_audio[-1]) / (2 * MIC_RATE)
    assert bridge.is_playback_echo(100.0) is True
    assert bridge.is_playback_echo(playback_until + 0.15) is True
    assert bridge.is_playback_echo(playback_until + 0.17) is False
    clock["now"] = playback_until + 1.0
    assert not bridge.output_pending()


async def test_esphome_bridge_clear_output_drops_queued_audio_and_ends_stream(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(
        esphome_bridge, "time", SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    sent_audio = []
    events = []
    first_chunk = asyncio.Event()

    def send_audio(chunk):
        sent_audio.append(chunk)
        first_chunk.set()

    bridge = EsphomeAudioBridge(
        send_audio, lambda event, data: events.append((event, data)),
    )
    bridge.enqueue_output(_ramp_pcm24(4800))
    task = bridge._output_task
    assert task is not None
    await asyncio.wait_for(first_chunk.wait(), 1)
    await asyncio.sleep(0)
    assert events == [(Event.VOICE_ASSISTANT_TTS_STREAM_START, None)]
    assert len(bridge._outbound) > 0

    bridge.clear_output()
    await asyncio.gather(task, return_exceptions=True)

    assert len(sent_audio) == 1
    assert not bridge._outbound
    assert bridge._output_task is None
    assert bridge._streaming is False
    assert bridge._playback_until == 0.0
    assert not bridge.output_pending()
    assert events == [
        (Event.VOICE_ASSISTANT_TTS_STREAM_START, None),
        (Event.VOICE_ASSISTANT_TTS_STREAM_END, None),
    ]


async def test_esphome_bridge_play_timer_chime_emits_ordered_events_and_chunks(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(
        esphome_bridge, "time", SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    sent_audio = []
    events = []
    bridge = EsphomeAudioBridge(
        sent_audio.append, lambda event, data: events.append((event, data)),
    )
    pcm24 = _ramp_pcm24(1600)
    expected = _expected_resample_24k_to_16k(pcm24)
    await asyncio.wait_for(bridge.play_timer_chime(pcm24), 2)

    assert events == [
        (Event.VOICE_ASSISTANT_RUN_START, None),
        (Event.VOICE_ASSISTANT_TTS_STREAM_START, None),
        (Event.VOICE_ASSISTANT_TTS_STREAM_END, None),
        (Event.VOICE_ASSISTANT_RUN_END, None),
    ]
    assert sent_audio
    assert all(len(chunk) <= 1024 and len(chunk) % 2 == 0 for chunk in sent_audio)
    assert b"".join(sent_audio) == expected
    assert bridge.playing_timer is False
    assert bridge._running is False


async def test_esphome_bridge_timer_chime_skips_when_busy_or_alarm_locked():
    allowed = {"ok": False}
    events = []
    audio = []
    bridge = EsphomeAudioBridge(
        audio.append, lambda event, data: events.append((event, data)),
        alarm_allows=lambda: allowed["ok"],
    )
    pcm24 = _ramp_pcm24(240)
    assert bridge.start_session() is False
    assert events == []
    await bridge.play_timer_chime(pcm24)
    assert events == [] and audio == []

    allowed["ok"] = True
    assert bridge.start_session() is True
    assert events == [
        (Event.VOICE_ASSISTANT_RUN_START, None),
        (Event.VOICE_ASSISTANT_STT_START, None),
    ]
    events.clear()
    await bridge.play_timer_chime(pcm24)
    assert events == [] and audio == []
    bridge.end_run()
    assert events == [(Event.VOICE_ASSISTANT_RUN_END, None)]


# ---------------------------------------------------------------------------
# ESPHome manager + VoiceHubServer
# ---------------------------------------------------------------------------


class _FakeAPIClient:
    def __init__(self, host, port, *, password=None, noise_psk=None):
        self.host = host
        self.port = port
        self.password = password
        self.noise_psk = noise_psk
        self.events = []
        self.audio = []
        self.handlers = {}
        self.unsubscribed = False
        self.disconnected = False

    def send_voice_assistant_audio(self, data):
        self.audio.append(data)

    def send_voice_assistant_event(self, event, data):
        self.events.append((event, data))

    def subscribe_voice_assistant(self, *, handle_start, handle_stop, handle_audio):
        self.handlers = {
            "start": handle_start, "stop": handle_stop, "audio": handle_audio,
        }
        return self._unsubscribe

    def _unsubscribe(self):
        self.unsubscribed = True

    async def disconnect(self):
        self.disconnected = True


class _FakeReconnectLogic:
    def __init__(self, *, client, on_connect, on_disconnect, allow_plaintext_fallback):
        self.client = client
        self.on_connect = on_connect
        self.on_disconnect = on_disconnect
        self.allow_plaintext_fallback = allow_plaintext_fallback
        self.stopped = False

    async def start(self):
        await self.on_connect()

    async def stop(self):
        self.stopped = True


def _patch_esphome_transport(monkeypatch):
    clients = []
    reconnects = []

    def api_factory(*args, **kwargs):
        client = _FakeAPIClient(*args, **kwargs)
        clients.append(client)
        return client

    def reconnect_factory(**kwargs):
        reconnect = _FakeReconnectLogic(**kwargs)
        reconnects.append(reconnect)
        return reconnect

    monkeypatch.setattr(esphome_bridge, "APIClient", api_factory)
    monkeypatch.setattr(esphome_bridge, "ReconnectLogic", reconnect_factory)
    return clients, reconnects


def _esphome_config(host="192.0.2.21", port=6053) -> EsphomeSatelliteConfig:
    return EsphomeSatelliteConfig(host=host, port=port, noise_psk=NOISE_KEY)


async def test_esphome_handle_start_fails_closed_with_error_and_run_end_when_alarm_locked(
    tmp_path, monkeypatch,
):
    clients, reconnects = _patch_esphome_transport(monkeypatch)
    hub, _settings_obj = _make_hub(tmp_path)
    manager = EsphomeSatelliteManager({"kitchen": _esphome_config()}, hub)
    hub.esphome = manager
    try:
        await manager.start()
        assert manager.connected_count == 1
        peer = manager._peers["kitchen"]
        client = clients[0]
        assert peer.connected is True
        assert client.host == "192.0.2.21" and client.port == 6053
        assert client.noise_psk == NOISE_KEY
        assert reconnects[0].allow_plaintext_fallback is False
        assert hub.alarm_allows() is False

        handle_start = client.handlers["start"]
        result = await handle_start("conv-1", 0, SimpleNamespace(), None)
        assert result == 0
        assert client.events == [
            (
                Event.VOICE_ASSISTANT_ERROR,
                {"code": "wake-denied", "message": "Voice session unavailable."},
            ),
            (Event.VOICE_ASSISTANT_RUN_END, None),
        ]
        assert not any(event == Event.VOICE_ASSISTANT_RUN_START for event, _ in client.events)
        assert hub._session_task is None
        assert hub._active is None
    finally:
        await manager.aclose()
        await hub.timers.aclose()


async def test_esphome_handle_start_disarmed_runs_live_with_room_audio_and_events(
    tmp_path, monkeypatch,
):
    clients, _reconnects = _patch_esphome_transport(monkeypatch)
    hub, _settings_obj = _make_hub(tmp_path)
    manager = EsphomeSatelliteManager({"living_room": _esphome_config()}, hub)
    hub.esphome = manager
    await hub.alarm_guard._update("disarmed", connected=True)
    captured = {}
    started = asyncio.Event()
    release = asyncio.Event()
    uplink_pcm = np.full(800, 1024, dtype="<i2").tobytes()

    async def fake_run_session(self, *, audio=None, ignore_voice_before_ts=0.0):
        captured["room"] = self.settings.default_room
        config = self._config()
        captured["tools"] = {tool.name for tool in config.tools[0].function_declarations}
        captured["instruction"] = config.system_instruction
        captured["ignore_voice_before_ts"] = ignore_voice_before_ts
        captured["audio_type"] = type(audio).__name__
        started.set()
        chunk, timestamp = await asyncio.wait_for(audio.mic_queue.get(), 1)
        captured["pcm"] = chunk
        captured["timestamp"] = timestamp
        await release.wait()
        return True

    monkeypatch.setattr(LiveClient, "run_session", fake_run_session)
    try:
        await manager.start()
        client = clients[0]
        handle_start = client.handlers["start"]
        handle_audio = client.handlers["audio"]

        before_start = time.monotonic()
        result = await handle_start("conv-2", 0, SimpleNamespace(), None)
        after_start = time.monotonic()
        assert result == 0
        assert client.events == [
            (Event.VOICE_ASSISTANT_RUN_START, None),
            (Event.VOICE_ASSISTANT_STT_START, None),
        ]
        await asyncio.wait_for(started.wait(), 1)
        assert hub._session_task is not None
        assert hub._active is not None and hub._active.room == "living_room"

        await handle_audio(uplink_pcm)
        await _wait_until(lambda: "pcm" in captured)
        assert captured["pcm"] == uplink_pcm
        assert isinstance(captured["timestamp"], float)
        assert captured["audio_type"] == "EsphomeAudioBridge"
        assert captured["room"] == "living_room"
        assert captured["tools"].isdisjoint(OFFICE_ONLY_TOOLS)
        assert "Office Gmail and Google Calendar tools" not in captured["instruction"]
        assert captured["ignore_voice_before_ts"] == pytest.approx(
            (before_start + after_start) / 2, abs=after_start - before_start + 0.01,
        )
        assert hub._active is not None

        session_task = hub._session_task
        release.set()
        await asyncio.wait_for(session_task, 1)
        await _wait_until(lambda: hub._active is None and hub._session_task is None)
        assert client.events == [
            (Event.VOICE_ASSISTANT_RUN_START, None),
            (Event.VOICE_ASSISTANT_STT_START, None),
            (Event.VOICE_ASSISTANT_RUN_END, None),
        ]
        assert client.audio == []
    finally:
        release.set()
        if hub._session_task is not None:
            hub._session_task.cancel()
            await asyncio.gather(hub._session_task, return_exceptions=True)
        await manager.aclose()
        await hub.timers.aclose()


@pytest.mark.parametrize(("ws_rms", "esp_rms", "winner"), [
    (300.0, 50.0, "ws"),
    (50.0, 300.0, "esp"),
])
async def test_hub_unified_arbitration_between_esphome_and_websocket_uses_rms(
    tmp_path, monkeypatch, ws_rms, esp_rms, winner,
):
    clients, _reconnects = _patch_esphome_transport(monkeypatch)
    hub, _settings_obj = _make_hub(tmp_path, hub_arbitration_ms=80)
    manager = EsphomeSatelliteManager({"kitchen": _esphome_config()}, hub)
    hub.esphome = manager
    ws_satellite, _ = _add_ws_satellite(hub, "living_room")
    await hub.alarm_guard._update("disarmed", connected=True)

    started_rooms = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def fake_run_session(self, *, audio=None, ignore_voice_before_ts=0.0):
        started_rooms.append(self.settings.default_room)
        started.set()
        await release.wait()
        return True

    monkeypatch.setattr(LiveClient, "run_session", fake_run_session)
    try:
        await manager.start()
        peer = manager._peers["kitchen"]
        client = clients[0]

        esp_task = asyncio.create_task(
            hub.request_esphome_wake("kitchen", peer.bridge, rms=esp_rms),
        )
        await _wait_until(lambda: len(hub._candidates) == 1)
        hub._wake(ws_satellite, ws_rms)
        assert len(hub._candidates) == 2
        assert hub._arbitration_task is not None

        await asyncio.wait_for(started.wait(), 1)
        esp_won = await asyncio.wait_for(esp_task, 1)
        assert hub._candidates == {}
        assert hub._arbitration_task is None

        if winner == "ws":
            assert esp_won is False
            assert started_rooms == ["living_room"]
            assert ws_satellite.bridge is not None
            assert _drain_controls(ws_satellite) == [
                {"type": "session_start", "play_chime": True},
            ]
            assert client.events == []
            assert hub._active is ws_satellite
        else:
            assert esp_won is True
            assert started_rooms == ["kitchen"]
            assert ws_satellite.bridge is None
            assert _drain_controls(ws_satellite) == [
                {"type": "session_denied", "reason": "lost_arbitration"},
            ]
            assert client.events == [
                (Event.VOICE_ASSISTANT_RUN_START, None),
                (Event.VOICE_ASSISTANT_STT_START, None),
            ]
            assert hub._active is not None and hub._active.room == "kitchen"

        session_task = hub._session_task
        assert session_task is not None
        release.set()
        await asyncio.wait_for(session_task, 1)
        await _wait_until(lambda: hub._active is None and hub._session_task is None)
    finally:
        release.set()
        if hub._session_task is not None:
            hub._session_task.cancel()
            await asyncio.gather(hub._session_task, return_exceptions=True)
        await manager.aclose()
        await hub.timers.aclose()


async def test_esphome_alarm_arming_mid_session_cancels_clears_output_and_sends_run_end(
    tmp_path, monkeypatch,
):
    clients, _reconnects = _patch_esphome_transport(monkeypatch)
    hub, _settings_obj = _make_hub(tmp_path)
    manager = EsphomeSatelliteManager({"kitchen": _esphome_config()}, hub)
    hub.esphome = manager
    await hub.alarm_guard._update("disarmed", connected=True)

    started = asyncio.Event()
    cancelled = asyncio.Event()
    tts_pcm24 = _ramp_pcm24(4800)

    async def fake_run_session(self, *, audio=None, ignore_voice_before_ts=0.0):
        started.set()
        audio.enqueue_output(tts_pcm24)
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(LiveClient, "run_session", fake_run_session)
    try:
        await manager.start()
        peer = manager._peers["kitchen"]
        client = clients[0]
        handle_start = client.handlers["start"]

        result = await handle_start("conv-3", 0, SimpleNamespace(), None)
        assert result == 0
        await asyncio.wait_for(started.wait(), 1)
        await _wait_until(
            lambda: len(client.audio) >= 1
            and any(event == Event.VOICE_ASSISTANT_TTS_STREAM_START for event, _ in client.events),
        )
        session_task = hub._session_task
        assert session_task is not None
        assert hub._active is not None and hub._active.room == "kitchen"
        assert peer.bridge.output_pending()
        audio_before = len(client.audio)

        await hub.alarm_guard._update("armed_away", connected=True)
        assert hub.alarm_allows() is False
        await asyncio.wait_for(cancelled.wait(), 1)
        await asyncio.gather(session_task, return_exceptions=True)
        await _wait_until(lambda: hub._active is None and hub._session_task is None)
        await asyncio.sleep(0.05)

        assert len(client.audio) == audio_before
        assert not peer.bridge.output_pending()
        assert not peer.bridge._outbound
        assert peer.bridge._output_task is None
        assert peer.bridge._playback_until == 0.0
        assert peer.bridge._running is False
        event_names = [event for event, _ in client.events]
        assert event_names[:2] == [
            Event.VOICE_ASSISTANT_RUN_START,
            Event.VOICE_ASSISTANT_STT_START,
        ]
        assert event_names[-1] == Event.VOICE_ASSISTANT_RUN_END
        assert event_names.count(Event.VOICE_ASSISTANT_RUN_END) == 1
        assert event_names.count(Event.VOICE_ASSISTANT_TTS_STREAM_END) == 1
        assert event_names.index(Event.VOICE_ASSISTANT_TTS_STREAM_END) < event_names.index(
            Event.VOICE_ASSISTANT_RUN_END,
        )
        assert Event.VOICE_ASSISTANT_ERROR not in event_names
    finally:
        if hub._session_task is not None:
            hub._session_task.cancel()
            await asyncio.gather(hub._session_task, return_exceptions=True)
        await manager.aclose()
        await hub.timers.aclose()
