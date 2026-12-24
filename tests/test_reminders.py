"""Comprehensive deterministic tests for reminders, announcements, notifications and timers."""

import asyncio
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import ValidationError

from ha_voice import hub_server, live_client, reminders, tts
from ha_voice.alarm_guard import AlarmGuard
from ha_voice.audio import PLAY_RATE
from ha_voice.config import Settings
from ha_voice.ha_client import HomeAssistantClient
from ha_voice.house_config import HouseConfig
from ha_voice.hub_server import VoiceHubServer, _Satellite
from ha_voice.live_client import LiveClient
from ha_voice.policy import REMINDER_ACTION_TOOLS, authorize_action, tools_for_room
from ha_voice.reminders import MAX_DELAY, ReminderInfo, ReminderManager
from ha_voice.satellite_client import SatelliteClient
from ha_voice.satellite_protocol import (
    AUDIO_ANNOUNCEMENT,
    decode_control,
    encode_control,
    pack_audio,
    unpack_audio,
)
from ha_voice.timers import TimerInfo
from ha_voice.tts import MAX_ANNOUNCEMENT_PCM_BYTES, announcement_pcm, synthesize_announcement
from ha_voice.voice_id import VoiceVerdict
from ha_voice.wake_word import make_timer_chime

ROLES = {"alex": "admin", "sam": "household"}
PHONE = "notify.mobile_app_phone"
TABLET = "notify.mobile_app_tablet"
WATCH = "notify.mobile_app_watch"
GAP_BYTES = bytes(PLAY_RATE * 2 * 180 // 1000)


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
        "reminders_path": tmp_path / "reminders.json",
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


def _patch_clock(monkeypatch, module, clock: dict[str, datetime]) -> None:
    class ClockDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = clock["now"]
            return value.astimezone(tz) if tz is not None else value.replace(tzinfo=None)

    monkeypatch.setattr(module, "datetime", ClockDateTime)


def _row(
    reminder_id: str = "a" * 32,
    *,
    message: str = "Stretch",
    room: str = "living_room",
    speaker: str = "Alex",
    due_at_utc: str = "2026-01-15T11:55:00+00:00",
    repeat: str = "none",
    local_time: str = "11:55:00",
) -> dict:
    return {
        "reminder_id": reminder_id,
        "message": message,
        "room": room,
        "speaker": speaker,
        "due_at_utc": due_at_utc,
        "repeat": repeat,
        "local_time": local_time,
    }


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(json.dumps(rows), encoding="utf-8")


def _write_house_config(path: Path, **overrides) -> Path:
    data = {
        "write_entities": ["light.living_room", "media_player.living_room"],
        "read_entities": ["light.living_room", "media_player.living_room"],
        "timezone": "Europe/London",
        "reminder_notify_service": PHONE,
        "speaker_notify_services": {"Alex": TABLET, "Sam": WATCH},
    }
    data.update(overrides)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# ReminderManager
# ---------------------------------------------------------------------------


async def test_reminder_set_list_sort_room_all_and_filtering(tmp_path, monkeypatch):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    manager = ReminderManager(tmp_path / "reminders.json")
    try:
        first = manager.set_reminder("Stretch", room="living_room", speaker="Alex", in_seconds=300)
        all_rooms = manager.set_reminder("Take tea", room="all", speaker="Sam", in_seconds=600)
        kitchen = manager.set_reminder(
            "Call", room="kitchen", speaker="Alex", in_seconds=60, repeat="daily",
        )
        assert first["ok"] is True
        assert first["room"] == "living_room"
        assert first["due_at_local"] == "2026-01-15T12:05:00+00:00"
        assert all_rooms["room"] == "all"
        assert all_rooms["due_at_local"] == "2026-01-15T12:10:00+00:00"
        assert kitchen["repeat"] == "daily"

        listed = manager.list_reminders()["reminders"]
        assert [item["reminder_id"] for item in listed] == [
            kitchen["reminder_id"], first["reminder_id"], all_rooms["reminder_id"],
        ]
        assert [item["remaining_seconds"] for item in listed] == [60, 300, 600]
        assert all(
            set(item) == {
                "reminder_id", "message", "room", "due_at_local", "repeat", "remaining_seconds",
            }
            for item in listed
        )
        assert [item["reminder_id"] for item in manager.list_reminders(room="all")["reminders"]] == [
            all_rooms["reminder_id"],
        ]
        assert [item["reminder_id"] for item in manager.list_reminders(room="LIVING_ROOM")["reminders"]] == [
            first["reminder_id"],
        ]
        assert manager.list_reminders(room="attic") == {
            "ok": False, "error": "Unknown reminder room.",
        }
    finally:
        await manager.aclose()


@pytest.mark.parametrize(("at_iso", "expected_local", "expected_utc"), [
    (
        "2026-07-01T09:00:00",
        "2026-07-01T09:00:00+01:00",
        "2026-07-01T08:00:00+00:00",
    ),
    (
        "2026-07-01 09:30:00",
        "2026-07-01T09:30:00+01:00",
        "2026-07-01T08:30:00+00:00",
    ),
    (
        "2026-07-01T10:00:00+00:00",
        "2026-07-01T11:00:00+01:00",
        "2026-07-01T10:00:00+00:00",
    ),
    (
        "2026-01-16T09:00:00Z",
        "2026-01-16T09:00:00+00:00",
        "2026-01-16T09:00:00+00:00",
    ),
])
async def test_reminder_set_at_iso_naive_and_aware_in_london(
    tmp_path, monkeypatch, at_iso, expected_local, expected_utc,
):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    path = tmp_path / "reminders.json"
    manager = ReminderManager(path)
    try:
        result = manager.set_reminder("Stretch", room="kitchen", at_iso=at_iso)
        assert result["ok"] is True
        assert result["due_at_local"] == expected_local
        rows = json.loads(path.read_text(encoding="utf-8"))
        assert rows[0]["due_at_utc"] == expected_utc
    finally:
        await manager.aclose()


@pytest.mark.parametrize(("fields", "error"), [
    (
        {"in_seconds": 60, "at_iso": "2026-01-16T09:00:00"},
        "Specify a valid repeat mode and exactly one reminder time.",
    ),
    ({}, "Specify a valid repeat mode and exactly one reminder time."),
    (
        {"in_seconds": 60, "repeat": "yearly"},
        "Specify a valid repeat mode and exactly one reminder time.",
    ),
    ({"in_seconds": 0}, "Expected a known room and a reminder time within the next 365 days."),
    ({"in_seconds": -5}, "Expected a known room and a reminder time within the next 365 days."),
    ({"in_seconds": MAX_DELAY + 1}, "Expected a known room and a reminder time within the next 365 days."),
    ({"in_seconds": True}, "Expected a known room and a reminder time within the next 365 days."),
    ({"in_seconds": 1.5}, "Expected a known room and a reminder time within the next 365 days."),
    ({"in_seconds": "60"}, "Expected a known room and a reminder time within the next 365 days."),
    (
        {"at_iso": "2026-01-15T11:59:59"},
        "Expected a known room and a reminder time within the next 365 days.",
    ),
    (
        {"at_iso": "2026-01-15T12:00:00"},
        "Expected a known room and a reminder time within the next 365 days.",
    ),
    (
        {"at_iso": "2027-01-15T12:00:01"},
        "Expected a known room and a reminder time within the next 365 days.",
    ),
    (
        {"at_iso": "not-a-date"},
        "Expected a known room and a reminder time within the next 365 days.",
    ),
    (
        {"in_seconds": 60, "room": "attic"},
        "Expected a known room and a reminder time within the next 365 days.",
    ),
])
async def test_reminder_set_rejects_invalid_times_rooms_and_repeat(
    tmp_path, monkeypatch, fields, error,
):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    manager = ReminderManager(tmp_path / "reminders.json")
    kwargs = dict(fields)
    room = kwargs.pop("room", "living_room")
    try:
        result = manager.set_reminder("Test", room=room, **kwargs)
        assert result == {"ok": False, "error": error}
        assert manager.list_reminders()["reminders"] == []
    finally:
        await manager.aclose()


@pytest.mark.parametrize("message", ["", "   ", "\x00\n\t", 123])
async def test_reminder_set_rejects_empty_or_unprintable_messages(tmp_path, monkeypatch, message):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    manager = ReminderManager(tmp_path / "reminders.json")
    try:
        assert manager.set_reminder(message, room="living_room", in_seconds=60) == {
            "ok": False, "error": "Expected reminder text and an optional speaker name.",
        }
    finally:
        await manager.aclose()


async def test_reminder_capacity_limit_and_invalid_manager_config(tmp_path, monkeypatch):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    manager = ReminderManager(tmp_path / "reminders.json", max_reminders=2)
    try:
        assert manager.set_reminder("One", room="living_room", in_seconds=60)["ok"] is True
        assert manager.set_reminder("Two", room="living_room", in_seconds=120)["ok"] is True
        assert manager.set_reminder("Three", room="living_room", in_seconds=180) == {
            "ok": False, "error": "Reminder limit reached.",
        }
    finally:
        await manager.aclose()
    for kwargs in ({"max_reminders": 0}, {"missed_grace_seconds": -1}):
        with pytest.raises(ValueError, match="Invalid reminder capacity or grace period"):
            ReminderManager(tmp_path / "other.json", **kwargs)


async def test_reminder_cancel_by_id_query_ambiguity_and_errors(tmp_path, monkeypatch):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    manager = ReminderManager(tmp_path / "reminders.json")
    try:
        medicine = manager.set_reminder("Take medicine", room="living_room", in_seconds=60)
        plants = manager.set_reminder("Water plants", room="living_room", in_seconds=120)
        dog = manager.set_reminder("Walk the dog", room="kitchen", in_seconds=180)
        cat = manager.set_reminder("Walk the cat", room="all", in_seconds=240)

        assert manager.cancel_reminder(reminder_id=medicine["reminder_id"]) == {
            "ok": True, "reminder_id": medicine["reminder_id"],
        }
        assert manager.cancel_reminder(query="  WATER  ") == {
            "ok": True, "reminder_id": plants["reminder_id"],
        }
        assert manager.cancel_reminder(query="walk") == {
            "ok": False, "error": "Multiple reminders match; specify the reminder ID.",
        }
        assert manager.cancel_reminder(query="walk", room="kitchen") == {
            "ok": True, "reminder_id": dog["reminder_id"],
        }
        assert manager.cancel_reminder(query="walk") == {
            "ok": True, "reminder_id": cat["reminder_id"],
        }
        assert manager.cancel_reminder(query="walk") == {
            "ok": False, "error": "No matching reminder found.",
        }
        assert manager.cancel_reminder(reminder_id="f" * 32) == {
            "ok": False, "error": "No matching reminder found.",
        }
        assert manager.cancel_reminder() == {
            "ok": False, "error": "Specify a reminder ID or message to search for.",
        }
        assert manager.cancel_reminder(reminder_id=123) == {
            "ok": False, "error": "Expected a reminder ID.",
        }
        assert manager.cancel_reminder(query="   ") == {
            "ok": False, "error": "Specify a reminder ID or message to search for.",
        }
        assert manager.cancel_reminder(query=123) == {
            "ok": False, "error": "Specify a reminder ID or message to search for.",
        }
        assert manager.cancel_reminder(query="walk", room="attic") == {
            "ok": False, "error": "Unknown reminder room.",
        }
        assert manager.list_reminders()["reminders"] == []
    finally:
        await manager.aclose()


async def test_reminder_persistence_restart_and_atomic_write(tmp_path, monkeypatch):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    path = tmp_path / "reminders.json"
    replace_calls = []
    real_replace = reminders.os.replace

    def spy_replace(src, dst):
        replace_calls.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(reminders.os, "replace", spy_replace)
    first = ReminderManager(path)
    created = first.set_reminder(
        "Stretch", room="all", speaker="Sam", in_seconds=120, repeat="daily",
    )
    assert created["ok"] is True
    assert replace_calls and replace_calls[-1][1] == path
    assert replace_calls[-1][0].name.endswith(".reminders.tmp")
    assert not list(tmp_path.glob("*.reminders.tmp"))
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert rows == [{
        "reminder_id": created["reminder_id"],
        "message": "Stretch",
        "room": "all",
        "speaker": "Sam",
        "due_at_utc": "2026-01-15T12:02:00+00:00",
        "repeat": "daily",
        "local_time": "12:02:00",
    }]
    await first.aclose()

    second = ReminderManager(path)
    await second.start()
    try:
        listed = second.list_reminders()["reminders"]
        assert len(listed) == 1
        assert listed[0] == {
            "reminder_id": created["reminder_id"],
            "message": "Stretch",
            "room": "all",
            "due_at_local": "2026-01-15T12:02:00+00:00",
            "repeat": "daily",
            "remaining_seconds": 120,
        }
    finally:
        await second.aclose()


@pytest.mark.parametrize("content", [
    b"{not json",
    b'{"not": "a list"}',
    b"[" + b" " * (256 * 1024 + 10),
])
async def test_reminder_store_corrupt_or_oversized_is_tolerated(
    tmp_path, monkeypatch, caplog, content,
):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    path = tmp_path / "reminders.json"
    path.write_bytes(content)
    manager = ReminderManager(path)
    with caplog.at_level(logging.WARNING, logger="ha_voice.reminders"):
        await manager.start()
    try:
        assert manager.list_reminders() == {"reminders": []}
        created = manager.set_reminder("Fresh", room="living_room", in_seconds=60)
        assert created["ok"] is True
    finally:
        await manager.aclose()
    assert "Reminder store could not be loaded" in caplog.text


async def test_due_reminder_within_grace_fires_once_and_persists_before_callback(
    tmp_path, monkeypatch,
):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    path = tmp_path / "reminders.json"
    _write_rows(path, [_row()])
    seen = []
    done = asyncio.Event()
    state = {}
    manager = None

    async def on_due(reminder):
        seen.append(reminder)
        state["rows"] = json.loads(path.read_text(encoding="utf-8"))
        state["listed"] = manager.list_reminders()["reminders"]
        done.set()

    manager = ReminderManager(path, on_due=on_due, missed_grace_seconds=900)
    try:
        await manager.start()
        await asyncio.wait_for(done.wait(), 1)
    finally:
        await manager.aclose()
    assert len(seen) == 1
    assert seen[0] == ReminderInfo(
        "a" * 32, "Stretch", "living_room", "Alex",
        "2026-01-15T11:55:00+00:00", "none",
    )
    assert state["rows"] == []
    assert state["listed"] == []


async def test_recurring_due_within_grace_advances_and_persists_before_callback(
    tmp_path, monkeypatch,
):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    path = tmp_path / "reminders.json"
    _write_rows(path, [_row(repeat="daily")])
    seen = []
    done = asyncio.Event()
    state = {}
    manager = None

    async def on_due(reminder):
        seen.append(reminder)
        state["rows"] = json.loads(path.read_text(encoding="utf-8"))
        state["listed"] = manager.list_reminders()["reminders"]
        done.set()

    manager = ReminderManager(path, on_due=on_due, missed_grace_seconds=900)
    try:
        await manager.start()
        await asyncio.wait_for(done.wait(), 1)
    finally:
        await manager.aclose()
    assert len(seen) == 1
    assert seen[0].reminder_id == "a" * 32
    assert state["rows"][0]["due_at_utc"] == "2026-01-16T11:55:00+00:00"
    assert state["rows"][0]["local_time"] == "11:55:00"
    assert state["listed"][0]["due_at_local"] == "2026-01-16T11:55:00+00:00"


async def test_old_one_shot_overdue_reminder_is_discarded_without_callback(tmp_path, monkeypatch):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    path = tmp_path / "reminders.json"
    _write_rows(path, [_row(due_at_utc="2026-01-15T11:00:00+00:00", local_time="11:00:00")])
    seen = []
    manager = ReminderManager(path, on_due=lambda reminder: seen.append(reminder), missed_grace_seconds=900)
    try:
        await manager.start()
        await asyncio.sleep(0)
        assert manager.list_reminders()["reminders"] == []
        assert json.loads(path.read_text(encoding="utf-8")) == []
    finally:
        await manager.aclose()
    assert seen == []


@pytest.mark.parametrize(("now_iso", "due_utc", "local_time", "repeat", "expected_local", "expected_utc"), [
    (
        "2026-03-29T12:00:00+00:00",
        "2026-03-28T09:00:00+00:00",
        "09:00:00",
        "daily",
        "2026-03-30T09:00:00+01:00",
        "2026-03-30T08:00:00+00:00",
    ),
    (
        "2026-10-25T12:00:00+00:00",
        "2026-10-24T08:00:00+00:00",
        "09:00:00",
        "daily",
        "2026-10-26T09:00:00+00:00",
        "2026-10-26T09:00:00+00:00",
    ),
    (
        "2026-03-28T12:00:00+00:00",
        "2026-03-27T09:00:00+00:00",
        "09:00:00",
        "weekdays",
        "2026-03-30T09:00:00+01:00",
        "2026-03-30T08:00:00+00:00",
    ),
    (
        "2026-03-30T12:00:00+00:00",
        "2026-03-22T09:00:00+00:00",
        "09:00:00",
        "weekly",
        "2026-04-05T09:00:00+01:00",
        "2026-04-05T08:00:00+00:00",
    ),
])
async def test_overdue_recurring_reminder_advances_across_dst_weekdays_and_weekly(
    tmp_path, monkeypatch, now_iso, due_utc, local_time, repeat, expected_local, expected_utc,
):
    clock = {"now": datetime.fromisoformat(now_iso)}
    _patch_clock(monkeypatch, reminders, clock)
    path = tmp_path / "reminders.json"
    _write_rows(path, [_row(
        due_at_utc=due_utc, local_time=local_time, repeat=repeat,
    )])
    seen = []
    manager = ReminderManager(
        path, on_due=lambda reminder: seen.append(reminder), missed_grace_seconds=900,
    )
    try:
        await manager.start()
        await asyncio.sleep(0)
        listed = manager.list_reminders()["reminders"]
        assert len(listed) == 1
        assert listed[0]["due_at_local"] == expected_local
        rows = json.loads(path.read_text(encoding="utf-8"))
        assert rows[0]["due_at_utc"] == expected_utc
        assert rows[0]["local_time"] == "09:00:00"
    finally:
        await manager.aclose()
    assert seen == []


# ---------------------------------------------------------------------------
# Gemini TTS and announcement_pcm
# ---------------------------------------------------------------------------


class _FakeLiveSession:
    def __init__(self, responses):
        self.responses = responses
        self.sent = []

    async def send_client_content(self, *, turns, turn_complete):
        self.sent.append((turns, turn_complete))

    async def receive(self):
        for response in self.responses:
            if isinstance(response, BaseException):
                raise response
            yield response


class _HangingSession:
    async def send_client_content(self, *, turns, turn_complete):
        return None

    async def receive(self):
        await asyncio.Future()
        if False:
            yield


class _Context:
    def __init__(self, value):
        self.value = value

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, *exc):
        return False


class _FakeLive:
    def __init__(self, session, calls):
        self.session = session
        self.calls = calls

    def connect(self, *, model, config):
        self.calls["model"] = model
        self.calls["config"] = config
        return _Context(self.session)


class _FakeAio:
    def __init__(self, session, calls):
        self.session = session
        self.calls = calls

    @property
    def live(self):
        return _FakeLive(self.session, self.calls)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeGenaiClient:
    def __init__(self, session, calls):
        self.aio = _FakeAio(session, calls)


def _install_fake_gemini(monkeypatch, responses):
    session = _FakeLiveSession(responses)
    calls = {"client": []}

    def factory(*args, **kwargs):
        calls["client"].append((args, kwargs))
        return _FakeGenaiClient(session, calls)

    monkeypatch.setattr(tts.genai, "Client", factory)
    return session, calls


def _content_response(*, parts=(), interrupted=False, turn_complete=False):
    content = SimpleNamespace(
        interrupted=interrupted,
        model_turn=SimpleNamespace(parts=list(parts)),
        turn_complete=turn_complete,
    )
    return SimpleNamespace(server_content=content)


def _part(data, mime_type="audio/pcm;rate=24000"):
    return SimpleNamespace(inline_data=SimpleNamespace(data=data, mime_type=mime_type))


async def test_synthesize_announcement_strips_tags_uses_aoede_and_sends_prompt(tmp_path, monkeypatch):
    settings = _settings(tmp_path, gemini_api_key="synthetic-gemini-key", gemini_voice="Aoede")
    session, calls = _install_fake_gemini(monkeypatch, [
        _content_response(parts=[_part(b"\x01\x00" * 4), _part(b"\x02\x00" * 3)], turn_complete=True),
    ])
    result = await synthesize_announcement("<Reminder: <b>Tea</b>>\n", settings=settings)
    assert result == b"\x01\x00" * 4 + b"\x02\x00" * 3
    assert calls["client"][0][1]["api_key"] == "synthetic-gemini-key"
    assert calls["model"] == settings.gemini_model
    voice = calls["config"].speech_config.voice_config.prebuilt_voice_config.voice_name
    assert voice == "Aoede"
    assert len(session.sent) == 1
    turns, turn_complete = session.sent[0]
    assert turn_complete is True
    assert turns.role == "user"
    assert turns.parts[0].text == "<announcement>Reminder: bTea/b</announcement>"


async def test_synthesize_announcement_skips_non_pcm_and_empty_parts(tmp_path, monkeypatch):
    settings = _settings(tmp_path, gemini_api_key="synthetic-gemini-key")
    _install_fake_gemini(monkeypatch, [
        SimpleNamespace(server_content=None),
        _content_response(parts=[
            SimpleNamespace(inline_data=None),
            _part(b"", "audio/pcm"),
            _part(b"\x01\x00\x02\x00", "audio/wav"),
            _part(b"\x03\x00", "text/plain"),
            _part(b"\x04\x00", "AUDIO/PCM;rate=24000"),
        ], turn_complete=True),
    ])
    assert await synthesize_announcement("Reminder", settings=settings) == b"\x04\x00"


async def test_synthesize_announcement_enforces_twelve_second_byte_cap(tmp_path, monkeypatch):
    settings = _settings(tmp_path, gemini_api_key="synthetic-gemini-key")
    oversized = b"\x01\x00" * (MAX_ANNOUNCEMENT_PCM_BYTES // 2 + 100)
    _install_fake_gemini(monkeypatch, [
        _content_response(parts=[_part(oversized)], turn_complete=False),
    ])
    result = await synthesize_announcement("Long reminder", settings=settings)
    assert len(result) == MAX_ANNOUNCEMENT_PCM_BYTES == PLAY_RATE * 2 * 12
    assert result == oversized[:MAX_ANNOUNCEMENT_PCM_BYTES]


@pytest.mark.parametrize(("text", "api_key"), [
    ("Reminder", ""),
    ("", "synthetic-gemini-key"),
    ("\x00\n", "synthetic-gemini-key"),
])
async def test_synthesize_announcement_short_circuits_empty_key_text_and_unprintable(
    tmp_path, monkeypatch, text, api_key,
):
    settings = _settings(tmp_path, gemini_api_key=api_key)
    monkeypatch.setattr(
        tts.genai, "Client", Mock(side_effect=AssertionError("must not call Gemini")),
    )
    assert await synthesize_announcement(text, settings=settings) == b""


async def test_synthesize_announcement_returns_empty_on_interrupted_exception_and_timeout(
    tmp_path, monkeypatch, caplog,
):
    settings = _settings(tmp_path, gemini_api_key="synthetic-gemini-key")
    _install_fake_gemini(monkeypatch, [
        _content_response(parts=[_part(b"\x01\x00")], interrupted=True),
    ])
    assert await synthesize_announcement("Reminder", settings=settings) == b""

    _install_fake_gemini(monkeypatch, [RuntimeError("gemini failure")])
    with caplog.at_level(logging.WARNING, logger="ha_voice.tts"):
        assert await synthesize_announcement("Reminder", settings=settings) == b""
    assert "Announcement synthesis failed; using chime only." in caplog.text

    monkeypatch.setattr(
        tts.genai, "Client",
        lambda *args, **kwargs: _FakeGenaiClient(_HangingSession(), {}),
    )
    assert await synthesize_announcement("Reminder", settings=settings, timeout_s=0.01) == b""


async def test_announcement_pcm_returns_chime_gap_and_speech_when_tts_succeeds(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    speech = b"\x01\x00" * 20
    synth = AsyncMock(return_value=speech)
    monkeypatch.setattr(tts, "synthesize_announcement", synth)
    result = await announcement_pcm("Reminder text", settings=settings)
    chime = make_timer_chime(settings.timer_chime_path)
    assert result == chime + GAP_BYTES + speech
    synth.assert_awaited_once_with("Reminder text", settings=settings)


@pytest.mark.parametrize("speech_text", ["Reminder text", ""])
async def test_announcement_pcm_falls_back_to_chime_without_speech(
    tmp_path, monkeypatch, speech_text,
):
    settings = _settings(tmp_path)
    synth = AsyncMock(return_value=b"")
    monkeypatch.setattr(tts, "synthesize_announcement", synth)
    result = await announcement_pcm(speech_text, settings=settings)
    chime = make_timer_chime(settings.timer_chime_path)
    assert result == chime
    if speech_text:
        synth.assert_awaited_once_with(speech_text, settings=settings)
    else:
        synth.assert_not_awaited()


# ---------------------------------------------------------------------------
# HouseConfig and HA reminder notifications
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("timezone", ["", "Invalid/Timezone", "Mars/Olympus", "Europe/London/Extra"])
def test_house_config_rejects_bogus_timezone(timezone):
    with pytest.raises(ValidationError):
        HouseConfig(timezone=timezone)


@pytest.mark.parametrize("timezone", ["Europe/London", "UTC", "America/New_York"])
def test_house_config_accepts_valid_iana_timezone(timezone):
    assert HouseConfig(timezone=timezone).timezone == timezone


@pytest.mark.parametrize("service", [PHONE, TABLET, "notify.mobile_app_alice", "notify.a1_b2"])
def test_house_config_accepts_valid_notify_services(service):
    assert HouseConfig(reminder_notify_service=service).reminder_notify_service == service
    assert HouseConfig(speaker_notify_services={"Alex": service}).speaker_notify_services == {
        "alex": service,
    }


@pytest.mark.parametrize("service", [
    "mobile_app_phone",
    "notify.",
    "notify.Mobile_App",
    "notify.mobile-app",
    "notify.mobile app",
    "notify.mobile_app_phone\n",
    "alert.mobile_app_phone",
])
def test_house_config_rejects_invalid_notify_services(service):
    with pytest.raises(ValidationError):
        HouseConfig(reminder_notify_service=service)
    with pytest.raises(ValidationError):
        HouseConfig(speaker_notify_services={"Alex": service})


@pytest.mark.parametrize("mapping", [
    {"": PHONE},
    {"   ": PHONE},
    {"Alex": PHONE, " alex ": TABLET},
    {"Alex": "invalid"},
])
def test_house_config_rejects_invalid_speaker_notify_maps(mapping):
    with pytest.raises(ValidationError):
        HouseConfig(speaker_notify_services=mapping)


def test_house_config_notify_service_lookup_and_allowed_services(tmp_path):
    house = HouseConfig(
        reminder_notify_service=PHONE,
        speaker_notify_services={" Alex ": TABLET, "Sam": WATCH},
    )
    assert house.allowed_notify_services == frozenset({PHONE, TABLET, WATCH})
    assert house.notify_service_for_speaker(" ALEX ") == TABLET
    assert house.notify_service_for_speaker("sam") == WATCH
    assert house.notify_service_for_speaker("Unknown") == PHONE
    assert house.notify_service_for_speaker(None) == PHONE
    fallback_empty = HouseConfig(speaker_notify_services={"Alex": TABLET})
    assert fallback_empty.allowed_notify_services == frozenset({TABLET})
    assert fallback_empty.notify_service_for_speaker("Sam") == ""


async def test_send_reminder_notification_allowlist_dry_run_and_live_payload(tmp_path):
    path = _write_house_config(tmp_path / "house_config.json")
    dry_settings = _settings(tmp_path, house_config_path=path, ha_dry_run=True)

    def unexpected(request):
        raise AssertionError("dry run must not send HTTP")

    async with HomeAssistantClient(dry_settings, transport=httpx.MockTransport(unexpected)) as ha:
        assert await ha.send_reminder_notification(PHONE, title="Reminder", message="Stretch") == {
            "ok": True, "dry_run": True, "service": PHONE,
        }
        for service in ("notify.mobile_app_unlisted", "mobile_app_phone", "notify.", 123):
            assert await ha.send_reminder_notification(
                service, title="Reminder", message="Stretch",
            ) == {"ok": False, "error": "Notification service is not on the allowlist."}

    live_settings = _settings(
        tmp_path, house_config_path=path, ha_url="http://ha.test",
        ha_token="synthetic-ha-token", ha_dry_run=False,
    )
    requests = []

    def route(request):
        requests.append(request)
        return httpx.Response(200, json={})

    async with HomeAssistantClient(live_settings, transport=httpx.MockTransport(route)) as ha:
        assert await ha.send_reminder_notification(
            "notify.mobile_app_unlisted", title="Reminder", message="Stretch",
        ) == {"ok": False, "error": "Notification service is not on the allowlist."}
        assert await ha.send_reminder_notification(PHONE, title="Reminder", message="Stretch") == {
            "ok": True, "dry_run": False, "service": PHONE,
        }
    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/api/services/notify/mobile_app_phone"
    assert json.loads(requests[0].content) == {
        "title": "Reminder", "message": "Stretch",
    }


@pytest.mark.parametrize("failure", ["http_status", "http_timeout", "builtin_timeout"])
async def test_send_reminder_notification_handles_http_and_timeout_failures(tmp_path, failure):
    path = _write_house_config(tmp_path / "house_config.json")
    settings = _settings(
        tmp_path, house_config_path=path, ha_url="http://ha.test",
        ha_token="synthetic-ha-token", ha_dry_run=False,
    )

    def route(request):
        if failure == "http_status":
            return httpx.Response(503)
        if failure == "http_timeout":
            raise httpx.ReadTimeout("simulated timeout", request=request)
        raise TimeoutError("simulated timeout")

    async with HomeAssistantClient(settings, transport=httpx.MockTransport(route)) as ha:
        assert await ha.send_reminder_notification(PHONE, title="Reminder", message="Stretch") == {
            "ok": False, "error": "Home Assistant notification failed.",
        }


async def test_notify_reminder_uses_speaker_service_with_fallback(tmp_path):
    path = _write_house_config(tmp_path / "house_config.json")
    settings = _settings(
        tmp_path, house_config_path=path, ha_url="http://ha.test",
        ha_token="synthetic-ha-token", ha_dry_run=False,
    )
    paths = []

    def route(request):
        paths.append(request.url.path)
        return httpx.Response(200)

    async with HomeAssistantClient(settings, transport=httpx.MockTransport(route)) as ha:
        await ha.notify_reminder("ALEX", title="Reminder", message="Stretch")
        await ha.notify_reminder("Unknown", title="Reminder", message="Stretch")
    assert paths == [
        "/api/services/notify/mobile_app_tablet",
        "/api/services/notify/mobile_app_phone",
    ]


# ---------------------------------------------------------------------------
# Policy and LiveClient reminder wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool", sorted(REMINDER_ACTION_TOOLS))
def test_reminder_tools_present_in_every_room(tool):
    for room in ("office", "living_room", "kitchen", "bedroom", "downstairs", "stairs"):
        assert tool in tools_for_room(room)


@pytest.mark.parametrize("tool", sorted(REMINDER_ACTION_TOOLS))
@pytest.mark.parametrize("speaker", ["Alex", "ALEX", "Sam", "sam"])
@pytest.mark.parametrize("tier", ["high", "grace"])
def test_policy_allows_reminder_actions_for_household_high_and_grace(tool, speaker, tier):
    decision = authorize_action(
        tool, room="living_room", speaker=speaker, tier=tier, speaker_roles=ROLES,
    )
    assert decision.allowed is True
    assert decision.reason == ""


@pytest.mark.parametrize("tool", sorted(REMINDER_ACTION_TOOLS))
@pytest.mark.parametrize("speaker", [None, "", "Stranger"])
def test_policy_denies_reminder_actions_for_guests(tool, speaker):
    decision = authorize_action(
        tool, room="kitchen", speaker=speaker, tier="high", speaker_roles=ROLES,
    )
    assert decision.allowed is False
    assert decision.reason == "Changing reminders requires a verified household speaker."


@pytest.mark.parametrize("tool", sorted(REMINDER_ACTION_TOOLS))
@pytest.mark.parametrize("tier", ["none", "low", ""])
def test_policy_denies_reminder_actions_below_grace_tier(tool, tier):
    decision = authorize_action(
        tool, room="kitchen", speaker="Alex", tier=tier, speaker_roles=ROLES,
    )
    assert decision.allowed is False
    assert decision.reason == "Changing reminders requires a verified household speaker."


async def _make_live(
    tmp_path: Path, *, verdict: VoiceVerdict | None, voice_id_enabled: bool = True,
    default_room: str = "living_room", verifier_override=None,
):
    settings = _settings(
        tmp_path, ha_dry_run=True, alarm_guard_enabled=False, voice_id_enabled=voice_id_enabled,
        default_room=default_room,
    )
    guard = AlarmGuard(settings)
    await guard._update("disarmed", connected=True)
    ha = SimpleNamespace(
        control_entity=AsyncMock(), get_state=AsyncMock(), notify_reminder=AsyncMock(),
    )
    verifier = verifier_override or SimpleNamespace(
        completed_verdict=Mock(return_value=None),
        verify_for_action=AsyncMock(return_value=verdict),
        clear_grace=Mock(),
    )
    live = LiveClient(settings, ha, alarm_guard=guard, voice_verifier=verifier)
    return live, guard, verifier, ha, settings


async def _close_live(live: LiveClient) -> None:
    await live.timers.aclose()
    await live.reminders.aclose()


async def test_live_reminder_list_is_read_only_without_voice_id_but_requires_disarmed_alarm(
    tmp_path, monkeypatch,
):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    verifier = SimpleNamespace(
        completed_verdict=Mock(side_effect=AssertionError("reminder_list must not verify")),
        verify_for_action=AsyncMock(side_effect=AssertionError("reminder_list must not verify")),
        clear_grace=Mock(),
    )
    live, guard, verifier, ha, _settings_obj = await _make_live(
        tmp_path, verdict=None, voice_id_enabled=False, verifier_override=verifier,
    )
    try:
        stretch = live.reminders.set_reminder(
            "Stretch", room="living_room", speaker="Alex", in_seconds=300,
        )
        live.reminders.set_reminder("Roast", room="kitchen", speaker="Sam", in_seconds=600)
        result, media = await live._call("reminder_list", {"room": "living_room"})
        assert media is None
        assert result["reminders"] == [{
            "reminder_id": stretch["reminder_id"],
            "message": "Stretch",
            "room": "living_room",
            "due_at_local": "2026-01-15T12:05:00+00:00",
            "repeat": "none",
            "remaining_seconds": 300,
        }]
        all_result, _ = await live._call("reminder_list", {})
        assert [item["room"] for item in all_result["reminders"]] == ["living_room", "kitchen"]
        verifier.completed_verdict.assert_not_called()
        verifier.verify_for_action.assert_not_awaited()
        ha.get_state.assert_not_awaited()

        await guard._update("armed_away", connected=True)
        result, _ = await live._call("reminder_list", {})
        assert result == {"ok": False, "error": "Home Assistant alarm interlock is locked."}
        verifier.verify_for_action.assert_not_awaited()
    finally:
        await _close_live(live)


@pytest.mark.parametrize("tool", sorted(REMINDER_ACTION_TOOLS))
@pytest.mark.parametrize("speaker", ["Alex", "Sam"])
@pytest.mark.parametrize("tier", ["high", "grace"])
async def test_live_reminder_actions_work_for_admin_and_household_high_and_grace(
    tmp_path, monkeypatch, tool, speaker, tier,
):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    verdict = VoiceVerdict(
        True, speaker, 0.85 if tier == "high" else 0.4, 5.0,
        "matched" if tier == "high" else "grace_matched", tier=tier,
    )
    live, _guard, verifier, ha, settings = await _make_live(tmp_path, verdict=verdict)
    try:
        if tool == "reminder_set":
            result, media = await live._call(
                "reminder_set", {"message": "Stretch", "in_seconds": 120},
            )
            assert media is None
            assert result["ok"] is True
            assert result["room"] == "living_room"
            assert result["message"] == "Stretch"
        else:
            created = live.reminders.set_reminder(
                "Stretch", room="living_room", speaker=speaker, in_seconds=120,
            )
            result, media = await live._call("reminder_cancel", {"query": " stretch "})
            assert media is None
            assert result == {"ok": True, "reminder_id": created["reminder_id"]}
        verifier.verify_for_action.assert_awaited_once_with()
        ha.control_entity.assert_not_awaited()
    finally:
        await _close_live(live)


@pytest.mark.parametrize("tool", sorted(REMINDER_ACTION_TOOLS))
@pytest.mark.parametrize(("verdict", "error_prefix"), [
    (
        VoiceVerdict(True, "Stranger", 0.9, 5.0, "matched", tier="high"),
        "Changing reminders requires a verified household speaker.",
    ),
    (
        VoiceVerdict(True, "Alex", 0.9, 5.0, "matched", tier="none"),
        "Changing reminders requires a verified household speaker.",
    ),
    (
        VoiceVerdict(False, "Alex", 0.2, 5.0, "no_match", tier="none"),
        "Voice not verified for this turn.",
    ),
])
async def test_live_reminder_actions_reject_guest_unverified_and_none_tier(
    tmp_path, monkeypatch, tool, verdict, error_prefix,
):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    live, _guard, _verifier, _ha, _settings_obj = await _make_live(tmp_path, verdict=verdict)
    try:
        existing = live.reminders.set_reminder(
            "Stretch", room="living_room", speaker="Alex", in_seconds=120,
        )
        args = (
            {"message": "Tea", "in_seconds": 60}
            if tool == "reminder_set"
            else {"reminder_id": existing["reminder_id"]}
        )
        result, _ = await live._call(tool, args)
        assert result["ok"] is False
        assert result["error"].startswith(error_prefix)
        assert [item["reminder_id"] for item in live.reminders.list_reminders()["reminders"]] == [
            existing["reminder_id"],
        ]
    finally:
        await _close_live(live)


async def test_live_reminder_actions_fail_closed_when_voice_id_bypassed(tmp_path, monkeypatch):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    live, _guard, _verifier, _ha, _settings_obj = await _make_live(
        tmp_path, verdict=None, voice_id_enabled=False,
    )
    try:
        for tool, args in (
            ("reminder_set", {"message": "Stretch", "in_seconds": 60}),
            ("reminder_cancel", {"query": "Stretch"}),
        ):
            result, _ = await live._call(tool, args)
            assert result == {
                "ok": False,
                "error": "Changing reminders requires a verified household speaker.",
            }
        assert live.reminders.list_reminders()["reminders"] == []
    finally:
        await _close_live(live)


async def test_live_reminder_tools_rejected_while_alarm_armed(tmp_path, monkeypatch):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    verdict = VoiceVerdict(True, "Alex", 0.9, 5.0, "matched", tier="high")
    live, guard, verifier, _ha, _settings_obj = await _make_live(tmp_path, verdict=verdict)
    try:
        await guard._update("armed_away", connected=True)
        for tool, args in (
            ("reminder_set", {"message": "Stretch", "in_seconds": 60}),
            ("reminder_list", {}),
            ("reminder_cancel", {}),
        ):
            result, _ = await live._call(tool, args)
            assert result == {
                "ok": False, "error": "Home Assistant alarm interlock is locked.",
            }
        verifier.verify_for_action.assert_not_awaited()
        assert live.reminders.list_reminders()["reminders"] == []
    finally:
        await _close_live(live)


async def test_live_reminder_set_defaults_room_records_speaker_and_accepts_all(
    tmp_path, monkeypatch,
):
    clock = {"now": datetime(2026, 1, 15, 12, 0, tzinfo=UTC)}
    _patch_clock(monkeypatch, reminders, clock)
    verdict = VoiceVerdict(True, "Sam", 0.9, 5.0, "matched", tier="high")
    live, _guard, _verifier, _ha, settings = await _make_live(
        tmp_path, verdict=verdict, default_room="kitchen",
    )
    try:
        default_room = await live._call("reminder_set", {
            "message": "Stretch", "in_seconds": 120, "repeat": "daily",
        })
        result, _ = default_room
        assert result["ok"] is True and result["room"] == "kitchen"
        all_rooms = await live._call("reminder_set", {
            "message": "Dinner", "in_seconds": 180, "room": "all",
        })
        assert all_rooms[0]["ok"] is True and all_rooms[0]["room"] == "all"
        rows = json.loads(settings.reminders_path.read_text(encoding="utf-8"))
        assert {(row["room"], row["speaker"], row["message"], row["repeat"]) for row in rows} == {
            ("kitchen", "Sam", "Stretch", "daily"),
            ("all", "Sam", "Dinner", "none"),
        }
    finally:
        await _close_live(live)


async def test_live_config_includes_house_timezone_local_datetime_and_reminder_tools(
    tmp_path, monkeypatch,
):
    house_path = _write_house_config(
        tmp_path / "house_config.json", timezone="America/New_York",
    )
    settings = _settings(tmp_path, house_config_path=house_path)
    fixed = datetime(2026, 7, 1, 8, 30, tzinfo=UTC)
    _patch_clock(monkeypatch, live_client, {"now": fixed})
    live = LiveClient(settings, None)
    try:
        config = live._config()
        local = fixed.astimezone(ZoneInfo("America/New_York"))
        expected = f"Current local date and time: {local.strftime('%A %Y-%m-%d %H:%M')} (America/New_York)."
        assert expected in config.system_instruction
        declarations = {tool.name: tool for tool in config.tools[0].function_declarations}
        assert {"reminder_set", "reminder_list", "reminder_cancel"} <= declarations.keys()
        reminder_room = declarations["reminder_set"].parameters.properties["room"]
        assert "all" in list(reminder_room.enum)
    finally:
        await _close_live(live)


# ---------------------------------------------------------------------------
# Hub delivery, races, labeled timers, ESPHome/WS targets
# ---------------------------------------------------------------------------


def _make_hub(tmp_path, **overrides):
    settings = _settings(tmp_path, **overrides)
    hub = VoiceHubServer(settings)
    hub.ha = SimpleNamespace(
        notify_reminder=AsyncMock(), control_entity=AsyncMock(), get_state=AsyncMock(),
        get_home_summary=AsyncMock(), get_camera_snapshot=AsyncMock(),
    )
    hub.google = SimpleNamespace()
    hub._verify_link = lambda satellite: True
    return hub, settings


async def _close_hub(hub: VoiceHubServer) -> None:
    if hub._session_task is not None:
        hub._session_task.cancel()
        await asyncio.gather(hub._session_task, return_exceptions=True)
    hub._cancel_arbitration()
    await hub.timers.aclose()
    await hub.reminders.aclose()


def _reminder(
    *,
    message: str = "Take a break",
    room: str = "living_room",
    speaker: str = "Alex",
    reminder_id: str = "a" * 32,
) -> ReminderInfo:
    return ReminderInfo(
        reminder_id, message, room, speaker, "2026-01-15T12:01:00+00:00", "none",
    )


def _pop_frames(satellite: _Satellite) -> list:
    frames = []
    while not satellite.outbound.empty():
        raw = satellite.outbound.get_nowait()
        if isinstance(raw, str):
            frames.append(("control", decode_control(raw)))
        else:
            direction, pcm = unpack_audio(raw)
            frames.append((direction, pcm))
    return frames


async def test_disarmed_reminder_queues_announcement_frames_on_target_ws_satellite(
    tmp_path, monkeypatch,
):
    hub, _settings_obj = _make_hub(tmp_path)
    await hub.alarm_guard._update("disarmed", connected=True)
    satellite = _Satellite("living_room", SimpleNamespace(), "0" * 64, announcements=True)
    hub._satellites["living_room"] = satellite
    pcm = b"\x01\x00" * 10_000
    announce = AsyncMock(return_value=pcm)
    monkeypatch.setattr(hub_server, "announcement_pcm", announce)
    try:
        await hub._on_reminder_due(_reminder())
        announce.assert_awaited_once_with("Reminder: Take a break", settings=hub.settings)
        hub.ha.notify_reminder.assert_not_awaited()
        frames = _pop_frames(satellite)
        assert frames[0] == ("control", {"type": "announcement_start", "size": len(pcm)})
        assert frames[-1] == ("control", {"type": "announcement_end"})
        audio = [chunk for direction, chunk in frames if direction == AUDIO_ANNOUNCEMENT]
        assert len(audio) >= 2
        assert all(len(chunk) <= 16_384 for chunk in audio)
        assert b"".join(audio) == pcm
        assert satellite.announcement_seconds == pytest.approx(len(pcm) / (PLAY_RATE * 2))
    finally:
        await _close_hub(hub)


async def test_reminder_room_all_delivers_to_ws_and_esphome_satellites(tmp_path, monkeypatch):
    hub, _settings_obj = _make_hub(tmp_path)
    await hub.alarm_guard._update("disarmed", connected=True)
    living = _Satellite("living_room", SimpleNamespace(), "0" * 64, announcements=True)
    kitchen = _Satellite("kitchen", SimpleNamespace(), "1" * 64, announcements=True)
    hub._satellites = {"living_room": living, "kitchen": kitchen}
    esp_play = AsyncMock(return_value=True)
    hub.esphome = SimpleNamespace(
        connected_rooms=frozenset({"bedroom"}), play_announcement=esp_play,
    )
    pcm = b"\x02\x00" * 100
    monkeypatch.setattr(hub_server, "announcement_pcm", AsyncMock(return_value=pcm))
    try:
        await hub._on_reminder_due(_reminder(room="all"))
        for satellite in (living, kitchen):
            frames = _pop_frames(satellite)
            assert frames[0] == ("control", {"type": "announcement_start", "size": len(pcm)})
            assert frames[-1] == ("control", {"type": "announcement_end"})
            assert b"".join(
                chunk for direction, chunk in frames if direction == AUDIO_ANNOUNCEMENT
            ) == pcm
        esp_play.assert_awaited_once_with("bedroom", pcm)
        hub.ha.notify_reminder.assert_not_awaited()
    finally:
        await _close_hub(hub)


async def test_armed_alarm_keeps_speakers_silent_and_notifies(tmp_path, monkeypatch):
    hub, _settings_obj = _make_hub(tmp_path)
    await hub.alarm_guard._update("armed_away", connected=True)
    satellite = _Satellite("living_room", SimpleNamespace(), "0" * 64, announcements=True)
    hub._satellites["living_room"] = satellite
    announce = AsyncMock(return_value=b"\x01\x00" * 10)
    monkeypatch.setattr(hub_server, "announcement_pcm", announce)
    try:
        await hub._on_reminder_due(_reminder())
        assert satellite.outbound.empty()
        assert satellite.announcement_seconds == 0.0
        announce.assert_not_awaited()
        hub.ha.notify_reminder.assert_awaited_once_with(
            "Alex", title="Reminder", message="Take a break",
        )
    finally:
        await _close_hub(hub)


async def test_alarm_arming_while_tts_pending_queues_no_audio_and_notifies(tmp_path, monkeypatch):
    hub, _settings_obj = _make_hub(tmp_path)
    await hub.alarm_guard._update("disarmed", connected=True)
    satellite = _Satellite("living_room", SimpleNamespace(), "0" * 64, announcements=True)
    hub._satellites["living_room"] = satellite
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_tts(text, *, settings):
        started.set()
        await release.wait()
        return b"\x01\x00" * 100

    monkeypatch.setattr(hub_server, "announcement_pcm", slow_tts)
    task = asyncio.create_task(hub._on_reminder_due(_reminder()))
    try:
        await asyncio.wait_for(started.wait(), 1)
        await hub.alarm_guard._update("armed_away", connected=True)
        assert _pop_frames(satellite) == [("control", {"type": "clear_output"})]
        release.set()
        await asyncio.wait_for(task, 1)
        assert satellite.outbound.empty()
        assert satellite.announcement_seconds == 0.0
        hub.ha.notify_reminder.assert_awaited_once_with(
            "Alex", title="Reminder", message="Take a break",
        )
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await _close_hub(hub)


async def test_disarmed_reminder_for_offline_room_falls_back_to_notification(tmp_path, monkeypatch):
    hub, _settings_obj = _make_hub(tmp_path)
    await hub.alarm_guard._update("disarmed", connected=True)
    living = _Satellite("living_room", SimpleNamespace(), "0" * 64, announcements=True)
    hub._satellites["living_room"] = living
    announce = AsyncMock(return_value=b"\x01\x00" * 10)
    monkeypatch.setattr(hub_server, "announcement_pcm", announce)
    try:
        await hub._on_reminder_due(_reminder(room="kitchen"))
        assert living.outbound.empty()
        announce.assert_not_awaited()
        hub.ha.notify_reminder.assert_awaited_once_with(
            "Alex", title="Reminder", message="Take a break",
        )
    finally:
        await _close_hub(hub)


async def test_wake_session_resets_announcement_seconds_and_unlocks_ota(tmp_path, monkeypatch):
    hub, _settings_obj = _make_hub(tmp_path)
    await hub.alarm_guard._update("disarmed", connected=True)
    satellite = _Satellite(
        "living_room", SimpleNamespace(), "0" * 64, announcements=True, output_end=True,
    )
    satellite.announcement_seconds = 12.5
    satellite.version = "9.0.0"
    satellite.protocol = 1
    hub._satellites["living_room"] = satellite

    async def fake_run_session(self, *, audio=None, ignore_voice_before_ts=0.0):
        return True

    monkeypatch.setattr(LiveClient, "run_session", fake_run_session)
    try:
        hub._wake(satellite, 180.0)
        assert satellite.announcement_seconds == 0.0
        session_task = hub._session_task
        assert session_task is not None
        await asyncio.wait_for(session_task, 1)
        await _wait_until(lambda: hub._active is None and hub._session_task is None)
        _pop_frames(satellite)
        hub._request_ota(satellite, "0.1.0")
        assert _pop_frames(satellite) == [
            ("control", {"type": "ota_denied", "reason": "invalid_version"}),
        ]
    finally:
        await _close_hub(hub)


async def test_live_client_timer_alert_labeled_speaks_and_unlabeled_is_chime_only(
    tmp_path, monkeypatch,
):
    settings = _settings(tmp_path)
    guard = AlarmGuard(settings)
    await guard._update("disarmed", connected=True)
    live = LiveClient(settings, SimpleNamespace(), alarm_guard=guard)

    class RecordingAudio:
        def __init__(self):
            self.enqueued = []

        def enqueue_output(self, pcm):
            self.enqueued.append(pcm)

    audio = RecordingAudio()
    live.set_persistent_audio(audio)
    speech = b"\x01\x00" * 20
    synth = AsyncMock(return_value=speech)
    monkeypatch.setattr(tts, "synthesize_announcement", synth)
    try:
        await live.play_timer_alert(TimerInfo("a" * 32, "living_room", "Pasta", 60, 0.0))
        synth.assert_awaited_once_with("Your Pasta timer is done.", settings=settings)
        assert audio.enqueued == [
            make_timer_chime(settings.timer_chime_path) + GAP_BYTES + speech,
        ]

        audio.enqueued.clear()
        synth.reset_mock()
        await live.play_timer_alert(TimerInfo("b" * 32, "living_room", "", 60, 0.0))
        synth.assert_not_awaited()
        assert audio.enqueued == [make_timer_chime(settings.timer_chime_path)]
    finally:
        await _close_live(live)


async def test_hub_labeled_timer_speaks_label_and_unlabeled_timer_is_chime_only(
    tmp_path, monkeypatch,
):
    hub, settings = _make_hub(tmp_path)
    await hub.alarm_guard._update("disarmed", connected=True)
    satellite = _Satellite(
        "living_room", SimpleNamespace(), "0" * 64, announcements=True, timer_alerts=True,
    )
    hub._satellites["living_room"] = satellite
    synth = AsyncMock(return_value=b"\x01\x00" * 20)
    monkeypatch.setattr(tts, "synthesize_announcement", synth)
    try:
        await hub._on_timer_expired(TimerInfo("a" * 32, "living_room", "Pasta", 60, 0.0))
        synth.assert_awaited_once_with("Your Pasta timer is done.", settings=settings)
        frames = _pop_frames(satellite)
        assert frames[0][0] == "control" and frames[0][1]["type"] == "announcement_start"
        assert frames[-1] == ("control", {"type": "announcement_end"})

        satellite.announcement_seconds = 0.0
        synth.reset_mock()
        await hub._on_timer_expired(TimerInfo("b" * 32, "living_room", "", 60, 0.0))
        synth.assert_not_awaited()
        unlabeled_frames = _pop_frames(satellite)
        assert unlabeled_frames[0] == (
            "control",
            {"type": "announcement_start", "size": len(make_timer_chime(settings.timer_chime_path))},
        )
        assert unlabeled_frames[-1] == ("control", {"type": "announcement_end"})
        assert b"".join(
            chunk for direction, chunk in unlabeled_frames if direction == AUDIO_ANNOUNCEMENT
        ) == make_timer_chime(settings.timer_chime_path)
    finally:
        await _close_hub(hub)


# ---------------------------------------------------------------------------
# SatelliteClient announcement playback
# ---------------------------------------------------------------------------


class _QueueSocket:
    def __init__(self):
        self.incoming = asyncio.Queue()

    async def recv(self):
        return await self.incoming.get()


class _SatelliteAudio:
    def __init__(self):
        self.mic_queue = asyncio.Queue()
        self.enqueued = []
        self.announcements = []
        self.clear_count = 0

    def enqueue_output(self, pcm):
        self.enqueued.append(pcm)

    def enqueue_announcement(self, pcm):
        self.announcements.append(pcm)

    def clear_output(self):
        self.clear_count += 1

    def output_pending(self):
        return False


class _FakeDetector:
    def __init__(self, wake_pcm):
        self.wake_pcm = wake_pcm
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def process_pcm16(self, pcm):
        return 0.9 if pcm == self.wake_pcm else None


async def test_satellite_client_idle_announcement_playback_and_clear_output(tmp_path):
    wake_pcm = b"\x00\x04" * 800
    pcm = b"\x01\x00" * 100
    audio = _SatelliteAudio()
    detector = _FakeDetector(wake_pcm)
    socket = _QueueSocket()
    client = SatelliteClient(_settings(tmp_path))
    task = asyncio.create_task(client._wait_for_wake(socket, audio, detector))
    try:
        socket.incoming.put_nowait(encode_control("announcement_start", size=len(pcm)))
        socket.incoming.put_nowait(pack_audio(AUDIO_ANNOUNCEMENT, pcm[:100]))
        socket.incoming.put_nowait(pack_audio(AUDIO_ANNOUNCEMENT, pcm[100:]))
        socket.incoming.put_nowait(encode_control("announcement_end"))
        await _wait_until(lambda: audio.announcements)
        assert audio.announcements == [pcm]
        assert audio.clear_count == 1
        assert client._timer_playing is True
        assert client._announcement is None
        assert not task.done()

        socket.incoming.put_nowait(encode_control("clear_output"))
        await _wait_until(lambda: audio.clear_count == 2)
        assert client._timer_playing is False
        assert not task.done()

        audio.mic_queue.put_nowait((wake_pcm, 1.0))
        prob, rms = await asyncio.wait_for(task, 1)
        assert prob == 0.9
        assert rms > 0
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_satellite_client_clear_output_aborts_partial_announcement(tmp_path):
    wake_pcm = b"\x00\x04" * 800
    pcm = b"\x01\x00" * 100
    audio = _SatelliteAudio()
    detector = _FakeDetector(wake_pcm)
    socket = _QueueSocket()
    client = SatelliteClient(_settings(tmp_path))
    task = asyncio.create_task(client._wait_for_wake(socket, audio, detector))
    try:
        socket.incoming.put_nowait(encode_control("announcement_start", size=len(pcm)))
        socket.incoming.put_nowait(pack_audio(AUDIO_ANNOUNCEMENT, pcm[:100]))
        socket.incoming.put_nowait(encode_control("clear_output"))
        socket.incoming.put_nowait(encode_control("announcement_end"))
        await _wait_until(lambda: audio.clear_count >= 1 and client._announcement is None)
        assert audio.announcements == []
        assert client._timer_playing is False
        assert not task.done()

        audio.mic_queue.put_nowait((wake_pcm, 1.0))
        prob, rms = await asyncio.wait_for(task, 1)
        assert prob == 0.9
        assert rms > 0
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
