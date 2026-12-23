import asyncio
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from google.genai import types

from ha_voice import cli, live_client, wake_word
from ha_voice.alarm_guard import AlarmGuard
from ha_voice.audio import AudioEngine
from ha_voice.config import Settings
from ha_voice.live_client import LiveClient
from ha_voice.telemetry import TelemetryRecorder, pcm_stats
from ha_voice.voice_id import ParallelVoiceVerifier, VoiceProfileStore, VoiceVerdict


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pcm(level, samples=800):
    return np.full(samples, level, dtype="<i2").tobytes()


def test_disabled_telemetry(tmp_path, caplog):
    path = tmp_path / "not-created" / "trace.jsonl"
    with caplog.at_level(logging.DEBUG, logger="ha_voice.telemetry"):
        TelemetryRecorder(path=path).emit("sample", rms=145)
    assert not path.parent.exists()
    assert not caplog.records


def test_jsonl_and_console_use_sanitized_fields(tmp_path, caplog):
    path = tmp_path / "data" / "trace.jsonl"
    canary = "CANARY_private_value"
    with caplog.at_level(logging.DEBUG, logger="ha_voice.telemetry"):
        TelemetryRecorder(True, path).emit(
            "sample", rms=145.0, ok=True, dbfs=float("-inf"), speaker="A" * 100,
            pcm=canary.encode(), other_bytes=canary.encode(), vector=[1, 2, 3], api_key=canary,
            auth_token=canary, password=123, prompt=canary, private_text=canary,
            model=f"https://example.invalid/{canary}", reason=f"Bearer {canary}", ts=canary, mono_s=-100,
        )
    row, = rows(path)
    assert datetime.fromisoformat(row.pop("ts")).utcoffset().total_seconds() == 0
    assert row.pop("mono_s") > 0
    assert row == {"event": "sample", "rms": 145.0, "ok": True, "dbfs": None, "speaker": "A" * 93 + "..."}
    assert canary not in caplog.text
    assert "Telemetry | sample" in caplog.text
    assert pcm_stats(pcm(16384)) == pytest.approx((16384, -6.0206))
    assert pcm_stats(b"") == (0.0, float("-inf"))


def test_jsonl_rotates_and_keeps_one_backup(tmp_path):
    path = tmp_path / "trace.jsonl"
    recorder = TelemetryRecorder(True, path, max_bytes=150)
    for i in range(3):
        recorder.emit("sample", index=i)
    backup = path.with_suffix(".jsonl.1")
    assert path.stat().st_size <= 150 and backup.stat().st_size <= 150
    assert [r["index"] for r in rows(path)] == [2]
    assert [r["index"] for r in rows(backup)] == [1]


def test_write_error_warns_once_without_path(tmp_path, caplog):
    parent = tmp_path / "private_canary_path"
    parent.touch()
    recorder = TelemetryRecorder(True, parent / "trace.jsonl")
    recorder.emit("sample")
    recorder.emit("sample")
    assert caplog.text.count("Could not write local debug telemetry") == 1
    assert parent.name not in caplog.text


async def test_wake_telemetry_rate_limit_and_detection(tmp_path, monkeypatch):
    path = tmp_path / "trace.jsonl"
    recorder = TelemetryRecorder(True, path)
    audio = AudioEngine()
    detector = Mock(phrase="Alexa", probability_cutoff=0.8, last_max_prob=0.712,
                    _last_near_miss_ts=float("-inf"))
    detector.process_pcm16.side_effect = [None, None, None, 0.9, None, 0.91]
    clock = iter([10.0, 10.2, 10.9, 11.0])
    monkeypatch.setattr(wake_word, "monotonic", lambda: next(clock))
    for _ in range(7):
        audio.mic_queue.put_nowait((pcm(145), 0.0))
    allowed = Mock(side_effect=[False, True, True, True, True, True])
    assert await wake_word.wait_for_wake_word(audio, detector, alarm_allows=allowed, telemetry=recorder) == 0.9
    assert await wake_word.wait_for_wake_word(audio, detector, telemetry=recorder) == 0.91
    blocked, first, second, detected, again = rows(path)
    assert blocked["event"] == "wake_alarm_blocked"
    assert first["event"] == second["event"] == "wake_near_miss"
    assert first["prob"] == second["prob"] == 0.712
    assert first["rms"] == 145 and first["dbfs"] == pytest.approx(-47.08, abs=0.1)
    assert detected["event"] == again["event"] == "wake_detected"
    assert detected["phrase"] == "Alexa" and detected["prob"] == 0.9 and detected["threshold"] == 0.8


async def test_alarm_telemetry_reports_transitions_not_untrusted_state_text(tmp_path):
    path = tmp_path / "trace.jsonl"
    guard = AlarmGuard(Settings(), telemetry=TelemetryRecorder(True, path))
    await guard._update("disarmed", connected=True)
    await guard._update("disarmed", connected=True)
    await guard._update("private untrusted state", connected=True)
    await guard._update(None, connected=False)
    assert [(r["event"], r["state"], r["connected"], r["allowed"]) for r in rows(path)] == [
        ("alarm_state", "disarmed", True, True),
        ("alarm_state", "unavailable", True, False),
        ("alarm_state", "unavailable", False, False),
    ]


async def test_voice_verdict_reports_scored_audio_and_buffer(tmp_path):
    embedding = np.array([1, 0], dtype=np.float32)
    store = VoiceProfileStore(tmp_path / "test-voiceprints.json", "test")
    store.enroll("Test Speaker", [embedding])
    verifier = ParallelVoiceVerifier(Settings(), store, lambda _: embedding)
    try:
        verifier.feed_pcm16(pcm(300, 12000), voiced=True)
        assert verifier.buffer_seconds == 0.75
        assert (await verifier.verify_for_action()).audio_ms == 750
        verifier.reset_turn()
        assert verifier.buffer_seconds == 0.0
    finally:
        verifier.close()


async def test_live_telemetry_connect_turn_tools_voice_usage_and_end(tmp_path, monkeypatch, caplog):
    path = tmp_path / "trace.jsonl"
    settings = Settings(ha_dry_run=True, alarm_guard_enabled=False, voice_id_enabled=True,
                        default_room="office",
                        usage_ledger_path=tmp_path / "usage.json")
    refusal = VoiceVerdict(False, None, 0.2, 42, "no_match", 750)
    verifier = SimpleNamespace(buffer_seconds=0.75, completed_verdict=Mock(return_value=None),
                               verify_for_action=AsyncMock(return_value=refusal),
                               feed_pcm16=Mock(), reset_turn=Mock())
    guard = AlarmGuard(settings)
    await guard._update("disarmed", connected=True)
    live = LiveClient(settings, None, alarm_guard=guard, voice_verifier=verifier,
                      telemetry=TelemetryRecorder(True, path))
    now = time.monotonic()
    audio = AudioEngine()
    sent, responses = asyncio.Queue(), asyncio.Queue()
    private_item, private_prompt = "PRIVATE_CANARY_ITEM", "PRIVATE_CANARY_PROMPT"
    frames = [pcm(1400), pcm(400), pcm(0)]

    class Session:
        async def send_realtime_input(self, *, audio):
            sent.put_nowait(audio.data)

        async def send_tool_response(self, *, function_responses):
            responses.put_nowait(function_responses)

        async def receive(self):
            assert [await sent.get() for _ in frames] == frames
            yield types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=[
                types.FunctionCall(id="1", name="ha_control_entity", args={
                    "entity_id": "todo.shopping_list", "action": "add_todo_item", "params": {"item": private_item},
                }),
                types.FunctionCall(id="2", name="gmail_search", args={"query": private_prompt}),
            ]))
            assert len(await responses.get()) == 2
            yield types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True))
            yield types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True))
            yield types.LiveServerMessage(usage_metadata=types.UsageMetadata(
                prompt_token_count=12, prompt_tokens_details=[types.ModalityTokenCount(modality="TEXT", token_count=7)],
                cache_tokens_details=[types.ModalityTokenCount(modality="TEXT", token_count=2)],
                response_token_count=8, response_tokens_details=[types.ModalityTokenCount(modality="TEXT", token_count=3)],
                thoughts_token_count=4,
            ))
            yield types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=[
                types.FunctionCall(id="3", name="end_session"),
            ]))
            await asyncio.Future()

    @asynccontextmanager
    async def connect(**kwargs):
        for index, frame in enumerate(frames):
            audio.mic_queue.put_nowait((frame, now + index * 0.05))
        yield Session()

    @asynccontextmanager
    async def client():
        yield SimpleNamespace(live=SimpleNamespace(connect=connect))

    monkeypatch.setattr(live_client, "_client", lambda _: SimpleNamespace(aio=client()))
    with caplog.at_level(logging.DEBUG, logger="ha_voice.telemetry"):
        assert await asyncio.wait_for(live.run_session(audio=audio, ignore_voice_before_ts=now + 0.03), 2)
    events = rows(path)
    conn = next(r for r in events if r["event"] == "session_connect")
    assert (conn["buffered_chunks"], conn["buffered_ms"]) == (3, 150.0) and conn["connect_ms"] >= 0
    turn = next(r for r in events if r["event"] == "turn_complete")
    assert (turn["echo_suppressed_chunks"], turn["voiced_chunks"], turn["unvoiced_chunks"]) == (1, 1, 1)
    assert (turn["peak_rms"], turn["mean_voiced_rms"], turn["voice_buffer_s"], turn["tools_count"]) == (1400, 400, 0.75, 2)
    assert any(r["event"] == "turn_interrupted" for r in events)
    tools = [r for r in events if r["event"] == "tool_call"]
    assert [(r["name"], r["ok"]) for r in tools] == [
        ("ha_control_entity", False), ("gmail_search", False), ("end_session", True),
    ]
    assert tools[0]["entity_id"] == "todo.shopping_list" and tools[0]["action"] == "add_todo_item"
    assert all(value not in path.read_text(encoding="utf-8") + caplog.text for value in (private_item, private_prompt))
    decisions = [r for r in events if r["event"] == "voice_id_decision"]
    assert [(r["verified"], r["short_circuit"]) for r in decisions] == [(False, False), (False, True)]
    assert decisions[0]["audio_ms"] == 750 and decisions[0]["inference_ms"] == 42
    verifier.verify_for_action.assert_awaited_once()
    usage = next(r for r in events if r["event"] == "usage_delta")
    assert [usage[k] for k in ("in_audio", "in_text", "in_cached_text", "out_audio", "out_text", "out_thoughts")] == [
        5, 7, 2, 5, 3, 4,
    ]
    assert events[-1]["event"] == "session_end" and events[-1]["reason"] == "end_session"
    assert events[-1]["est_usd"] > 0


def test_debug_cli_local_trace_and_sensitive_logger_levels(tmp_path, monkeypatch, capsys, caplog):
    path = tmp_path / "trace.jsonl"
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--test-wake-word", "--debug", "--debug-log", str(path)])
    third_party = ("httpx", "httpcore", "google_genai", "google.genai", "websockets")
    for name in ("ha_voice", *third_party):
        monkeypatch.setattr(logging.getLogger(name), "level", logging.NOTSET)
    detector = Mock(phrase="Alexa", probability_cutoff=0.8)
    audio = AudioEngine()

    async def open_listener(stack, settings):
        assert settings.debug_log_path == path
        assert logging.getLogger("ha_voice").level == logging.DEBUG
        assert all(logging.getLogger(name).level == logging.CRITICAL for name in third_party)
        assert logging.getLogger().level != logging.DEBUG
        return audio, detector

    async def detect(used_audio, used_detector, *, telemetry):
        assert used_audio is audio and used_detector is detector and telemetry.enabled
        telemetry.emit("wake_near_miss", prob=0.7, rms=100)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_open_wake_listener", open_listener)
    monkeypatch.setattr(cli, "wait_for_wake_word", detect)
    assert cli.main() == 130
    assert f"Debug telemetry enabled -> {path}" in capsys.readouterr().out
    assert [r["event"] for r in rows(path)] == ["session_config", "wake_near_miss"]
    assert "Telemetry | wake_near_miss" in caplog.text
