import asyncio
import io
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import types

from ha_voice import cli, live_client, usage
from ha_voice.config import Settings
from ha_voice.live_client import LiveClient, _TurnLatency
from ha_voice.usage import SessionUsageTracker, UsageLedger


def _modality(name, count):
    return types.ModalityTokenCount(modality=name, token_count=count)


@pytest.mark.parametrize("model", ["gemini-live-1", "gemini-4-live", "models/gemini-3.8-live", "unknown-live"])
def test_pricing_uses_modality_detail_and_does_not_double_bill_cache(model):
    tracker = SessionUsageTracker(model, usd_to_gbp=0.8)
    tracker.record(types.UsageMetadata(
        prompt_token_count=25,  # Full context can be larger than top-level count.
        prompt_tokens_details=[
            _modality("AUDIO", 2000), _modality("TEXT", 1000), _modality("IMAGE", 200), _modality("VIDEO", 100),
        ],
        cached_content_token_count=1800,
        cache_tokens_details=[_modality("AUDIO", 1000), _modality("TEXT", 600), _modality("IMAGE", 200)],
        tool_use_prompt_token_count=80,
        tool_use_prompt_tokens_details=[_modality("TEXT", 50), _modality("IMAGE", 30)],
        response_token_count=500,
        response_tokens_details=[_modality("AUDIO", 400), _modality("TEXT", 100)],
        thoughts_token_count=70,
    ))
    record = tracker.finish()
    assert record.usage_events == tracker.events == 1
    assert record.input_tokens == {"audio": 2000, "text": 1050, "visual": 330}
    assert record.cached_input_tokens == {"audio": 1000, "text": 600, "visual": 200}
    assert record.tool_input_tokens == {"audio": 0, "text": 50, "visual": 30}
    assert record.output_tokens == {"audio": 400, "text": 100, "visual": 0}
    assert record.thoughts_tokens == 70
    assert record.cost_usd == Decimal("0.009215")
    assert record.cost_gbp == Decimal("0.007372")


def test_fallback_to_audio_and_sum_multiple_duck_typed_usage_events():
    tracker = SessionUsageTracker("gemini-live-1")
    tracker.record(SimpleNamespace(
        prompt_token_count=400, cached_content_token_count=200, response_token_count=60,
        tool_use_prompt_token_count=100, thoughts_token_count=10,
        prompt_tokens_details=None, cache_tokens_details=None, response_tokens_details=None,
        tool_use_prompt_tokens_details=None,
    ))
    tracker.record({"prompt_token_count": 100, "response_token_count": 40})
    record = tracker.finish()
    assert record.usage_events == 2
    assert record.input_tokens == {"audio": 500, "text": 100, "visual": 0}
    assert record.cached_input_tokens["audio"] == 200
    assert record.output_tokens["audio"] == 100
    assert record.cost_usd == Decimal("0.00225")
    assert record.cost_gbp == Decimal("0.0017775")


def test_capped_cached_counts_do_not_discount_other_modalities_or_tool_tokens():
    tracker = SessionUsageTracker("gemini-live-1")
    tracker.record(types.UsageMetadata(
        prompt_tokens_details=[_modality("AUDIO", 100), _modality("TEXT", 10)],
        cache_tokens_details=[_modality("TEXT", 20)],
        tool_use_prompt_tokens_details=[_modality("TEXT", 15)],
    ))
    record = tracker.finish()
    assert record.cached_input_tokens == {"audio": 0, "text": 10, "visual": 0}
    assert record.cost_usd == Decimal("0.000311625")


def _record(ended_at, model="gemini-live-1"):
    tracker = SessionUsageTracker(model, usd_to_gbp=1)
    tracker.record(types.UsageMetadata(response_token_count=100_000))
    return tracker.finish().model_copy(update={
        "ended_at": ended_at, "started_at": ended_at - timedelta(seconds=62), "duration_s": 62,
    })


def test_ledger_atomic_persistence_and_calendar_aggregation(tmp_path, monkeypatch):
    path = tmp_path / "data" / "usage_ledger.json"
    ledger = UsageLedger(path)
    now = datetime(2026, 12, 19, 13, tzinfo=UTC)
    assert ledger.summarize(now=now).all_time.sessions == 0
    assert not path.exists()
    replace = os.replace
    writes = []

    def observe_replace(source, target):
        assert source.parent == target.parent
        assert source != target
        contents = json.loads(source.read_text(encoding="utf-8"))
        if target.exists():
            assert len(json.loads(target.read_text(encoding="utf-8"))) == len(contents) - 1
        writes.append(source)
        replace(source, target)

    monkeypatch.setattr(usage.os, "replace", observe_replace)
    endings = [now - timedelta(days=30), now, now - timedelta(days=1),
               now - timedelta(days=2), now - timedelta(days=3), now - timedelta(hours=1)]
    for ended in endings:
        ledger.append(_record(ended))
    assert len(writes) == 6 and not any(temp.exists() for temp in writes)
    summary = UsageLedger(path).summarize(monthly_credit_gbp=8, now=now)
    assert summary.month == "2026-12"
    assert (summary.today.sessions, summary.this_month.sessions, summary.all_time.sessions) == (2, 5, 6)
    assert (summary.today.cost_gbp, summary.this_month.cost_gbp, summary.all_time.cost_gbp) == (
        Decimal("2.4"), Decimal("6"), Decimal("7.2"),
    )
    assert summary.remaining_credit_pct == Decimal("25")
    assert [r.ended_at for r in summary.recent] == sorted(endings, reverse=True)[:5]
    assert ledger.summarize(monthly_credit_gbp=1, now=now).remaining_credit_pct == 0
    assert ledger.summarize(monthly_credit_gbp=0, now=now).remaining_credit_pct == 0


def test_recent_prefers_non_decisions_but_totals_include_every_record(tmp_path):
    ledger = UsageLedger(tmp_path / "usage_ledger.json")
    now = datetime(2026, 12, 19, 13, tzinfo=UTC)
    decisions = [_record(now - timedelta(minutes=i), "models/Gemini-Decision-2") for i in range(6)]
    for record in reversed(decisions):
        ledger.append(record)
    fallback = ledger.summarize(now=now)
    assert fallback.recent == tuple(decisions[:5])

    live = _record(now - timedelta(hours=1))
    worker = _record(now - timedelta(hours=2), "gemini-3.1-flash-lite")
    ledger.append(worker)
    ledger.append(live)
    summary = ledger.summarize(now=now)
    assert summary.recent == (live, worker)
    for totals in (summary.today, summary.this_month, summary.all_time):
        assert totals.sessions == 8
        assert totals.cost_gbp == fallback.today.cost_gbp + live.cost_gbp + worker.cost_gbp
    assert ledger.format_report().splitlines()[0] == "Gemini usage & cost estimates"


def test_request_url_logging_stays_muted_when_sdk_child_logger_enables_info(monkeypatch, caplog):
    for name in ("httpx", "httpx2", "httpcore", "google_genai", "google.genai", "websockets", "aiohttp"):
        logger = logging.getLogger(name)
        # Restore the shared logging state afterwards, including any added handler.
        for attr in ("level", "propagate", "handlers"):
            value = getattr(logger, attr)
            monkeypatch.setattr(logger, attr, value.copy() if attr == "handlers" else value)
    cli._suppress_transport_logs()
    # Pytest can attach its capture handler directly to non-propagating loggers;
    # the CLI's handler is on the root logger.
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        with caplog.at_level(logging.INFO):
            logging.getLogger("httpx").info("HTTP Request: https://example.invalid/private-test-path")
            logging.getLogger("httpx2").info("HTTP Request: https://example.invalid/private-test-path")
            with caplog.at_level(logging.INFO, logger="google_genai._api_client"):
                logging.getLogger("google_genai._api_client").info(
                    "HTTP Request: https://example.invalid/private-test-path"
                )
            logging.getLogger("ha_voice.test").info("Application logs still work.")
    finally:
        root.removeHandler(handler)
    assert output.getvalue() == "Application logs still work.\n"


@pytest.mark.parametrize("broken", [b"not json", b"\xff", b"{}", b"[null, {}, 123]"])
def test_ledger_recovers_from_corruption(tmp_path, broken):
    path = tmp_path / "usage_ledger.json"
    path.write_bytes(broken)
    ledger = UsageLedger(path)
    assert ledger.summarize().all_time.sessions == 0
    ledger.append(_record(datetime.now(UTC)))
    assert ledger.summarize().all_time.sessions == 1


def test_cost_command_is_local_and_exits_zero(tmp_path, monkeypatch, capsys):
    path = tmp_path / "usage_ledger.json"
    UsageLedger(path).append(_record(datetime.now(UTC)))
    monkeypatch.setenv("USAGE_LEDGER_PATH", str(path))
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--cost"])
    for name in ("HomeAssistantClient", "AlarmGuard", "AudioEngine", "LiveClient", "list_live_models"):
        monkeypatch.setattr(cli, name, Mock(side_effect=AssertionError(f"{name} must not be called")))
    assert cli.main() == 0
    output = capsys.readouterr().out
    assert all(label in output for label in ("Today:", "This Month", "All-Time:", "Recent Sessions", "£1.2000"))


@pytest.mark.parametrize(("abort", "counts", "duration"), [
    (False, (100, 200), 0.1), (True, (100, 200), 0.1), (False, (), 0.9), (False, (), 1.0),
])
async def test_live_session_records_metadata_and_flushes_at_exit(tmp_path, monkeypatch, caplog, abort, counts, duration):
    ledger_path = tmp_path / "usage_ledger.json"
    settings = Settings(usage_ledger_path=ledger_path, voice_id_enabled=False)
    frames = asyncio.Event()
    receives = 0

    class Session:
        async def receive(self):
            nonlocal receives
            receives += 1
            if receives == 1:
                for count in counts:
                    yield types.LiveServerMessage(usage_metadata=types.UsageMetadata(prompt_token_count=count))
                frames.set()
                if abort:
                    await asyncio.Future()

    @asynccontextmanager
    async def connect(**kwargs):
        yield Session()

    @asynccontextmanager
    async def client():
        yield SimpleNamespace(live=SimpleNamespace(connect=connect))

    @asynccontextmanager
    async def audio(*args, **kwargs):
        yield SimpleNamespace(
            mic_queue=asyncio.Queue(), clear_output=lambda: None, output_pending=lambda: False,
            last_speech_time=time.monotonic,
        )

    monkeypatch.setattr(live_client, "_client", lambda _: SimpleNamespace(aio=client()))
    monkeypatch.setattr(live_client, "AudioEngine", audio)

    class TestTracker(SessionUsageTracker):
        @property
        def duration_s(self):
            return duration

    monkeypatch.setattr(live_client, "SessionUsageTracker", TestTracker)
    live = LiveClient(settings, None)
    with caplog.at_level(logging.INFO):
        run = asyncio.create_task(live.run_session())
        if abort:
            await asyncio.wait_for(frames.wait(), 2)
            await live._on_alarm_armed("armed_away")
        assert await asyncio.wait_for(run, 2) is not abort
    summary = UsageLedger(ledger_path).summarize()
    if not counts and duration < 1:
        assert not ledger_path.exists() and not summary.recent
        assert "Session Cost |" not in caplog.text
        return
    assert len(summary.recent) == 1
    assert summary.recent[0].usage_events == len(counts)
    assert summary.recent[0].input_tokens["audio"] == sum(counts)
    assert summary.all_time.cost_usd == (Decimal("0.0009") if counts else Decimal(0))
    if not counts:
        assert "Est: unavailable" in caplog.text
    assert "Session Cost |" in caplog.text and "Month:" in caplog.text


def test_speech_only_turn_does_not_log_latency(caplog):
    with caplog.at_level(logging.INFO):
        _TurnLatency(last_voiced_ts=1.0, speech_end_ts=1.05).report()
    assert "Latency" not in caplog.text
