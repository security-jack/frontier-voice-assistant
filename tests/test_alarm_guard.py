import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from ha_voice import alarm_guard, live_client
from ha_voice.alarm_guard import AlarmGuard, AlarmSnapshot, fetch_alarm_state
from ha_voice.config import Settings
from ha_voice.live_client import LiveClient

CANARY = "synthetic-alarm-credential-do-not-log"


@pytest.mark.parametrize("state", [
    "disarmed", "armed_away", "armed_home", "armed_night", "arming", "pending",
    "triggered", "unknown", "unavailable", "", None,
])
async def test_only_disarmed_allows(state):
    guard = AlarmGuard(Settings())
    await guard._update(state, connected=True)
    assert guard.is_disarmed() is (state == "disarmed")


async def test_rest_disarmed_never_authorizes_and_connected_snapshot_expires():
    guard = AlarmGuard(Settings(alarm_stale_seconds=30))
    assert not guard.is_disarmed()
    await guard._update("disarmed", connected=False)
    assert not guard.is_disarmed()
    guard.snapshot = AlarmSnapshot("disarmed", time.monotonic() - 31, True)
    assert not guard.is_disarmed()
    await guard._update(None, connected=False)
    assert not guard.is_disarmed()


async def test_rest_checks_live_entity_and_suppresses_server_errors(caplog):
    settings = Settings(ha_url="https://ha.test", ha_token=CANARY)

    def good(request):
        assert request.method == "GET"
        assert request.url.path == f"/api/states/{settings.ha_alarm_entity}"
        assert request.headers["Authorization"] == f"Bearer {CANARY}"
        return httpx.Response(200, json={"state": "disarmed"})

    def error(request):
        raise httpx.ReadError(f"server reflected {CANARY}")

    assert await fetch_alarm_state(settings, transport=httpx.MockTransport(good)) == "disarmed"
    assert await fetch_alarm_state(settings, transport=httpx.MockTransport(error)) is None
    assert "REST refresh failed" in caplog.text and CANARY not in caplog.text


def _event(settings, state, entity=None):
    return {
        "id": 1, "type": "event", "event": {"event_type": "state_changed", "data": {
            "entity_id": entity or settings.ha_alarm_entity,
            "new_state": {"state": state} if state is not None else None,
        }},
    }


async def test_subscribe_event_and_reconnect_without_logging_token(monkeypatch, caplog):
    settings = Settings(ha_url="https://ha.test", ha_token=CANARY)
    callback = AsyncMock()
    guard = AlarmGuard(settings, callback)
    sockets = asyncio.Queue()

    class Socket:
        def __init__(self):
            self.messages = asyncio.Queue()
            self.messages.put_nowait({"type": "auth_required"})

        async def send(self, raw):
            data = json.loads(raw)
            if data["type"] == "auth":
                assert data["access_token"] == CANARY
                self.messages.put_nowait({"type": "auth_ok"})
            elif data["type"] == "subscribe_events":
                assert data["event_type"] == "state_changed"
                self.messages.put_nowait({"type": "result", "id": 1, "success": True})
            elif data["type"] == "get_states":
                self.messages.put_nowait({"type": "result", "id": 2, "success": True,
                                          "result": [{"entity_id": settings.ha_alarm_entity, "state": "disarmed"}]})

        async def recv(self):
            item = await self.messages.get()
            if item is None:
                raise OSError(f"untrusted error {CANARY}")
            return json.dumps(item)

    @asynccontextmanager
    async def connect(url, **kwargs):
        assert url == "wss://ha.test/api/websocket"
        assert kwargs["ping_interval"] > 0 and kwargs["logger"].disabled
        socket = Socket()
        sockets.put_nowait(socket)
        yield socket

    monkeypatch.setattr(alarm_guard, "_NoRedirect", connect)
    rest = AsyncMock(return_value="disarmed")
    monkeypatch.setattr(alarm_guard, "fetch_alarm_state", rest)
    with caplog.at_level(logging.DEBUG):
        async with guard:
            socket = await asyncio.wait_for(sockets.get(), 2)
            assert guard.snapshot.connected and guard.is_disarmed()
            socket.messages.put_nowait(_event(settings, "armed_home", entity="alarm_control.other"))
            await asyncio.sleep(0)
            assert guard.is_disarmed()
            socket.messages.put_nowait(_event(settings, "armed_away"))
            await asyncio.sleep(0)
            assert not guard.is_disarmed()
            callback.assert_awaited_once_with("armed_away")
            socket.messages.put_nowait(None)
            await asyncio.sleep(0)
            assert not guard.snapshot.connected and not guard.is_disarmed()
            assert await alarm_guard.fetch_alarm_state(settings) == "disarmed"
            assert not guard.is_disarmed()
            assert await asyncio.wait_for(sockets.get(), 2) is not socket
            assert guard.is_disarmed()
    assert "WebSocket unavailable" in caplog.text and CANARY not in caplog.text


async def test_healthy_ws_refresh_renews_confirmation_and_detects_arm_without_event():
    settings = Settings(alarm_stale_seconds=0.3)
    callback = AsyncMock()
    guard = AlarmGuard(settings, callback)
    await guard._update("disarmed", connected=True)
    first_confirmation = guard.snapshot.last_confirmed
    requested = asyncio.Queue()
    responses = asyncio.Queue()

    class Socket:
        async def send(self, raw):
            command = json.loads(raw)
            assert command["type"] == "get_states"
            requested.put_nowait(command["id"])

        async def recv(self):
            return json.dumps(await responses.get())

    monitor = asyncio.create_task(guard._watch(Socket()))
    try:
        for state in ("disarmed", "armed_home"):
            command_id = await asyncio.wait_for(requested.get(), 2)
            responses.put_nowait({"type": "result", "id": command_id, "success": True, "result": [
                {"entity_id": settings.ha_alarm_entity, "state": state},
            ]})
            await asyncio.sleep(0)
            assert guard.snapshot.last_confirmed > first_confirmation and guard.snapshot.connected
            assert guard.is_disarmed() is (state == "disarmed")
        callback.assert_awaited_once_with("armed_home")
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)


@pytest.mark.parametrize("health", ["arming", "failed_refresh", "expired"])
async def test_alarm_refuses_start_and_cancels_live_audio_and_connection(tmp_path, monkeypatch, health):
    settings = Settings(ha_dry_run=False, alarm_guard_enabled=False, alarm_stale_seconds=0.2)
    assert settings.alarm_guard_required
    guard = AlarmGuard(settings)
    live = LiveClient(settings, None, alarm_guard=guard)
    opened = []
    exited = []
    send_started = asyncio.Event()
    stopped_sending = asyncio.Event()
    cleared = []

    class Session:
        async def send_realtime_input(self, **kwargs):
            try:
                send_started.set()
                await asyncio.Future()
            finally:
                stopped_sending.set()

        async def receive(self):
            await asyncio.Future()
            yield

    @asynccontextmanager
    async def client():
        opened.append("client")
        yield SimpleNamespace(live=SimpleNamespace(connect=connection))

    @asynccontextmanager
    async def connection(**kwargs):
        try:
            yield Session()
        finally:
            exited.append("connection")

    @asynccontextmanager
    async def audio(*args, **kwargs):
        mic_queue = asyncio.Queue()
        mic_queue.put_nowait((b"\0" * 1600, time.monotonic()))
        try:
            yield SimpleNamespace(
                mic_queue=mic_queue, clear_output=lambda: cleared.append(True),
                output_pending=lambda: False, last_speech_time=time.monotonic,
            )
        finally:
            exited.append("audio")

    monkeypatch.setattr(live_client, "_client", lambda _: SimpleNamespace(aio=client()))
    monkeypatch.setattr(live_client, "AudioEngine", audio)
    assert not await live.run_session()
    assert not opened
    messages = asyncio.Queue()
    messages.put_nowait({"type": "auth_required"})
    refresh_sent = asyncio.Event()

    class Socket:
        async def send(self, raw):
            data = json.loads(raw)
            if data["type"] == "auth":
                messages.put_nowait({"type": "auth_ok"})
            elif data["id"] == 1:
                messages.put_nowait({"type": "result", "id": 1, "success": True})
            elif data["id"] == 2:
                messages.put_nowait({"type": "result", "id": 2, "success": True,
                                     "result": [{"entity_id": settings.ha_alarm_entity, "state": "disarmed"}]})
            else:
                refresh_sent.set()
                if health == "failed_refresh":
                    messages.put_nowait({"type": "result", "id": data["id"], "success": False})

        async def recv(self):
            return json.dumps(await messages.get())

    @asynccontextmanager
    async def socket(*args, **kwargs):
        yield Socket()

    monkeypatch.setattr(alarm_guard, "_NoRedirect", socket)
    async with guard:
        assert guard.is_disarmed()
        task = asyncio.create_task(live.run_session())
        await asyncio.wait_for(send_started.wait(), 2)
        if health == "arming":
            messages.put_nowait(_event(settings, "armed_away"))
        else:
            await asyncio.wait_for(refresh_sent.wait(), 2)
        await asyncio.wait_for(task, 2)
        assert not guard.is_disarmed()
        if health != "arming":
            assert not guard.snapshot.connected
        assert cleared
    assert exited == ["audio", "connection"]
    assert stopped_sending.is_set()
