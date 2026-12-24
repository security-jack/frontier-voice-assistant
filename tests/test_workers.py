import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from google.genai import types

from ha_voice.alarm_guard import AlarmGuard
from ha_voice.audio import AudioEngine
from ha_voice.config import Settings
from ha_voice.ha_client import HomeAssistantClient
from ha_voice.house_config import DEFAULT_HOUSE
from ha_voice.live_client import LiveClient
from ha_voice.voice_id import VoiceVerdict

FIREPLACE_ON, FIREPLACE_OFF, FIREPLACE_LEVEL = DEFAULT_HOUSE.fireplace_entities


async def test_live_loop_handles_turn_boundaries_camera_barge_in_and_end(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path)
    audio = AudioEngine()
    mic_sent = asyncio.Event()
    jpeg = b"jpeg-fixture"
    turns = 0
    outgoing = []
    tools_done = asyncio.Event()

    class FakeSession:
        async def send_realtime_input(self, **kwargs):
            outgoing.append(kwargs)
            if "audio" in kwargs:
                mic_sent.set()

        async def send_tool_response(self, **kwargs):
            outgoing.append(kwargs)
            tools_done.set()

        async def receive(self):
            nonlocal turns
            turns += 1
            await mic_sent.wait()
            if turns == 1:
                yield types.LiveServerMessage(server_content=types.LiveServerContent(
                    model_turn=types.Content(parts=[types.Part(
                        inline_data=types.Blob(data=b"\x01\x00", mime_type="audio/pcm;rate=24000"),
                    )]),
                ))
                return
            yield types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True))
            yield types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=[
                types.FunctionCall(id="1", name="ha_get_camera_snapshot", args={
                    "camera_entity_id": "camera.front_door",
                }),
                types.FunctionCall(id="2", name="end_session"),
                types.FunctionCall(id="3", name="ha_get_state", args={"entity_id": "light.upstairs"}),
            ]))
            await asyncio.Event().wait()

    played = []
    monkeypatch.setattr(audio, "enqueue_output", played.append)
    monkeypatch.setattr(audio, "clear_output", lambda: played.append("cleared"))
    async with HomeAssistantClient(settings) as ha:
        monkeypatch.setattr(ha, "get_camera_snapshot", AsyncMock(return_value=jpeg))
        get_state = AsyncMock()
        monkeypatch.setattr(ha, "get_state", get_state)
        live = LiveClient(settings, ha)
        config = live._config()
        assert len(config.tools[0].function_declarations) == 11
        audio.mic_queue.put_nowait((b"\0" * 1600, time.monotonic()))
        await asyncio.wait_for(live._session(FakeSession(), audio), timeout=2)
        get_state.assert_not_awaited()
    assert turns == 2
    assert played == [b"\x01\x00", "cleared"]
    assert outgoing[0]["audio"].mime_type == "audio/pcm;rate=16000"
    assert outgoing[1]["media"].data == jpeg
    assert [response.id for response in outgoing[2]["function_responses"]] == ["1", "2", "3"]
    assert tools_done.is_set()


def test_prompt_and_tools_describe_the_approved_house(tmp_path):
    settings = Settings()
    config = LiveClient(settings, None)._config()
    assert all(entity in config.system_instruction for entity in DEFAULT_HOUSE.write_entities)
    assert "Response length rules (strict):" in config.system_instruction
    assert "1 to 4 words max." in config.system_instruction
    tools = {tool.name: tool for tool in config.tools[0].function_declarations}
    assert "gmail_search" not in tools
    assert {name for name in tools if name.startswith("ha_")} == {
        "ha_control_entity", "ha_get_state", "ha_list_home_summary", "ha_get_camera_snapshot",
    }
    control = tools["ha_control_entity"].parameters.properties
    assert {"press", "select_option"} <= set(control["action"].enum)
    assert {"brightness_pct", "option"} <= set(control["params"].properties)


@pytest.mark.parametrize(("action", "params", "entity", "canonical_action"), [
    ("turn_on", None, FIREPLACE_ON, "press"),
    ("turn_off", None, FIREPLACE_OFF, "press"),
    ("select_option", {"option": "Level 2"}, FIREPLACE_LEVEL, "select_option"),
    ("select_option", {"option": "Off"}, FIREPLACE_LEVEL, "select_option"),
])
async def test_fireplace_tool_never_reuses_cached_voice_or_bypasses_alarm(
    tmp_path, action, params, entity, canonical_action,
):
    settings = Settings()
    guard = AlarmGuard(settings)
    ha = SimpleNamespace(control_entity=AsyncMock(return_value={"accepted": True}))
    matched = VoiceVerdict(True, "Alex", 0.9, 5, "matched", tier="high")
    impostor = VoiceVerdict(False, "Alex", 0.15, 5, "no_match")
    verifier = SimpleNamespace(
        completed_verdict=lambda: matched, verify_for_action=AsyncMock(return_value=impostor),
        clear_grace=Mock(),
    )
    args = {"entity_id": "gas fireplace", "action": action, "params": params}
    offline = LiveClient(settings, ha, voice_verifier=verifier)
    assert (await offline._call("ha_control_entity", args))[0]["ok"] is False
    live = LiveClient(settings, ha, alarm_guard=guard, voice_verifier=verifier)
    assert (await live._call("ha_control_entity", args))[0]["ok"] is False
    verifier.verify_for_action.assert_not_awaited()
    await guard._update("disarmed", connected=True)
    bypassed = LiveClient(Settings(voice_id_enabled=False), ha, alarm_guard=guard)
    assert (await bypassed._call("ha_control_entity", args))[0]["ok"] is False
    assert (await live._call("ha_control_entity", args))[0]["ok"] is False
    verifier.verify_for_action.assert_awaited_once()

    async def arm_during_verification(*, require_high_tier):
        await guard._update("arming", connected=True)
        return matched

    verifier.verify_for_action.side_effect = arm_during_verification
    assert (await live._call("ha_control_entity", args))[0]["ok"] is False
    ha.control_entity.assert_not_awaited()
    await guard._update("disarmed", connected=True)
    verifier.verify_for_action.side_effect = None
    verifier.verify_for_action.return_value = matched
    assert (await live._call("ha_control_entity", args))[0]["accepted"]
    ha.control_entity.assert_awaited_once_with(entity, canonical_action, params, alarm_guard=guard, voice_verdict=matched)


async def test_camera_cancellation_while_waiting_for_send_lock(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path, ha_dry_run=True)
    audio = AudioEngine()
    audio.mic_queue.put_nowait((b"\0" * 1600, time.monotonic()))
    mic_started = asyncio.Event()
    release_mic = asyncio.Event()
    ready_to_send = asyncio.Event()
    outgoing = []

    class FakeSession:
        async def send_realtime_input(self, **kwargs):
            if "audio" in kwargs:
                mic_started.set()
                await release_mic.wait()
            else:
                outgoing.append(kwargs["media"].data)

        async def send_tool_response(self, *, function_responses):
            outgoing.append([response.id for response in function_responses])

        async def receive(self):
            await mic_started.wait()
            yield types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=[
                types.FunctionCall(id="cancelled", name="ha_get_camera_snapshot",
                                   args={"camera_entity_id": "camera.front_door"}),
                types.FunctionCall(id="keep", name="ha_get_camera_snapshot",
                                   args={"camera_entity_id": "camera.garden_live_view"}),
                types.FunctionCall(id="end", name="end_session"),
            ]))
            await ready_to_send.wait()
            yield types.LiveServerMessage(tool_call_cancellation=types.LiveServerToolCallCancellation(ids=["cancelled"]))
            release_mic.set()
            await asyncio.Future()

    async with HomeAssistantClient(settings) as ha:
        monkeypatch.setattr(ha, "get_camera_snapshot", AsyncMock(side_effect=[b"private", b"permitted"]))
        live = LiveClient(settings, ha)
        original_call = live._call

        async def call(name, args, **kwargs):
            result = await original_call(name, args, **kwargs)
            if name == "end_session":
                ready_to_send.set()
            return result

        monkeypatch.setattr(live, "_call", call)
        await asyncio.wait_for(live._session(FakeSession(), audio), 2)
    assert outgoing == [b"permitted", ["keep", "end"]]


@pytest.mark.parametrize("blocked_phase", ["connect", "audio", "session", "teardown"])
async def test_live_deadlines_cover_connection_and_session_lifecycle(tmp_path, monkeypatch, blocked_phase):
    from ha_voice import live_client

    settings = Settings(data_dir=tmp_path, max_session_seconds=15)
    live = LiveClient(settings, None)
    real_timeout = asyncio.timeout
    timeouts = []
    exited = []

    def timeout(seconds):
        timeouts.append(seconds)
        should_expire = seconds == (20 if blocked_phase == "connect" else 15)
        return real_timeout(0 if should_expire else None)

    async def block_at(phase):
        if blocked_phase == phase:
            await asyncio.Future()

    @asynccontextmanager
    async def connect(**kwargs):
        await block_at("connect")
        try:
            yield object()
        finally:
            exited.append("connection")

    @asynccontextmanager
    async def client():
        try:
            yield SimpleNamespace(live=SimpleNamespace(connect=connect))
        finally:
            exited.append("client")

    @asynccontextmanager
    async def audio(*args, **kwargs):
        await block_at("audio")
        try:
            yield object()
        finally:
            await block_at("teardown")

    async def session(*args):
        await block_at("session")

    monkeypatch.setattr(live_client, "asyncio", SimpleNamespace(
        timeout=timeout, create_task=asyncio.create_task, CancelledError=asyncio.CancelledError,
    ))
    monkeypatch.setattr(live_client, "_client", lambda _: SimpleNamespace(aio=client()))
    monkeypatch.setattr(live_client, "AudioEngine", audio)
    monkeypatch.setattr(live, "_session", session)
    if blocked_phase == "connect":
        with pytest.raises(TimeoutError):
            await live.run_session()
        assert exited == ["client"]
    else:
        await live.run_session()
        assert exited == ["connection", "client"]
    assert timeouts == [15, 20]
