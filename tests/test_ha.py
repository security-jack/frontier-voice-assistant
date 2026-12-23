import json

import httpx
import pytest

from ha_voice.config import Settings
from ha_voice.ha_client import HomeAssistantClient, SafetyError
from ha_voice.safety import check_read_allowed, check_write_allowed


@pytest.mark.parametrize("entity", [
    "button.fireplace_turn_on", "esphome.fireplace_ignite",
    "climate.main_thermostat", "switch.smoke_hall",
    "siren.hall", "lock.front", "alarm_control_panel.home", "automation.lights", "script.lights",
    "switch.front_motion_detection", "light.unlisted", "light.upstairs,lock.front",
])
def test_write_denials(entity):
    assert not check_write_allowed(entity, "turn_on").allowed


@pytest.mark.parametrize("entity", [
    "climate.main_thermostat", "camera.garden", "calendar.local_events",
    "sensor.local_rain", "binary_sensor.smoke_hall", "binary_sensor.fireplace_power",
])
def test_permitted_reads(entity):
    assert check_read_allowed(entity).allowed


@pytest.mark.parametrize("dry_run", [True, False])
async def test_invalid_entities_and_target_overrides_never_reach_http(dry_run):
    def unexpected(request):
        pytest.fail(f"Unexpected request: {request.url.path}")

    transport = httpx.MockTransport(unexpected)
    async with HomeAssistantClient(Settings(ha_dry_run=dry_run), transport=transport) as ha:
        for params in [{"entity_id": "lock.front"}, {"target": {"area_id": "all"}}, {"device_id": "all"}]:
            with pytest.raises(SafetyError):
                await ha.control_entity("light.upstairs", "turn_on", params)
        with pytest.raises(SafetyError):
            await ha.control_entity("media_player.kitchen", "volume_set", {"volume_level": True})
        with pytest.raises(SafetyError):
            await ha.control_entity("light.upstairs", "media_play")
        with pytest.raises(SafetyError):
            await ha.get_state("sensor.local_foo/../../states")
        with pytest.raises(SafetyError):
            await ha.get_camera_snapshot("camera.unlisted")
        with pytest.raises(SafetyError):
            await ha.get_camera_snapshot("climate.main_thermostat")
        if dry_run:
            assert (await ha.get_home_summary())["dry_run"] is True
            assert await ha.get_camera_snapshot("camera.garden") is None
            await ha.send_completion_callback("living_room", "Done", "Details")


async def test_exact_rest_calls_and_private_attributes_are_not_returned():
    requests = []
    jpeg = b"\xff\xd8example\xff\xd9"

    def route(request):
        requests.append(request)
        if request.url.path.startswith("/api/camera_proxy/"):
            return httpx.Response(200, content=jpeg, headers={"Content-Type": "image/jpeg"})
        return httpx.Response(200, json={"state": "idle", "attributes": {"entity_picture": "/private"}})

    transport = httpx.MockTransport(route)
    async with HomeAssistantClient(Settings(ha_dry_run=False), transport=transport) as ha:
        await ha.control_entity("todo.shopping_list", "add_todo_item", {"item": "  tea  "})
        assert (await ha.get_state("camera.front_door"))["attributes"] == {}
        assert await ha.get_camera_snapshot("camera.front_door") == jpeg
    assert [(request.method, request.url.path) for request in requests] == [
        ("POST", "/api/services/todo/add_item"),
        ("GET", "/api/states/camera.front_door"),
        ("GET", "/api/camera_proxy/camera.front_door"),
    ]
    assert json.loads(requests[0].content) == {"entity_id": "todo.shopping_list", "item": "tea"}


@pytest.mark.parametrize(("hour", "voice", "room", "expect_tts"), [
    (23, True, "living_room", False), (6, True, "living_room", False),
    (7, True, "living_room", True), (10, False, "living_room", False),
    (10, True, "lock.front", False),
])
async def test_completion_honours_quiet_hours(monkeypatch, hour, voice, room, expect_tts):
    from datetime import datetime

    monkeypatch.setattr("ha_voice.ha_client.datetime", type("Clock", (), {
        "now": staticmethod(lambda: datetime(2026, 1, 1, hour)),
    }))
    requests = []

    def route(request):
        requests.append(request.url.path)
        return httpx.Response(200)

    async with HomeAssistantClient(Settings(ha_dry_run=False), transport=httpx.MockTransport(route)) as ha:
        await ha.send_completion_callback(room, "Done", "Details", voice)
    assert "/api/services/notify/mobile_app_owner_phone" in requests
    assert ("/api/services/tts/speak" in requests) is expect_tts
