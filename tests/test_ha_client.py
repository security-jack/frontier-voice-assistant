import json
from datetime import datetime
from types import SimpleNamespace

import pytest
import respx

from ha_voice.alarm_guard import AlarmGuard
from ha_voice.config import Settings
from ha_voice.ha_client import HomeAssistantClient, SafetyError
from ha_voice.house_config import DEFAULT_HOUSE
from ha_voice.voice_id import VoiceVerdict

FIREPLACE_ON, FIREPLACE_OFF, FIREPLACE_LEVEL = DEFAULT_HOUSE.fireplace_entities

HA_URL = "http://ha.test"


@pytest.fixture
def live_settings():
    return Settings(ha_url=HA_URL, ha_token="synthetic-ha-unit-test", ha_dry_run=False,
                    quiet_hours_start=22, quiet_hours_end=7)


async def test_dry_run_never_sends_http():
    with respx.mock() as router:
        async with HomeAssistantClient(Settings(ha_url=HA_URL, ha_dry_run=True)) as ha:
            assert await ha.control_entity("light.upstairs", "turn_off") == {
                "accepted": True, "dry_run": True, "entity_id": "light.upstairs", "action": "turn_off",
            }
            assert await ha.get_state("light.upstairs") == {
                "entity_id": "light.upstairs", "dry_run": True, "state": "on", "attributes": {"brightness": 128},
            }
            assert await ha.get_camera_snapshot("camera.garden") is None
            await ha.send_completion_callback("living_room", "Done", "Details")
        assert not router.calls


@pytest.mark.parametrize("entity", [
    "lock.front", "climate.main_thermostat", "switch.smoke_hall", "light.fireplace",
    "switch.fireplace_safety_cutoffs_enabled", "switch.fireplace_rf_tx_enabled",
    "button.fireplace_acknowledge_safety_fault", "automation.fireplace_safety",
    "alarm_control_panel.home_alarm", "switch.alarm_panel_chime", "media_player.alarm_panel_tts",
])
async def test_blocked_writes_never_send_http(live_settings, entity):
    with respx.mock() as router:
        async with HomeAssistantClient(live_settings) as ha:
            with pytest.raises(SafetyError, match="prohibited"):
                await ha.control_entity(entity, "turn_off")
        assert not router.calls


async def test_live_read_and_write_use_expected_endpoints(live_settings):
    with respx.mock(base_url=HA_URL) as router:
        service = router.post("/api/services/todo/add_item").respond(200)
        state = router.get("/api/states/camera.front_door").respond(200, json={
            "state": "idle", "attributes": {"entity_picture": "/private", "temperature": 19, "humidity": {"value": 5}},
        })
        async with HomeAssistantClient(live_settings) as ha:
            assert (await ha.control_entity("todo.shopping_list", "add_todo_item", {"item": "  tea  "}))["dry_run"] is False
            assert (await ha.get_state("camera.front_door"))["attributes"] == {"temperature": 19}
        assert json.loads(service.calls.last.request.content) == {"entity_id": "todo.shopping_list", "item": "tea"}
        assert state.call_count == 1


@pytest.mark.parametrize(("alias", "entity"), [
    ("office light", "light.office"), ("office fan", "fan.office"),
    ("bedroom light", "light.bedroom"), ("bedroom fan", "fan.bedroom"),
    ("upstairs lights", "light.upstairs"), ("downstairs lights", "light.downstairs"),
    ("kitchen light", "switch.kitchen_main"),
    ("main kitchen light", "switch.kitchen_main"),
    ("kitchen under cupboard", "switch.kitchen_under_cupboard"),
    ("under cupboard lights", "switch.kitchen_under_cupboard"),
    ("utility lights", "switch.utility_lights"),
    ("garage lights", "switch.garage_lights"),
    ("living room sonos", "media_player.living_room"), ("lounge speaker", "media_player.living_room"),
    ("kitchen sonos", "media_player.kitchen"), ("upstairs sonos", "media_player.upstairs"),
    ("tv", "media_player.living_room_tv"), ("living room tv", "media_player.living_room_tv"),
])
async def test_exact_friendly_aliases(alias, entity):
    async with HomeAssistantClient(Settings()) as ha:
        assert (await ha.get_state(alias))["entity_id"] == entity
        assert (await ha.control_entity(alias, "turn_on"))["entity_id"] == entity


async def test_fan_light_and_alarm_use_exact_requests(live_settings):
    with respx.mock(base_url=HA_URL) as router:
        fan = router.post("/api/services/fan/toggle").respond(200)
        light = router.post("/api/services/light/turn_on").respond(200)
        router.get("/api/states/alarm_control_panel.home_alarm").respond(
            200, json={"state": "disarmed", "attributes": {"message": "private"}},
        )
        async with HomeAssistantClient(live_settings) as ha:
            await ha.control_entity("Office Fan", "toggle")
            await ha.control_entity("office light", "turn_on", {"brightness_pct": 55})
            state = await ha.get_state("alarm_control_panel.home_alarm")
            assert state["state"] == "disarmed" and state["attributes"] == {}
            for brightness in (0, 101, True, 20.5, "55"):
                with pytest.raises(SafetyError, match="brightness_pct"):
                    await ha.control_entity("office light", "turn_on", {"brightness_pct": brightness})
            for alias, action in (("office light", "turn_off"), ("office fan", "turn_on")):
                with pytest.raises(SafetyError):
                    await ha.control_entity(alias, action, {"brightness_pct": 50})
        assert json.loads(fan.calls.last.request.content) == {"entity_id": "fan.office"}
        assert json.loads(light.calls.last.request.content) == {"entity_id": "light.office", "brightness_pct": 55}
        assert fan.call_count == light.call_count == 1


@pytest.mark.parametrize(("alias", "action", "params", "entity", "service"), [
    ("fireplace", "turn_on", None, FIREPLACE_ON, "button/press"),
    ("gas fireplace", "turn_off", None, FIREPLACE_OFF, "button/press"),
    ("fireplace", "select_option", {"option": "Off"}, FIREPLACE_LEVEL, "select/select_option"),
    ("gas fireplace", "select_option", {"option": "Level 6"}, FIREPLACE_LEVEL, "select/select_option"),
])
async def test_fireplace_http_requires_both_checks(live_settings, alias, action, params, entity, service):
    alarm = AlarmGuard(live_settings)
    matched = VoiceVerdict(True, "Alex", 0.85, 20, "matched", tier="high")
    with respx.mock(base_url=HA_URL) as router:
        route = router.post(f"/api/services/{service}").respond(200)
        state = router.get(f"/api/states/{FIREPLACE_LEVEL}").respond(200, json={"state": "Off"})
        async with HomeAssistantClient(live_settings) as ha:
            with pytest.raises(SafetyError, match="confirmed disarmed"):
                await ha.control_entity(alias, action, params, voice_verdict=matched)
            await alarm._update("disarmed", connected=True)
            with pytest.raises(SafetyError, match="verified speaker"):
                await ha.control_entity(alias, action, params, alarm_guard=alarm)
            with pytest.raises(SafetyError, match="high-confidence"):
                await ha.control_entity(alias, action, params, alarm_guard=alarm,
                                        voice_verdict=VoiceVerdict(True, "Alex", 0.85, 20, "matched"))
            if entity == FIREPLACE_LEVEL:
                with pytest.raises(SafetyError, match="configured fireplace heat option"):
                    await ha.control_entity(alias, action, {"option": "Level 7"},
                                            alarm_guard=alarm, voice_verdict=matched)
            assert route.call_count == 0
            assert (await ha.control_entity(alias, action, params, alarm_guard=alarm, voice_verdict=matched))["accepted"]
            assert (await ha.get_state(alias))["state"] == "Off"
        assert json.loads(route.calls.last.request.content) == {"entity_id": entity, **(params or {})}
        assert route.call_count == state.call_count == 1


@pytest.mark.parametrize("body", [
    b"[]", b"null", b'"idle"', b"{}", b'{"state": 123}', b'{"state": "on", "attributes": []}',
    b'{"state": "on", "attributes": null}', b"not json",
])
async def test_malformed_state_returns_structured_error(live_settings, body):
    with respx.mock(base_url=HA_URL) as router:
        router.get("/api/states/light.upstairs").respond(200, content=body)
        async with HomeAssistantClient(live_settings) as ha:
            assert await ha.get_state("light.upstairs") == {
                "entity_id": "light.upstairs", "dry_run": False, "error": "Malformed Home Assistant state response.",
            }


async def test_malformed_state_does_not_break_home_summary(live_settings):
    with respx.mock() as router:
        router.get(f"{HA_URL}/api/states/light.upstairs").respond(200, json=[])
        router.route(method="GET", host="ha.test").respond(200, json={"state": "off", "attributes": {}})
        async with HomeAssistantClient(live_settings) as ha:
            summary = await ha.get_home_summary()
    assert summary["entities"]["light.upstairs"] == {"error": "Malformed Home Assistant state response."}
    assert summary["entities"]["light.office"] == {"state": "off", "attributes": {}}
    assert not any(entity.startswith("camera.") for entity in summary["entities"])


@pytest.mark.parametrize(("hour", "expect_tts"), [(22, False), (6, False), (7, True), (21, True)])
async def test_quiet_hours_only_suppress_sonos(live_settings, monkeypatch, hour, expect_tts):
    monkeypatch.setattr("ha_voice.ha_client.datetime", SimpleNamespace(now=lambda: datetime(2026, 1, 1, hour)))
    with respx.mock(base_url=HA_URL, assert_all_called=False) as router:
        phone = router.post("/api/services/notify/mobile_app_owner_phone").respond(200)
        tts = router.post("/api/services/tts/speak").respond(200)
        async with HomeAssistantClient(live_settings) as ha:
            await ha.send_completion_callback("living_room", "Done", "Details")
        assert phone.call_count == 1
        assert json.loads(phone.calls.last.request.content)["message"] == "Details"
        assert tts.call_count == int(expect_tts)
        if expect_tts:
            assert json.loads(tts.calls.last.request.content) == {
                "entity_id": "tts.home_assistant_cloud", "media_player_entity_id": "media_player.living_room",
                "message": "Done",
            }
