import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from ha_voice.config import Settings
from ha_voice.ha_client import HomeAssistantClient, SafetyError
from ha_voice.house_config import HouseConfig, load_house_config
from ha_voice.live_client import LiveClient
from ha_voice.policy import authorize_action
from ha_voice.safety import check_completion_speaker, check_write_allowed
from ha_voice.voice_id import VoiceVerdict


def test_missing_house_config_uses_example_defaults(tmp_path):
    settings = Settings(house_config_path=tmp_path / "data" / "house_config.json")
    example = Path(__file__).resolve().parents[1] / "house_config.example.json"
    assert settings.house_config == HouseConfig() == load_house_config(example)


def test_invalid_house_config_does_not_fall_back(tmp_path):
    path = tmp_path / "house_config.json"
    path.write_text('{"write_entities": "light.office"}', encoding="utf-8")
    with pytest.raises(ValidationError):
        HomeAssistantClient(Settings(house_config_path=path))


async def test_house_config_overrides_are_used_without_overriding_permanent_blocks(tmp_path):
    path = tmp_path / "data" / "house_config.json"
    path.parent.mkdir()
    blocked = {
        "alarm_control_panel.entry": "alarm_disarm",
        "lock.entry": "unlock",
        "siren.entry": "turn_off",
        "automation.entry": "turn_off",
        "script.entry": "turn_on",
        "scene.entry": "turn_on",
        "climate.entry": "turn_off",
        "switch.entry_motion_detection": "turn_off",
        "switch.heater_cutoff": "turn_off",
        "button.heater_acknowledge_fault": "press",
        "select.heater_safety_mode": "select_option",
        "light.restricted": "turn_on",
        "switch.restricted_entry": "turn_on",
    }
    path.write_text(json.dumps({
        "write_entities": [
            "light.desk", "media_player.desk", "button.heater_start", "select.heater_output", *blocked,
        ],
        "read_entities": ["light.desk", "camera.driveway"],
        "read_prefixes": ["sensor.outdoor_"],
        "denied_entities": ["light.restricted"],
        "denied_prefixes": ["switch.restricted_"],
        "aliases": {"desk lamp": "light.desk", "driveway": "camera.driveway", "entry lock": "lock.entry"},
        "room_device_hints": {"office": "Use the desk lamp"},
        "device_cheatsheet": "Desk lamp: light.desk.",
        "room_speakers": {"office": "media_player.desk"},
        "fireplace_on": "button.heater_start",
        "fireplace_off": "button.heater_acknowledge_fault",
        "fireplace_level": "select.heater_output",
        "fireplace_heat_levels": ["Low", "High"],
    }), encoding="utf-8")
    settings = Settings(house_config_path=path, ha_dry_run=True, default_room="office")
    house = settings.house_config
    alarm = SimpleNamespace(is_disarmed=lambda: True)
    verdict = VoiceVerdict(True, "Alex", 0.9, 5, "matched", tier="high")
    async with HomeAssistantClient(settings) as ha:
        assert (await ha.control_entity("Desk Lamp", "turn_on"))["entity_id"] == "light.desk"
        assert (await ha.get_state("sensor.outdoor_temperature"))["entity_id"] == "sensor.outdoor_temperature"
        assert set((await ha.get_home_summary())["entities"]) == {"light.desk"}
        assert await ha.get_camera_snapshot("driveway") is None
        with pytest.raises(SafetyError):
            await ha.control_entity("light.office", "turn_on")
        with pytest.raises(SafetyError, match="prohibited"):
            await ha.control_entity("entry lock", "unlock")
        for entity, action in blocked.items():
            assert not check_write_allowed(entity, action, house=house).allowed
            with pytest.raises(SafetyError, match="prohibited"):
                await ha.control_entity(entity, action)
        with pytest.raises(SafetyError, match="prohibited"):
            await ha.control_entity("fireplace", "turn_off", alarm_guard=alarm, voice_verdict=verdict)
        with pytest.raises(SafetyError, match="disarmed alarm"):
            await ha.control_entity("fireplace", "turn_on")
        with pytest.raises(SafetyError, match="configured fireplace heat option"):
            await ha.control_entity("fireplace", "select_option", {"option": "Level 1"})
        result = await ha.control_entity(
            "fireplace", "select_option", {"option": "Low"}, alarm_guard=alarm, voice_verdict=verdict,
        )
        assert result["entity_id"] == "select.heater_output"
        assert check_completion_speaker("media_player.desk", house=house).allowed
        assert not check_completion_speaker("media_player.living_room", house=house).allowed
        assert not authorize_action(
            "ha_control_entity", room="office", speaker="Alex", tier="grace",
            speaker_roles=settings.speaker_roles, entity_id="button.heater_start", house=house,
        ).allowed
        config = LiveClient(settings, ha)._config()
        for text in ("Use the desk lamp", "Desk lamp: light.desk.", "select.heater_output: Low, High", "sensor.outdoor_"):
            assert text in config.system_instruction
        control = next(fn for fn in config.tools[0].function_declarations if fn.name == "ha_control_entity")
        assert control.parameters.properties["params"].properties["option"].enum == ["Low", "High"]
