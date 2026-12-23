import pytest

from ha_voice.house_config import DEFAULT_HOUSE
from ha_voice.safety import check_completion_speaker, check_read_allowed, check_write_allowed

FIREPLACE_ON, FIREPLACE_OFF, FIREPLACE_LEVEL = DEFAULT_HOUSE.fireplace_entities


@pytest.mark.parametrize("entity", [
    "switch.fireplace", "light.lounge_fireplace", "button.fireplace_emergency_off",
    "esphome.fireplace_ignite_at_level", "switch.fireplace_safety_cutoffs_enabled",
    "switch.fireplace_rf_tx_enabled", "button.fireplace_acknowledge_safety_fault",
    "select.living_room_fireplace_rf_tx_power", "automation.fireplace_emergency_shutoff",
    "binary_sensor.fireplace_power", "sensor.fireplace_room_temperature",
    "climate.main_thermostat", "switch.smoke_hall", "switch.smoke_kitchen",
    "siren.hall", "lock.front", "alarm_control_panel.home", "alarm_control_panel.home_alarm",
    "switch.alarm_panel_chime", "media_player.alarm_panel_tts", "automation.lights", "script.lights",
    "switch.front_motion_detection",
])
def test_hard_blocked_writes(entity):
    for action in ("turn_on", "turn_off", "press", "select_option"):
        result = check_write_allowed(entity, action)
        assert not result.allowed
        assert "prohibited" in result.reason


def test_write_allowlist_is_exact():
    assert set(DEFAULT_HOUSE.write_entities) == {
        "light.office", "light.bedroom", "fan.office", "fan.bedroom",
        "light.upstairs", "light.downstairs",
        "switch.kitchen_under_cupboard", "switch.kitchen_main",
        "switch.utility_lights", "switch.garage_lights",
        "media_player.living_room", "media_player.kitchen", "media_player.upstairs",
        "media_player.living_room_tv", "media_player.bedroom_tv",
        "todo.shopping_list", FIREPLACE_ON, FIREPLACE_OFF, FIREPLACE_LEVEL,
    }


def test_fireplace_buttons_require_press_only():
    for entity in (FIREPLACE_ON, FIREPLACE_OFF):
        assert check_read_allowed(entity).allowed
        assert check_write_allowed(entity, "press").allowed
        assert not check_write_allowed(entity, "turn_on").allowed
        assert not check_write_allowed(entity, "press", {"option": "Off"}).allowed


def test_fireplace_level_requires_select_option_and_an_exact_option():
    assert DEFAULT_HOUSE.fireplace_heat_levels == ("Off", *(f"Level {level}" for level in range(1, 7)))
    for option in DEFAULT_HOUSE.fireplace_heat_levels:
        assert check_write_allowed(FIREPLACE_LEVEL, "select_option", {"option": option}).allowed
    for invalid in (None, "Level 0", "Level 7", "off", "Level 1 ", 3, ["Level 1"]):
        assert not check_write_allowed(FIREPLACE_LEVEL, "select_option", {"option": invalid}).allowed
    assert not check_write_allowed(FIREPLACE_LEVEL, "select_option").allowed
    assert not check_write_allowed(FIREPLACE_LEVEL, "select_option", {"option": "Off", "area_id": "all"}).allowed
    assert not check_write_allowed(FIREPLACE_LEVEL, "press", {"option": "Off"}).allowed


@pytest.mark.parametrize("entity", [
    "", None, "light", ".upstairs", "light.", "Light.upstairs", " light.upstairs",
    "light.upstairs\n", "light.upstairs,lock.front", "sensor.local_foo/../../states",
])
def test_malformed_entities(entity):
    for result in (check_write_allowed(entity, "turn_on"), check_read_allowed(entity)):
        assert not result.allowed
        assert "canonical" in result.reason


@pytest.mark.parametrize(("entity", "action"), [
    ("light.upstairs", "media_play"), ("switch.kitchen_under_cupboard", "volume_set"),
    ("media_player.living_room", "speak"), ("todo.shopping_list", "turn_on"), ("light.upstairs", None),
])
def test_disallowed_domain_actions(entity, action):
    result = check_write_allowed(entity, action)
    assert not result.allowed
    assert "domain" in result.reason


@pytest.mark.parametrize(("entity", "action"), [
    ("light.upstairs", "turn_on"), ("light.bedroom", "toggle"),
    ("switch.kitchen_under_cupboard", "turn_off"),
    ("media_player.living_room", "media_pause"), ("media_player.kitchen", "volume_set"),
    ("todo.shopping_list", "add_todo_item"), ("fan.office", "toggle"),
    ("fan.bedroom", "turn_on"), ("light.downstairs", "turn_on"), ("media_player.bedroom_tv", "media_play"),
])
def test_allowlisted_writes_and_reads(entity, action):
    assert check_write_allowed(entity, action).allowed
    assert check_read_allowed(entity).allowed


@pytest.mark.parametrize("entity", [
    "climate.main_thermostat", "weather.home", "camera.garden", "calendar.local_events",
    "sensor.local_rain", "binary_sensor.smoke_hall", "binary_sensor.fireplace_power",
    "sensor.fireplace_room_temperature", "alarm_control_panel.home_alarm",
])
def test_permitted_reads(entity):
    assert check_read_allowed(entity).allowed
    assert not check_write_allowed(entity, "turn_on").allowed


@pytest.mark.parametrize("entity", [
    "light.unlisted", "switch.smoke_hall", "binary_sensor.smoke_", "camera.unlisted",
])
def test_unlisted_entities_are_denied(entity):
    assert not check_read_allowed(entity).allowed
    assert not check_write_allowed(entity, "turn_on").allowed


@pytest.mark.parametrize(("entity", "allowed"), [
    ("media_player.kitchen", True), ("media_player.living_room", True), ("media_player.upstairs", True),
    ("media_player.living_room_tv", False), ("media_player.unlisted", False),
    ("tts.home_assistant_cloud", False), ("lock.front", False), ("living_room", False),
])
def test_completion_speaker_allowlist(entity, allowed):
    assert check_completion_speaker(entity).allowed is allowed
