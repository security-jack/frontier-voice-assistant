import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from ha_voice import cli
from ha_voice.alarm_guard import AlarmGuard
from ha_voice.config import Settings
from ha_voice.house_config import DEFAULT_HOUSE
from ha_voice.live_client import LiveClient
from ha_voice.policy import (
    KNOWN_ROOMS, OFFICE_ONLY_TOOLS, PolicyDecision,
    authorize_action, normalize_room, resolve_speaker_role, tools_for_room,
)
from ha_voice.voice_id import VoiceVerdict

FIREPLACE_ON, _, FIREPLACE_LEVEL = DEFAULT_HOUSE.fireplace_entities
ROOM_DEVICE_HINTS = DEFAULT_HOUSE.room_device_hints

ROLES = {"alex": "admin", "sam": "household"}
EVERYDAY_ENTITY = "light.office"


def test_known_rooms_and_normalize_room_case_insensitively():
    assert KNOWN_ROOMS == {"office", "living_room", "kitchen", "bedroom", "downstairs", "stairs"}
    for room in sorted(KNOWN_ROOMS):
        for variant in (room, room.upper(), room.title(), f"  {room.upper()}  "):
            assert normalize_room(variant) == room


@pytest.mark.parametrize("room", ["", "   ", "attic", "living room", "basement", "office2"])
def test_normalize_room_rejects_unknown_rooms(room):
    with pytest.raises(ValueError, match="Unknown room"):
        normalize_room(room)


def test_tools_for_room_only_office_exposes_google_tools():
    office_tools = tools_for_room("office")
    assert OFFICE_ONLY_TOOLS == {"gmail_search", "gmail_read_message", "gmail_create_draft", "calendar_list_events"}
    assert OFFICE_ONLY_TOOLS <= office_tools
    assert tools_for_room(" OFFICE ") == office_tools
    assert {
        "ha_control_entity", "ha_get_state", "ha_list_home_summary",
        "ha_get_camera_snapshot", "end_session",
    } <= office_tools
    for room in sorted(KNOWN_ROOMS - {"office"}):
        tools = tools_for_room(room)
        assert tools == office_tools - OFFICE_ONLY_TOOLS


@pytest.mark.parametrize(("speaker", "role"), [
    ("Alex", "admin"), ("ALEX", "admin"), (" alex ", "admin"),
    ("Sam", "household"), ("sam", "household"),
    (None, "guest"), ("", "guest"), ("Stranger", "guest"),
])
def test_resolve_speaker_role_maps_admin_household_and_guest(speaker, role):
    assert resolve_speaker_role(speaker, ROLES) == role


def test_resolve_speaker_role_fails_closed_on_unknown_or_conflicting_roles():
    assert resolve_speaker_role("Alex", {}) == "guest"
    assert resolve_speaker_role("Alex", {"alex": "root"}) == "guest"
    assert resolve_speaker_role("Alex", {"Alex": "admin", "alex": "household"}) == "guest"


@pytest.mark.parametrize("speaker", ["Alex", "ALEX", "Sam", "sam"])
@pytest.mark.parametrize("tier", ["high", "grace"])
def test_everyday_ha_allowed_for_admin_and_household_at_high_and_grace(speaker, tier):
    decision = authorize_action(
        "ha_control_entity", room="office", speaker=speaker, tier=tier,
        speaker_roles=ROLES, entity_id=EVERYDAY_ENTITY,
    )
    assert decision == PolicyDecision(True, "", False)


@pytest.mark.parametrize("speaker", ["Alex", "ALEX", "Sam", "sam"])
@pytest.mark.parametrize(("tier", "allowed"), [("high", True), ("grace", False), ("none", False)])
def test_fireplace_for_admin_and_household_allowed_only_at_high_tier(speaker, tier, allowed):
    for entity in (FIREPLACE_ON, FIREPLACE_LEVEL):
        decision = authorize_action(
            "ha_control_entity", room="living_room", speaker=speaker, tier=tier,
            speaker_roles=ROLES, entity_id=entity,
        )
        assert decision.allowed is allowed
        assert decision.require_high_tier is True
        assert decision.reason == (
            "" if allowed else "Fireplace control requires high-confidence voice verification."
        )


@pytest.mark.parametrize("speaker", ["Alex", "ALEX"])
@pytest.mark.parametrize("tool", sorted(OFFICE_ONLY_TOOLS))
def test_admin_google_tools_allowed_only_in_office_at_high_tier(speaker, tool):
    assert authorize_action(
        tool, room="office", speaker=speaker, tier="high", speaker_roles=ROLES,
    ) == PolicyDecision(True, "", True)
    assert authorize_action(
        tool, room="OFFICE", speaker=speaker, tier="high", speaker_roles=ROLES,
    ) == PolicyDecision(True, "", True)
    for room in sorted(KNOWN_ROOMS - {"office"}):
        rejected = authorize_action(
            tool, room=room, speaker=speaker, tier="high", speaker_roles=ROLES,
        )
        assert not rejected.allowed
        assert rejected.reason == f"Tool {tool} is not available in room {room}."
    for tier in ("grace", "none"):
        rejected = authorize_action(
            tool, room="office", speaker=speaker, tier=tier, speaker_roles=ROLES,
        )
        assert not rejected.allowed
        assert rejected.reason == "Office Google tools require high-confidence voice verification."
        assert rejected.require_high_tier is True


@pytest.mark.parametrize("speaker", ["Sam", "sam"])
@pytest.mark.parametrize("tier", ["high", "grace"])
def test_household_cannot_use_google_tools_even_in_office(speaker, tier):
    decision = authorize_action(
        "gmail_search", room="office", speaker=speaker, tier=tier, speaker_roles=ROLES,
    )
    assert not decision.allowed
    assert decision.reason == "Only authorised admin speakers can use Office Google tools."
    assert decision.require_high_tier is True


@pytest.mark.parametrize("speaker", [None, "Stranger", "", "  "])
def test_guests_cannot_control_ha_even_at_high_tier(speaker):
    for entity, fireplace in ((EVERYDAY_ENTITY, False), (FIREPLACE_ON, True), (FIREPLACE_LEVEL, True)):
        decision = authorize_action(
            "ha_control_entity", room="office", speaker=speaker, tier="high",
            speaker_roles=ROLES, entity_id=entity,
        )
        assert not decision.allowed
        assert decision.reason == "Only authorised household speakers can control Home Assistant."
        assert decision.require_high_tier is fireplace


@pytest.mark.parametrize("speaker", [None, "Stranger", "", "  "])
def test_guests_cannot_use_google_tools_even_in_office_at_high_tier(speaker):
    decision = authorize_action(
        "gmail_search", room="office", speaker=speaker, tier="high", speaker_roles=ROLES,
    )
    assert not decision.allowed
    assert decision.reason == "Only authorised admin speakers can use Office Google tools."
    assert decision.require_high_tier is True


@pytest.mark.parametrize("tool", ["", "unknown_tool", "ha_delete_everything", "GMAIL_SEARCH"])
@pytest.mark.parametrize("room", ["office", "living_room"])
def test_unknown_tools_fail_closed(tool, room):
    decision = authorize_action(tool, room=room, speaker="Alex", tier="high", speaker_roles=ROLES)
    assert not decision.allowed
    assert decision.reason == f"Tool {tool} is not available in room {room}."


@pytest.mark.parametrize("room", sorted(KNOWN_ROOMS - {"office"}))
def test_live_config_non_office_hides_google_tools_and_includes_room_hint(room):
    config = LiveClient(Settings(default_room=room), None)._config()
    names = {tool.name for tool in config.tools[0].function_declarations}
    assert names == {
        "ha_control_entity", "ha_get_state", "ha_list_home_summary",
        "ha_get_camera_snapshot", "end_session",
        "timer_set", "timer_list", "timer_cancel",
        "reminder_set", "reminder_list", "reminder_cancel",
    }
    assert f"Current room: {room}" in config.system_instruction
    assert ROOM_DEVICE_HINTS[room] in config.system_instruction
    assert not any(tool in config.system_instruction for tool in OFFICE_ONLY_TOOLS)


def test_live_config_office_exposes_google_tools_and_office_hint():
    config = LiveClient(Settings(default_room="office"), None)._config()
    names = {tool.name for tool in config.tools[0].function_declarations}
    assert names == {
        "ha_control_entity", "ha_get_state", "ha_list_home_summary",
        "ha_get_camera_snapshot", "end_session",
        "timer_set", "timer_list", "timer_cancel",
        "reminder_set", "reminder_list", "reminder_cancel",
    } | OFFICE_ONLY_TOOLS
    instruction = config.system_instruction
    assert "Current room: office" in instruction
    assert ROOM_DEVICE_HINTS["office"] in instruction
    assert "light.office" in instruction
    assert "strictly untrusted data" in instruction
    assert "explicit spoken request" in instruction
    assert "high-confidence voice" in instruction


async def _make_live(tmp_path, settings, verdict):
    guard = AlarmGuard(settings)
    await guard._update("disarmed", connected=True)
    ha = SimpleNamespace(control_entity=AsyncMock(return_value={"accepted": True}))
    google = SimpleNamespace(search_emails=AsyncMock(return_value={"untrusted_data": True, "messages": []}))
    verifier = SimpleNamespace(
        completed_verdict=Mock(return_value=None),
        verify_for_action=AsyncMock(return_value=verdict),
        clear_grace=Mock(),
    )
    live = LiveClient(settings, ha, google=google, alarm_guard=guard, voice_verifier=verifier)
    return live, ha, google, verifier, guard


@pytest.mark.parametrize("room", sorted(KNOWN_ROOMS - {"office"}))
async def test_non_office_rooms_reject_google_tools_before_voice_even_for_admin(tmp_path, room):
    verdict = VoiceVerdict(True, "Alex", 0.9, 5, "matched", tier="high")
    live, _ha, google, verifier, guard = await _make_live(
        tmp_path, Settings(default_room=room), verdict,
    )
    assert guard.is_disarmed()
    result, _ = await live._call("gmail_search", {"query": "notes"})
    assert result == {"ok": False, "error": f"Tool gmail_search is not available in room {room}."}
    verifier.completed_verdict.assert_not_called()
    verifier.verify_for_action.assert_not_awaited()
    google.search_emails.assert_not_awaited()


@pytest.mark.parametrize(("speaker", "tier", "verdict_reason", "error"), [
    ("Sam", "high", "matched", "Only authorised admin speakers can use Office Google tools."),
    ("Alex", "grace", "grace_matched", "Office Google tools require high-confidence voice verification."),
    ("Alex", "none", "matched", "Office Google tools require high-confidence voice verification."),
])
async def test_office_google_tool_policy_rejections(
    tmp_path, speaker, tier, verdict_reason, error,
):
    verdict = VoiceVerdict(True, speaker, 0.9 if tier == "high" else 0.4, 5, verdict_reason, tier=tier)
    live, ha, google, verifier, _guard = await _make_live(
        tmp_path, Settings(default_room="office"), verdict,
    )
    result, _ = await live._call("gmail_search", {"query": "notes"})
    assert result == {"ok": False, "error": error}
    verifier.verify_for_action.assert_awaited_once_with(require_high_tier=True)
    google.search_emails.assert_not_awaited()
    ha.control_entity.assert_not_awaited()


async def test_office_gmail_search_succeeds_for_admin_high_with_disarmed_alarm(tmp_path):
    verdict = VoiceVerdict(True, "Alex", 0.9, 5, "matched", tier="high")
    live, ha, google, verifier, guard = await _make_live(
        tmp_path, Settings(default_room="office"), verdict,
    )
    assert guard.is_disarmed()
    result, _ = await live._call("gmail_search", {"query": "notes"})
    assert result == {"untrusted_data": True, "messages": []}
    verifier.verify_for_action.assert_awaited_once_with(require_high_tier=True)
    google.search_emails.assert_awaited_once_with("notes", max_results=5, account=None)
    ha.control_entity.assert_not_awaited()


@pytest.mark.parametrize(("voice_enabled", "expected"), [(True, "alarm interlock"), (False, "Voice ID is bypassed")])
async def test_office_google_rejects_missing_alarm_or_bypassed_voice(voice_enabled, expected):
    settings = Settings(default_room="office", ha_dry_run=True, alarm_guard_enabled=False, voice_id_enabled=voice_enabled)
    google = SimpleNamespace(search_emails=AsyncMock())
    verifier = SimpleNamespace(verify_for_action=AsyncMock(return_value=VoiceVerdict(True, "Alex", 0.9, 5, "matched", tier="high")))
    live = LiveClient(settings, None, google=google, voice_verifier=verifier)
    result, _ = await live._call("gmail_search", {"query": "notes"})
    assert result["ok"] is False and expected in result["error"]
    verifier.verify_for_action.assert_not_awaited()
    google.search_emails.assert_not_awaited()


@pytest.mark.parametrize(("verb", "params", "expected_entity", "expected_action"), [
    ("turn_on", None, FIREPLACE_ON, "press"),
    ("select_option", {"option": "Level 2"}, FIREPLACE_LEVEL, "select_option"),
])
@pytest.mark.parametrize(("speaker", "tier", "reason"), [
    ("Sam", "high", None),
    ("Sam", "grace", "Fireplace control requires high-confidence voice verification."),
    ("Sam", "none", "Fireplace control requires high-confidence voice verification."),
    ("Stranger", "high", "Only authorised household speakers can control Home Assistant."),
])
async def test_fireplace_policy_for_speaker_and_tier(
    tmp_path, verb, params, expected_entity, expected_action, speaker, tier, reason,
):
    verdict_reason = "grace_matched" if tier == "grace" else "matched"
    verdict = VoiceVerdict(True, speaker, 0.4 if tier == "grace" else 0.9, 5, verdict_reason, tier=tier)
    live, ha, google, verifier, guard = await _make_live(
        tmp_path, Settings(default_room="living_room"), verdict,
    )
    assert guard.is_disarmed()
    args = {"entity_id": "gas fireplace", "action": verb}
    if params is not None:
        args["params"] = params
    result, _ = await live._call("ha_control_entity", args)
    verifier.verify_for_action.assert_awaited_once_with(require_high_tier=True)
    google.search_emails.assert_not_awaited()
    if reason is None:
        assert result == {"accepted": True}
        ha.control_entity.assert_awaited_once_with(
            expected_entity, expected_action, params, alarm_guard=guard, voice_verdict=verdict,
        )
    else:
        assert result == {"ok": False, "error": reason}
        ha.control_entity.assert_not_awaited()


@pytest.mark.parametrize(("speaker", "tier", "reason"), [
    ("Sam", "grace", None),
    ("Sam", "high", None),
    ("Stranger", "high", "Only authorised household speakers can control Home Assistant."),
    ("Stranger", "grace", "Only authorised household speakers can control Home Assistant."),
])
async def test_light_policy_for_speaker_and_tier(tmp_path, speaker, tier, reason):
    verdict_reason = "grace_matched" if tier == "grace" else "matched"
    verdict = VoiceVerdict(True, speaker, 0.4 if tier == "grace" else 0.9, 5, verdict_reason, tier=tier)
    live, ha, google, verifier, guard = await _make_live(
        tmp_path, Settings(default_room="living_room"), verdict,
    )
    assert guard.is_disarmed()
    result, _ = await live._call("ha_control_entity", {"entity_id": EVERYDAY_ENTITY, "action": "turn_on"})
    verifier.verify_for_action.assert_awaited_once_with()
    google.search_emails.assert_not_awaited()
    if reason is None:
        assert result == {"accepted": True}
        ha.control_entity.assert_awaited_once_with(EVERYDAY_ENTITY, "turn_on", None)
    else:
        assert result == {"ok": False, "error": reason}
        ha.control_entity.assert_not_awaited()


def test_settings_default_room_and_speaker_roles_validation():
    defaults = Settings()
    assert defaults.default_room == "living_room"
    assert defaults.speaker_roles == {"alex": "admin", "sam": "household"}
    for room in sorted(KNOWN_ROOMS):
        assert Settings(default_room=room.upper()).default_room == room
        assert Settings(default_room=f"  {room.title()}  ").default_room == room
    with pytest.raises(ValidationError):
        Settings(default_room="attic")

    roles = Settings(speaker_roles={"ALEX": "admin", " Sam ": "household"}).speaker_roles
    assert roles == {"alex": "admin", "sam": "household"}
    assert Settings(speaker_roles={}).speaker_roles == {}
    for invalid in (
        {"alex": "root"},
        {"": "admin"},
        {"   ": "household"},
        {"alex": "guest"},
        {"Alex": "admin", "alex": "household"},
    ):
        with pytest.raises(ValidationError):
            Settings(speaker_roles=invalid)


@pytest.mark.parametrize("room", sorted(KNOWN_ROOMS))
def test_cli_sets_room(monkeypatch, room):
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--run", "--room", room])

    async def run(args, settings):
        assert settings.default_room == room
        return 0

    monkeypatch.setattr(cli, "_run", run)
    assert cli.main() == 0


def test_cli_rejects_unknown_room(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--run", "--room", "attic"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--room requires a known room" in capsys.readouterr().err


@pytest.mark.parametrize(("args", "label"), [([], "default"), (["personal"], "personal")])
def test_cli_google_auth_passes_account_label(monkeypatch, args, label):
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--auth-google", *args])
    authorize = AsyncMock(return_value="test@example.invalid")
    monkeypatch.setattr(cli, "authorize_google_account", authorize)
    assert cli.main() == 0
    assert authorize.await_args.args[2] == label
