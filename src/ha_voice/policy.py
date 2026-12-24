"""Room and verified-speaker policy for the voice assistant's tools."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from .house_config import DEFAULT_HOUSE, HouseConfig
from .house_config import KNOWN_ROOMS as KNOWN_ROOMS

OFFICE_ROOMS = frozenset({"office"})
OFFICE_ONLY_TOOLS = frozenset({"gmail_search", "gmail_read_message", "gmail_create_draft", "calendar_list_events"})
TIMER_ACTION_TOOLS = frozenset({"timer_set", "timer_cancel"})
REMINDER_ACTION_TOOLS = frozenset({"reminder_set", "reminder_cancel"})
ANYLIST_READ_TOOLS = frozenset({"anylist_read"})
ANYLIST_WRITE_TOOLS = frozenset({"anylist_add_item"})
MCP_LOOKUP_TOOLS = frozenset({"mcp_lookup"})
BASE_TOOLS = frozenset({
    "ha_control_entity", "ha_get_state", "ha_list_home_summary", "ha_get_camera_snapshot", "end_session",
    "timer_list", "reminder_list",
}) | TIMER_ACTION_TOOLS | REMINDER_ACTION_TOOLS


class UnknownRoomError(ValueError):
    pass


def normalize_room(room: str, *, known_rooms: Collection[str] = KNOWN_ROOMS) -> str:
    room = room.strip().lower()
    if room not in known_rooms:
        raise UnknownRoomError("Unknown room.")
    return room


def tools_for_room(
    room: str,
    *,
    house: HouseConfig | None = None,
    include_anylist: bool = False,
    include_mcp_lookup: bool = False,
) -> frozenset[str]:
    normalized = normalize_room(room, known_rooms=house.rooms if house is not None else KNOWN_ROOMS)
    tools = BASE_TOOLS | OFFICE_ONLY_TOOLS if normalized in OFFICE_ROOMS else BASE_TOOLS
    if include_anylist:
        tools = tools | ANYLIST_READ_TOOLS | ANYLIST_WRITE_TOOLS
    if include_mcp_lookup:
        tools = tools | MCP_LOOKUP_TOOLS
    return tools


def resolve_speaker_role(speaker: str | None, speaker_roles: Mapping[str, str]) -> str:
    name = speaker.strip().casefold() if speaker is not None else ""
    if not name:
        return "guest"
    roles = {role for key, role in speaker_roles.items() if key.strip().casefold() == name}
    if roles == {"admin"}:
        return "admin"
    if roles == {"household"}:
        return "household"
    return "guest"


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    allowed: bool
    reason: str
    require_high_tier: bool = False


def authorize_action(
    tool_name: str, *, room: str, speaker: str | None, tier: str,
    speaker_roles: Mapping[str, str], entity_id: str | None = None, house: HouseConfig = DEFAULT_HOUSE,
    include_anylist: bool = False, include_mcp_lookup: bool = False,
) -> PolicyDecision:
    room = normalize_room(room, known_rooms=house.rooms)
    allowed_tools = tools_for_room(
        room, house=house, include_anylist=include_anylist, include_mcp_lookup=include_mcp_lookup,
    )
    if tool_name not in allowed_tools:
        return PolicyDecision(False, f"Tool {tool_name} is not available in room {room}.")
    role = resolve_speaker_role(speaker, speaker_roles)
    if tool_name in OFFICE_ONLY_TOOLS:
        if role != "admin":
            return PolicyDecision(False, "Only authorised admin speakers can use Office Google tools.", True)
        if tier != "high":
            return PolicyDecision(False, "Office Google tools require high-confidence voice verification.", True)
        return PolicyDecision(True, "", True)
    if tool_name in TIMER_ACTION_TOOLS:
        if role not in {"admin", "household"} or tier not in {"high", "grace"}:
            return PolicyDecision(False, "Changing timers requires a verified household speaker.")
        return PolicyDecision(True, "")
    if tool_name in REMINDER_ACTION_TOOLS:
        if role not in {"admin", "household"} or tier not in {"high", "grace"}:
            return PolicyDecision(False, "Changing reminders requires a verified household speaker.")
        return PolicyDecision(True, "")
    if tool_name in ANYLIST_WRITE_TOOLS:
        if role not in {"admin", "household"} or tier not in {"high", "grace"}:
            return PolicyDecision(False, "Updating AnyList requires a verified household speaker.")
        return PolicyDecision(True, "")
    if tool_name == "ha_control_entity":
        fireplace = entity_id in house.fireplace_entities
        if role not in {"admin", "household"}:
            return PolicyDecision(False, "Only authorised household speakers can control Home Assistant.", fireplace)
        if fireplace and tier != "high":
            return PolicyDecision(False, "Fireplace control requires high-confidence voice verification.", True)
        if tier not in {"high", "grace"}:
            return PolicyDecision(False, "Home Assistant control requires voice verification.")
        return PolicyDecision(True, "", fireplace)
    return PolicyDecision(True, "")  # Only the base read-only/session tools remain.
