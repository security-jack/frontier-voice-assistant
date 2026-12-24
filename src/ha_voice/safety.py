"""Closed policy: only exact IDs and supported services."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .house_config import DEFAULT_HOUSE, HouseConfig

_POWER = frozenset({"turn_on", "turn_off", "toggle"})
ACTIONS_BY_DOMAIN = MappingProxyType({
    "light": _POWER,
    "fan": _POWER,
    "switch": _POWER,
    "button": frozenset({"press"}),
    "select": frozenset({"select_option"}),
    "media_player": _POWER | {"media_pause", "media_play", "volume_set", "select_source"},
    "todo": frozenset({"add_todo_item"}),
})
# Completion-only capabilities, never exposed through the model's write tool.
COMPLETION_TTS_PATH = "/api/services/tts/speak"
COMPLETION_TTS_ENTITY = "tts.home_assistant_cloud"
_ENTITY = re.compile(r"[a-z0-9_]+\.[a-z0-9_]+")
_DENIED_DOMAINS = frozenset({"siren", "lock", "alarm_control_panel", "automation", "script", "scene", "climate"})
_DENIED_MARKERS = ("safety", "cutoff", "fault", "motion_detection", "emergency_off", "rf_tx")


@dataclass(frozen=True, slots=True)
class SafetyDecision:
    allowed: bool
    reason: str


def check_write_allowed(
    entity_id: str, action: str, params: Mapping[str, object] | None = None,
    *, house: HouseConfig = DEFAULT_HOUSE,
) -> SafetyDecision:
    if not isinstance(entity_id, str) or not _ENTITY.fullmatch(entity_id):
        return SafetyDecision(False, "Expected one canonical entity ID.")
    domain = entity_id.partition(".")[0]
    if (
        domain in _DENIED_DOMAINS
        or any(marker in entity_id for marker in _DENIED_MARKERS)
        or entity_id in house.denied_entities
        or entity_id.startswith(house.denied_prefixes)
        or (("fireplace" in entity_id or domain in {"button", "select"}) and entity_id not in house.fireplace_entities)
    ):
        return SafetyDecision(False, "This entity is prohibited for writes.")
    if entity_id not in house.write_entities:
        return SafetyDecision(False, "Entity is not on the write allowlist.")
    if not isinstance(action, str) or action not in ACTIONS_BY_DOMAIN.get(domain, ()):
        return SafetyDecision(False, "Action is not allowed on this entity's domain.")
    if entity_id == house.fireplace_level:
        if not isinstance(params, Mapping) or params.keys() != {"option"}:
            return SafetyDecision(False, "Supply exactly one configured fireplace heat option.")
        option = params["option"]
        if not isinstance(option, str) or option not in house.fireplace_heat_levels:
            return SafetyDecision(False, "Supply exactly one configured fireplace heat option.")
    if entity_id in {house.fireplace_on, house.fireplace_off} and params is not None and (
        not isinstance(params, Mapping) or params
    ):
        return SafetyDecision(False, "This button takes no additional parameters.")
    return SafetyDecision(True, "Allowed.")


def check_read_allowed(entity_id: str, *, house: HouseConfig = DEFAULT_HOUSE) -> SafetyDecision:
    if not isinstance(entity_id, str) or not _ENTITY.fullmatch(entity_id):
        return SafetyDecision(False, "Expected one canonical entity ID.")
    allowed = entity_id in house.read_entities or any(
        prefix and entity_id.startswith(prefix) and len(entity_id) > len(prefix) for prefix in house.read_prefixes
    )
    return SafetyDecision(allowed, "Allowed." if allowed else "Entity is not on the read allowlist.")


def check_completion_speaker(entity_id: str, *, house: HouseConfig = DEFAULT_HOUSE) -> SafetyDecision:
    """Separate trusted callback policy; not a model-accessible service action."""
    if entity_id in house.room_speakers.values() and check_write_allowed(entity_id, "media_play", house=house).allowed:
        return SafetyDecision(True, "Allowed completion speaker.")
    return SafetyDecision(False, "Speaker is not on the completion allowlist.")
