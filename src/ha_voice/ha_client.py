from __future__ import annotations

import asyncio
import logging
import math
from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import httpx

from .config import Settings
from .house_config import DEFAULT_HOUSE, NOTIFY_SERVICE, HouseConfig
from .reminders import printable_text
from .safety import SafetyDecision, check_read_allowed, check_write_allowed

if TYPE_CHECKING:
    from .alarm_guard import AlarmGuard
    from .voice_id import VoiceVerdict

log = logging.getLogger(__name__)

_FIXTURES: dict[str, tuple[str, dict[str, Any]]] = {
    "weather.home": ("cloudy", {"temperature": 9, "temperature_unit": "°C"}),
    "climate.main_thermostat": ("heat", {"current_temperature": 19.5, "temperature": 20}),
    "sensor.fireplace_room_temperature": ("19.5", {"unit_of_measurement": "°C"}),
    "media_player.living_room": ("paused", {"volume_level": 0.25}),
    "light.upstairs": ("on", {"brightness": 128}),
    "todo.shopping_list": ("2", {}),
}
_SAFE_ATTRIBUTES = frozenset({
    "temperature", "temperature_unit", "current_temperature", "unit_of_measurement",
    "humidity", "brightness", "volume_level", "hvac_action", "message", "start_time", "end_time",
    "media_title", "source_list",
})
_MALFORMED_STATE = "Malformed Home Assistant state response."
_FIREPLACE_ALIASES = frozenset({"fireplace", "gas fireplace"})


def resolve_control(entity_id: str, action: str, *, house: HouseConfig = DEFAULT_HOUSE) -> tuple[str, str]:
    """Resolve exact spoken aliases before applying the canonical write policy."""
    if not isinstance(entity_id, str) or "." in entity_id:
        return entity_id, action
    alias = entity_id.strip().casefold()
    if alias in _FIREPLACE_ALIASES:
        if action == "turn_on":
            return house.fireplace_on, "press"
        if action == "turn_off":
            return house.fireplace_off, "press"
        if action == "select_option":
            return house.fireplace_level, action
    return house.aliases.get(alias, entity_id), action


def _resolve_read(entity_id: str, house: HouseConfig) -> str:
    if not isinstance(entity_id, str) or "." in entity_id:
        return entity_id
    alias = entity_id.strip().casefold()
    return house.fireplace_level if alias in _FIREPLACE_ALIASES else house.aliases.get(alias, entity_id)


class SafetyError(ValueError):
    pass


def _require(decision: SafetyDecision) -> None:
    if not decision.allowed:
        raise SafetyError(decision.reason)


def _service_payload(entity_id: str, action: str, params: dict[str, Any] | None) -> dict[str, Any]:
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise SafetyError("Expected a parameter object.")
    payload: dict[str, Any] = {"entity_id": entity_id}
    if action == "volume_set":
        volume = params.get("volume_level")
        if (params.keys() != {"volume_level"} or not isinstance(volume, (float, int))
                or isinstance(volume, bool) or not 0 <= volume <= 1):
            raise SafetyError("Only volume_level (a number between 0 and 1) is accepted.")
        payload["volume_level"] = volume
    elif action == "add_todo_item":
        item = params.get("item")
        if params.keys() != {"item"} or not isinstance(item, str) or not 0 < len(item.strip()) <= 255:
            raise SafetyError("Only a nonempty item of up to 255 characters is accepted.")
        payload["item"] = item.strip()
    elif action == "select_source":
        source = params.get("source")
        if (params.keys() != {"source"} or not isinstance(source, str)
                or not 1 <= len(source) <= 120 or not source.isprintable() or not source.strip()):
            raise SafetyError("Only a printable source name of 1 to 120 characters is accepted.")
        payload["source"] = source
    elif action == "select_option":
        # The exact entity and option were checked by check_write_allowed.
        payload["option"] = params["option"]
    elif entity_id.startswith("light.") and action == "turn_on" and params:
        brightness = params.get("brightness_pct")
        if (params.keys() != {"brightness_pct"} or type(brightness) is not int or not 1 <= brightness <= 100):
            raise SafetyError("Only brightness_pct (an integer between 1 and 100) is accepted.")
        payload["brightness_pct"] = brightness
    elif params:
        raise SafetyError("This action takes no additional parameters.")
    return payload


def _safe_text(value: object, limit: int = 120) -> bool:
    return isinstance(value, str) and 0 < len(value) <= limit and value.isprintable() and bool(value.strip())


def _format_ha_timestamp(value: object, tz: ZoneInfo) -> str | None:
    if not isinstance(value, str) or not value.strip() or len(value) > 64:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(tz)
    return parsed.strftime("%Y-%m-%d %H:%M:%S %Z").strip()


class HomeAssistantClient:
    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None):
        self._house = settings.house_config
        self._tz = ZoneInfo(self._house.timezone)
        self._dry_run = settings.ha_dry_run
        if not self._dry_run and transport is None and (
            not settings.ha_token.strip() or settings.ha_token.startswith("<")
        ):
            raise ValueError("Live Home Assistant mode requires HA_TOKEN.")
        self._http = httpx.AsyncClient(
            base_url=settings.ha_url,
            headers={} if self._dry_run or not settings.ha_token else {"Authorization": f"Bearer {settings.ha_token}"},
            timeout=8,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    async def __aenter__(self) -> "HomeAssistantClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._http.aclose()

    async def send_reminder_notification(self, service: str, *, title: str, message: str) -> dict[str, Any]:
        if (not isinstance(service, str) or not NOTIFY_SERVICE.fullmatch(service)
                or service not in self._house.allowed_notify_services):
            return {"ok": False, "error": "Notification service is not on the allowlist."}
        if not self._dry_run:
            payload = {"title": printable_text(title, 60), "message": printable_text(message, 200)}
            try:
                async with asyncio.timeout(5):
                    (await self._http.post(f"/api/services/notify/{service.split('.', 1)[1]}", json=payload)).raise_for_status()
            except (httpx.HTTPError, TimeoutError):
                return {"ok": False, "error": "Home Assistant notification failed."}
        return {"ok": True, "dry_run": self._dry_run, "service": service}

    async def notify_reminder(self, speaker: str, *, title: str, message: str) -> None:
        service = self._house.notify_service_for_speaker(speaker)
        if not service:
            log.warning("Reminder notification is not configured.")
        elif not (await self.send_reminder_notification(service, title=title, message=message))["ok"]:
            log.warning("Reminder notification could not be delivered.")

    async def control_entity(
        self, entity_id: str, action: str, params: dict[str, Any] | None = None,
        *, alarm_guard: AlarmGuard | None = None, voice_verdict: VoiceVerdict | None = None,
    ) -> dict[str, Any]:
        entity_id, action = resolve_control(entity_id, action, house=self._house)
        _require(check_write_allowed(entity_id, action, params, house=self._house))
        payload = _service_payload(entity_id, action, params)
        # Defense in depth: direct client calls cannot use the fireplace exception
        # without the live alarm guard and the current turn's verified verdict.
        if entity_id in self._house.fireplace_entities:
            if alarm_guard is None or not alarm_guard.is_disarmed():
                raise SafetyError("Fireplace control requires a confirmed disarmed alarm.")
            if voice_verdict is None or not voice_verdict.verified:
                raise SafetyError("Fireplace control requires a verified speaker.")
            if voice_verdict.tier != "high":
                raise SafetyError("Fireplace control requires high-confidence voice verification.")
        if self._dry_run:
            log.info("Dry run: %s on %s", action, entity_id)
        else:
            domain = entity_id.split(".")[0]
            service = "add_item" if action == "add_todo_item" else action
            (await self._http.post(f"/api/services/{domain}/{service}", json=payload)).raise_for_status()
        return {"accepted": True, "dry_run": self._dry_run, "entity_id": entity_id, "action": action}

    async def get_state(self, entity_id: str) -> dict[str, Any]:
        entity_id = _resolve_read(entity_id, self._house)
        _require(check_read_allowed(entity_id, house=self._house))
        last_changed: str | None = None
        last_updated: str | None = None
        if self._dry_run:
            domain = entity_id.split(".")[0]
            default = "off" if domain in {"light", "switch", "fan", "calendar", "binary_sensor"} else "idle"
            if domain == "alarm_control_panel" or entity_id == self._house.fireplace_level:
                default = "unknown"
            if entity_id == self._house.fireplace_level and "Off" in self._house.fireplace_heat_levels:
                default = "Off"
            state, attributes = _FIXTURES.get(entity_id, (default, {}))
        else:
            response = await self._http.get(f"/api/states/{entity_id}")
            response.raise_for_status()
            try:
                data = response.json()
            except ValueError:
                data = None
            if not isinstance(data, dict):
                return {"entity_id": entity_id, "error": _MALFORMED_STATE, "dry_run": False}
            state_value, attrs = data.get("state"), data.get("attributes", {})
            if not isinstance(state_value, str) or not isinstance(attrs, dict):
                return {"entity_id": entity_id, "error": _MALFORMED_STATE, "dry_run": False}
            state, attributes = state_value, attrs
            last_changed = _format_ha_timestamp(data.get("last_changed"), self._tz)
            last_updated = _format_ha_timestamp(data.get("last_updated"), self._tz)
        # Exclude camera access tokens, entity_picture URLs and arbitrary attributes.
        safe_attributes: dict[str, Any] = {}
        if not entity_id.startswith("alarm_control_panel."):
            for key in _SAFE_ATTRIBUTES & attributes.keys():
                value = attributes[key]
                if key == "source_list":
                    if entity_id.startswith("media_player.") and isinstance(value, list):
                        safe_attributes[key] = [
                            source for source in value[:30]
                            if _safe_text(source, 100)
                        ]
                elif key == "media_title":
                    if entity_id.startswith("media_player.") and _safe_text(value):
                        safe_attributes[key] = value
                elif _safe_text(value) or isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
                    safe_attributes[key] = value
        if not _safe_text(state):
            state = "unknown"
        result = {"entity_id": entity_id, "state": state, "attributes": safe_attributes, "dry_run": self._dry_run}
        if last_changed is not None:
            result["last_changed"] = last_changed
        if last_updated is not None:
            result["last_updated"] = last_updated
        if state.strip().casefold() in {"unavailable", "unknown"}:
            result.update(
                availability="unconfirmed",
                note="Entity is currently unavailable or unknown; do not claim it is off or on.",
            )
        return result

    async def get_home_summary(self) -> dict[str, Any]:
        # Prefix families are supported for individual reads, not via an ungated /api/states dump.
        entities = sorted({item for item in self._house.read_entities if not item.startswith("camera.")})
        results = await asyncio.gather(*(self.get_state(entity) for entity in entities), return_exceptions=True)
        return {
            "dry_run": self._dry_run,
            "entities": {
                entity: (
                    {"error": "State unavailable"} if isinstance(result, BaseException)
                    else {"error": result["error"]} if "error" in result
                    else {key: result[key] for key in ("state", "attributes", "availability", "note") if key in result}
                )
                for entity, result in zip(entities, results, strict=True)
            },
        }

    async def get_camera_snapshot(self, camera_entity_id: str) -> bytes | None:
        camera_entity_id = _resolve_read(camera_entity_id, self._house)
        _require(check_read_allowed(camera_entity_id, house=self._house))
        if not camera_entity_id.startswith("camera."):
            raise SafetyError("A camera entity is required.")
        if self._dry_run:
            return None
        async with self._http.stream("GET", f"/api/camera_proxy/{camera_entity_id}") as response:
            if response.status_code in {404, 503}:
                return None
            response.raise_for_status()
            if response.headers.get("content-type", "").split(";")[0].strip().lower() != "image/jpeg":
                return None
            jpeg = bytearray()
            async for chunk in response.aiter_bytes():
                jpeg.extend(chunk)
                if len(jpeg) > 4_000_000:
                    return None
            return bytes(jpeg) if jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9") else None
