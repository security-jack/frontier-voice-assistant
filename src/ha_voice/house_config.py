"""Private, installation-specific Home Assistant inventory."""

import re
from pathlib import Path
from typing import Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

KNOWN_ROOMS = frozenset({"office", "living_room", "kitchen", "bedroom", "downstairs", "stairs"})
NOTIFY_SERVICE = re.compile(r"notify\.[a-z0-9_]+")


class HouseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    timezone: str = "Europe/London"
    reminder_notify_service: str = ""
    speaker_notify_services: dict[str, str] = Field(default_factory=dict)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError("Use a valid IANA timezone.") from None
        return value

    @field_validator("reminder_notify_service")
    @classmethod
    def validate_default_notify(cls, value: str) -> str:
        if value and not NOTIFY_SERVICE.fullmatch(value):
            raise ValueError("Expected a notify.<service> name.")
        return value

    @field_validator("speaker_notify_services")
    @classmethod
    def validate_speaker_notify(cls, value: dict[str, str]) -> dict[str, str]:
        services: dict[str, str] = {}
        for speaker, service in value.items():
            key = speaker.strip().casefold()
            if not key or key in services or not NOTIFY_SERVICE.fullmatch(service):
                raise ValueError("Expected unique speaker names mapped to notify.<service> names.")
            services[key] = service
        return services

    @property
    def allowed_notify_services(self) -> frozenset[str]:
        return frozenset(filter(None, (*self.speaker_notify_services.values(), self.reminder_notify_service)))

    def notify_service_for_speaker(self, speaker: str | None) -> str:
        return self.speaker_notify_services.get((speaker or "").strip().casefold(), self.reminder_notify_service)

    write_entities: tuple[str, ...] = (
        "light.office", "fan.office", "light.bedroom", "fan.bedroom",
        "light.upstairs", "light.downstairs", "switch.kitchen_main", "switch.kitchen_under_cupboard",
        "switch.utility_lights", "switch.garage_lights", "media_player.living_room",
        "media_player.kitchen", "media_player.upstairs", "media_player.living_room_tv",
        "media_player.bedroom_tv", "todo.shopping_list", "button.fireplace_turn_on",
        "button.fireplace_turn_off", "select.fireplace_heat_level",
    )
    read_entities: tuple[str, ...] = Field(default_factory=lambda data: (
        "weather.home", "climate.main_thermostat", "camera.front_door", "camera.garden",
        "binary_sensor.fireplace_power", "sensor.fireplace_room_temperature",
        "alarm_control_panel.home_alarm", *data["write_entities"],
    ))
    read_prefixes: tuple[str, ...] = ("calendar.local_", "sensor.local_", "binary_sensor.smoke_")
    denied_entities: tuple[str, ...] = ("climate.main_thermostat", "media_player.alarm_panel_tts")
    denied_prefixes: tuple[str, ...] = ("switch.smoke_", "switch.alarm_panel_")
    fireplace_on: str = Field(default="button.fireplace_turn_on", pattern=r"^button\.[a-z0-9_]+$")
    fireplace_off: str = Field(default="button.fireplace_turn_off", pattern=r"^button\.[a-z0-9_]+$")
    fireplace_level: str = Field(default="select.fireplace_heat_level", pattern=r"^select\.[a-z0-9_]+$")
    fireplace_heat_levels: tuple[str, ...] = ("Off", "Level 1", "Level 2", "Level 3", "Level 4", "Level 5", "Level 6")
    aliases: dict[str, str] = Field(default_factory=lambda: {
        "office light": "light.office", "office fan": "fan.office",
        "bedroom light": "light.bedroom", "bedroom fan": "fan.bedroom",
        "upstairs lights": "light.upstairs", "downstairs lights": "light.downstairs",
        "kitchen light": "switch.kitchen_main", "main kitchen light": "switch.kitchen_main",
        "kitchen under cupboard": "switch.kitchen_under_cupboard",
        "under cupboard lights": "switch.kitchen_under_cupboard",
        "utility lights": "switch.utility_lights", "garage lights": "switch.garage_lights",
        "living room sonos": "media_player.living_room", "lounge speaker": "media_player.living_room",
        "kitchen sonos": "media_player.kitchen", "upstairs sonos": "media_player.upstairs",
        "tv": "media_player.living_room_tv", "living room tv": "media_player.living_room_tv",
        "bedroom tv": "media_player.bedroom_tv",
    })
    room_device_hints: dict[str, str] = Field(default_factory=lambda: {
        "office": "light.office and fan.office",
        "living_room": "light.downstairs, media_player.living_room, and media_player.living_room_tv",
        "kitchen": "switch.kitchen_main (main), switch.kitchen_under_cupboard, and media_player.kitchen",
        "bedroom": "light.bedroom and fan.bedroom",
        "downstairs": "light.downstairs",
        "stairs": "light.upstairs",
    })
    device_cheatsheet: str = Field(default_factory=lambda data: "Writable devices: " + ", ".join(data["write_entities"]))
    @field_validator("room_device_hints")
    @classmethod
    def validate_room_keys(cls, hints: dict[str, str]) -> dict[str, str]:
        if any(not re.fullmatch(r"[a-z0-9_]{1,64}", room) for room in hints):
            raise ValueError("Room keys must use lowercase ASCII letters, digits or underscores.")
        return hints

    @property
    def rooms(self) -> frozenset[str]:
        return KNOWN_ROOMS.union(self.room_device_hints)

    @property
    def fireplace_entities(self) -> tuple[str, str, str]:
        return self.fireplace_on, self.fireplace_off, self.fireplace_level

    @model_validator(mode="after")
    def validate_fireplace(self) -> Self:
        if self.fireplace_on == self.fireplace_off:
            raise ValueError("Fireplace on and off must use distinct buttons.")
        return self


def load_house_config(path: Path) -> HouseConfig:
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return HouseConfig()
    return HouseConfig.model_validate_json(content)


DEFAULT_HOUSE = HouseConfig()
