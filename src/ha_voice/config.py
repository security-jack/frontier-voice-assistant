import os
import stat
from functools import cached_property
from pathlib import Path
from typing import Self

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .house_config import HouseConfig, load_house_config
from .policy import KNOWN_ROOMS, normalize_room
from .wake_word import WAKE_MODELS

VOICE_ID_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"
)
VOICE_ID_MODEL_SHA256 = "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"
VOICE_ID_WINDOW_S = 3.5


def _read_satellite_credential(directory: Path) -> bytes:
    if os.name == "posix":
        # These flags are POSIX-only; missing flags must not weaken the open.
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW") | getattr(os, "O_NONBLOCK") | getattr(os, "O_CLOEXEC")
        directory_fd = os.open(directory, flags | getattr(os, "O_DIRECTORY"))
        try:
            fd = os.open("satellite_token", flags, dir_fd=directory_fd)
            try:
                st = os.fstat(fd)
                geteuid = getattr(os, "geteuid")
                if not stat.S_ISREG(st.st_mode) or (st.st_mode & 0o027) or st.st_uid not in (0, geteuid()):
                    return b""
                return os.read(fd, 131)
            finally:
                os.close(fd)
        finally:
            os.close(directory_fd)
    path = directory / "satellite_token"
    if directory.is_symlink() or path.is_symlink() or not path.is_file():
        return b""
    with path.open("rb") as credential:
        return credential.read(131)


class Settings(BaseSettings):
    # Runtime callers may opt in with Settings(_env_file=".env").
    model_config = SettingsConfigDict(env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True)

    gemini_api_key: str = Field(default="", repr=False, exclude=True)
    gemini_model: str = Field(
        default="gemini-live-1", validation_alias=AliasChoices("gemini_model", "gemini_live_model")
    )
    gemini_thinking_level: str = "MINIMAL"
    gemini_voice: str = "Aoede"
    ha_url: str = "http://homeassistant.local:8123"
    ha_token: str = Field(default="", repr=False, exclude=True)
    ha_dry_run: bool = True
    ha_alarm_entity: str = Field(default="alarm_control_panel.home_alarm", pattern=r"^[a-z0-9_]+\.[a-z0-9_]+$")
    house_config_path: Path = Path("data/house_config.json")
    reminders_path: Path = Path("data/reminders.json")
    mcp_servers_path: Path = Path("data/mcp_servers.json")
    mcp_decision_model: str = "gemini-decision-2"
    mcp_fast_model: str = "gemini-3.5-flash-lite"
    mcp_deep_model: str = "gemini-4-helium"
    web_search_enabled: bool = True
    news_feeds_enabled: bool = True
    timer_chime_path: Path | None = None
    alarm_guard_enabled: bool = True
    alarm_stale_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    voice_id_enabled: bool = True
    speaker_roles: dict[str, str] = Field(default_factory=lambda: {"alex": "admin", "sam": "household"})
    voice_id_threshold: float = Field(default=0.46, ge=-1, le=1)
    voice_id_grace_threshold: float = Field(default=0.34, ge=-1, le=1)
    voice_id_grace_seconds: float = Field(default=30.0, ge=0.0, le=300.0)
    voice_id_grace_min_audio_s: float = Field(default=0.35, ge=0.2, le=0.6)
    voice_id_model_path: Path = Path("models/wespeaker_en_voxceleb_resnet34_LM.onnx")
    voice_id_model_url: str = VOICE_ID_MODEL_URL
    voice_id_model_sha256: str | None = Field(default=VOICE_ID_MODEL_SHA256, pattern=r"^[0-9a-fA-F]{64}$")
    voiceprints_path: Path = Path("data/voiceprints.json")
    voice_id_min_speech_s: float = Field(default=1.4, ge=0.6, le=VOICE_ID_WINDOW_S)
    voice_id_wait_timeout_s: float = Field(default=1.2, gt=0, allow_inf_nan=False)
    voice_id_threads: int = Field(default=2, ge=1, le=4)
    voice_id_require_enrolled: bool = True
    voice_id_max_verdict_age_s: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    voice_id_vad_rms: float = Field(default=90.0, gt=0, le=32768)
    audio_device_match: str = "Jabra"
    input_device_index: int | None = None
    output_device_index: int | None = None
    wake_word_enabled: bool = True
    wake_word: str = "alexa"
    wake_word_threshold: float | None = Field(default=0.80, ge=0.0, le=1.0)
    wake_word_cooldown_s: float = Field(default=0.8, ge=0.0, le=5.0)
    wake_chime_enabled: bool = True
    max_session_seconds: int = 300
    silence_timeout_seconds: int = 15
    google_client_secret_path: Path = Path("data/google_client_secret.json")
    google_tokens_path: Path = Path("data/google_tokens.json")
    google_default_account: str | None = None
    default_room: str = "living_room"
    data_dir: Path = Path("data")
    debug_telemetry: bool = False
    debug_log_path: Path = Path("data/debug_telemetry.jsonl")
    usage_ledger_path: Path = Path("data/usage_ledger.json")
    hub_bind_host: str = "0.0.0.0"
    hub_port: int = Field(default=8765, ge=1024, le=65535)
    hub_tls_cert_path: Path = Path("data/tls/hub_server.crt")
    hub_tls_key_path: Path = Path("data/tls/hub_server.key")
    hub_ca_cert_path: Path = Path("data/tls/hub_ca.crt")
    hub_tls_san_ips: tuple[str, ...] = ("127.0.0.1",)
    hub_tls_san_dns: tuple[str, ...] = ("localhost",)
    satellites_path: Path = Path("data/satellites.json")
    esphome_satellites_path: Path = Path("data/esphome_satellites.json")
    hub_arbitration_ms: int = Field(default=120, ge=0, le=500)
    satellite_hub_url: str = "wss://voice-hub.local:8765"
    satellite_token: str = Field(default="", repr=False, exclude=True)
    satellite_ca_cert_path: Path = Path("data/tls/hub_ca.crt")
    ota_dir: Path = Path("data/ota")
    ota_private_key_dir: Path = Path("data/ota_keys")
    ota_public_key_path: Path = Path("data/ota/ota_signing.pub")
    ota_enabled: bool = False
    ota_health_confirm_s: float = Field(default=5.0, ge=0.0, le=120.0)
    ota_root: Path = Path("data/ota_slots")
    usd_to_gbp: float = Field(default=0.79, gt=0, allow_inf_nan=False)
    monthly_credit_gbp: float = Field(default=7.63, ge=0, allow_inf_nan=False)

    @cached_property
    def house_config(self) -> HouseConfig:
        return load_house_config(self.house_config_path)

    def resolve_satellite_token(self) -> str:
        """Use a systemd credential only if no explicit token was supplied."""
        if self.satellite_token or "satellite_token" in self.model_fields_set:
            return self.satellite_token
        directory = Path(os.environ.get("CREDENTIALS_DIRECTORY", ""))
        if not directory.is_absolute():
            return ""
        try:
            value = _read_satellite_credential(directory)
            return value.decode("ascii").rstrip("\r\n") if len(value) <= 130 else ""
        except (AttributeError, OSError, UnicodeError):
            return ""

    @property
    def alarm_guard_required(self) -> bool:
        # Real HA control may not disable the interlock. Offline simulation needs no HA.
        return not self.ha_dry_run or (self.alarm_guard_enabled and bool(self.ha_token.strip()))

    @property
    def voice_id_required(self) -> bool:
        return not self.ha_dry_run or self.voice_id_enabled

    @model_validator(mode="after")
    def validate_voice_id_thresholds(self) -> Self:
        if self.voice_id_grace_threshold > self.voice_id_threshold:
            raise ValueError("Voice ID grace threshold cannot exceed the high threshold.")
        debug_targets = {self.debug_log_path.resolve(), self.debug_log_path.with_suffix(".jsonl.1").resolve()}
        protected = {self.google_client_secret_path.resolve(), self.google_tokens_path.resolve()}
        if debug_targets & protected:
            raise ValueError("Debug log path cannot collide with Google credential files.")
        if self.house_config_path.resolve() in debug_targets | protected:
            raise ValueError("House config path cannot collide with debug logs or Google credential files.")
        if self.esphome_satellites_path.resolve() in debug_targets:
            raise ValueError("Debug log path cannot collide with the ESPHome satellite configuration.")
        if self.mcp_servers_path.resolve() in debug_targets | protected:
            raise ValueError("MCP server config path cannot collide with debug logs or Google credential files.")
        tls_paths = (
            self.satellites_path, self.hub_tls_key_path, self.hub_tls_cert_path,
            self.hub_ca_cert_path, self.hub_ca_cert_path.with_suffix(".key"), self.satellite_ca_cert_path,
            self.hub_ca_cert_path.parent.parent / "tls_ca" / "hub_ca.key",
        )
        if debug_targets & {path.resolve() for path in tls_paths}:
            raise ValueError("Debug log path cannot collide with the satellite registry or TLS files.")
        if debug_targets & {(self.ota_private_key_dir / "ota_signing.key").resolve(), self.ota_public_key_path.resolve()}:
            raise ValueError("Debug log path cannot collide with OTA signing files.")
        reminder_conflicts = (
            *tls_paths, self.house_config_path, self.esphome_satellites_path, self.mcp_servers_path,
            self.voiceprints_path, self.usage_ledger_path, self.voice_id_model_path,
            self.ota_private_key_dir / "ota_signing.key", self.ota_public_key_path,
        )
        if self.reminders_path.resolve() in debug_targets | protected | {p.resolve() for p in reminder_conflicts}:
            raise ValueError("Reminder store cannot collide with other application files.")
        rooms = KNOWN_ROOMS if self.default_room.strip().lower() in KNOWN_ROOMS else self.house_config.rooms
        self.default_room = normalize_room(self.default_room, known_rooms=rooms)
        return self

    @field_validator("speaker_roles")
    @classmethod
    def validate_speaker_roles(cls, value: dict[str, str]) -> dict[str, str]:
        roles: dict[str, str] = {}
        for name, role in value.items():
            key = name.strip().casefold()
            if not key or role not in {"admin", "household"}:
                raise ValueError("Speaker roles require a name and an admin or household role.")
            if key in roles and roles[key] != role:
                raise ValueError("Conflicting roles for the same speaker.")
            roles[key] = role
        return roles

    @field_validator("wake_word")
    @classmethod
    def validate_wake_word(cls, value: str) -> str:
        name = value.lower()
        if name not in WAKE_MODELS:
            raise ValueError(f"Wake word must be one of: {', '.join(WAKE_MODELS)}")
        return name

    @field_validator("max_session_seconds")
    @classmethod
    def clamp_session(cls, value: int) -> int:
        return min(600, max(15, value))

    @field_validator("silence_timeout_seconds")
    @classmethod
    def clamp_silence(cls, value: int) -> int:
        return min(120, max(5, value))
