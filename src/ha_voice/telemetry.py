"""Opt-in local diagnostics. Only pass measurements and known labels, never payloads."""

import json
import logging
import math
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("ha_voice.telemetry")
_LABELS = frozenset({
    "event", "model", "thinking_level", "wake_word", "phrase", "speaker",
    "reason", "state", "name", "entity_id", "action", "error_type", "tier", "room", "role", "winner_room",
})
_PRIVATE_FIELD = re.compile(
    r"secret|credential|password|passwd|token|(?:^|_)key(?:_|$)|api_?key|auth|cookie|header|url|prompt|"
    r"transcript|message|payload|body|params|item|pcm|jpeg|voiceprint|embedding", re.I,
)
_PRIVATE_VALUE = re.compile(
    r"AIza[\w-]{20,}|eyJ[\w-]+\.[\w-]+|(?:sk|ghp|xox[baprs])[-_][\w-]{8,}|"
    r"(?<![a-z0-9])(?:bearer|secret|password|api[_ -]?key|token)(?![a-z0-9])", re.I,
)
_KEY = re.compile(r"[a-z][a-z0-9_]{0,47}")
_LABEL = re.compile(r"[\w .'-]+")
_MODEL = re.compile(r"(?:models/)?[\w.-]+")


def safe_label(key: str, value: str) -> str | None:
    """Validate the whole value before truncation; never stringify arbitrary objects."""
    if key not in _LABELS or _PRIVATE_VALUE.search(value):
        return None
    if not (_MODEL if key == "model" else _LABEL).fullmatch(value):
        return None
    return value if len(value) <= 96 else value[:93].rstrip() + "..."


class TelemetryRecorder:
    def __init__(self, enabled: bool = False, path: Path | None = None, *, max_bytes: int = 5_000_000):
        self.enabled = enabled
        self.path = path
        self.max_bytes = max_bytes
        self._warned = False

    def emit(self, event: str, **fields: Any) -> None:
        if not self.enabled:
            return
        event_label = safe_label("event", event) if _KEY.fullmatch(event) else None
        if event_label is None:
            return
        safe: dict[str, str | int | float | bool | None] = {}
        for key, value in fields.items():
            if key in {"ts", "mono_s"} or not _KEY.fullmatch(key) or _PRIVATE_FIELD.search(key):
                continue
            if isinstance(value, str):
                if (label := safe_label(key, value)) is not None:
                    safe[key] = label
            elif value is None or type(value) in (int, bool):
                safe[key] = value
            elif type(value) is float:
                safe[key] = value if math.isfinite(value) else None
        summary = " ".join(
            f"{key}={value:.3g}" if type(value) is float else f"{key}={value}"
            for key, value in safe.items()
        )
        log.debug("Telemetry | %s | %s", event_label, summary)
        path = self.path
        if path is None:
            return
        row = {"ts": datetime.now(UTC).isoformat(), "mono_s": time.monotonic(), "event": event_label, **safe}
        line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
        if len(line) > self.max_bytes:
            return
        try:
            if path.name.lower().startswith(".env") or path.is_symlink():
                raise OSError("Invalid telemetry destination")
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                size = 0
            if size + len(line) > self.max_bytes:
                path.replace(path.with_suffix(".jsonl.1"))
            with path.open("ab") as file:
                file.write(line)
        except OSError:
            if not self._warned:
                self._warned = True
                log.warning("Could not write local debug telemetry; console logging is still enabled.")


def pcm_stats(pcm: bytes) -> tuple[float, float]:
    """Return RMS in PCM16 units and dBFS; silence is -inf (JSON null)."""
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
    return rms, 20 * math.log10(rms / 32768) if rms else -math.inf
