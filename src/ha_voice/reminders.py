"""Persistent, wall-clock scheduled reminders."""

import asyncio
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable, Collection
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from .policy import KNOWN_ROOMS, normalize_room

log = logging.getLogger(__name__)
REPEAT_MODES = ("none", "daily", "weekdays", "weekly")
MAX_DELAY = 365 * 86_400
_MAX_STORE_BYTES = 256 * 1024
_POLL_SECONDS = 30.0


def printable_text(text: str, limit: int) -> str:
    return "".join(c for c in text if c.isprintable()).strip()[:limit].rstrip()


@dataclass(frozen=True, slots=True)
class ReminderInfo:
    reminder_id: str
    message: str
    room: str
    speaker: str
    due_at_utc: str
    repeat: str


@dataclass(frozen=True, slots=True)
class _Entry:
    info: ReminderInfo
    due: datetime
    # Keep the intended wall time even when a spring gap shifts a run forward.
    local_time: time


class ReminderManager:
    def __init__(
        self, path: Path, *, on_due: Callable[[ReminderInfo], Awaitable[None] | None] | None = None,
        known_rooms: Collection[str] = KNOWN_ROOMS, timezone_name: str = "Europe/London",
        max_reminders: int = 50, missed_grace_seconds: int = 900,
    ):
        if max_reminders < 1 or missed_grace_seconds < 0:
            raise ValueError("Invalid reminder capacity or grace period.")
        self.path = path
        self.timezone = ZoneInfo(timezone_name)
        self._rooms = frozenset(known_rooms)
        self._max_reminders = max_reminders
        self._grace = timedelta(seconds=missed_grace_seconds)
        self._on_due = on_due
        self._entries: dict[str, _Entry] = {}
        self._loaded = self._closed = False
        self._changed = asyncio.Event()
        self._scheduler: asyncio.Task[None] | None = None
        self._callbacks: set[asyncio.Task[None]] = set()

    def _room(self, room: str) -> str:
        if not isinstance(room, str):
            raise ValueError("Expected a room name.")
        return "all" if room.strip().casefold() == "all" else normalize_room(room, known_rooms=self._rooms)

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            with self.path.open("rb") as file:
                raw = file.read(_MAX_STORE_BYTES + 1)
            if len(raw) > _MAX_STORE_BYTES:
                raise ValueError("Oversized reminder store.")
            rows = json.loads(raw)
            if not isinstance(rows, list) or len(rows) > self._max_reminders:
                raise ValueError("Invalid reminder store.")
            entries: dict[str, _Entry] = {}
            for row in rows:
                fields = {key: row[key] for key in ReminderInfo.__dataclass_fields__}
                if any(not isinstance(value, str) for value in fields.values()):
                    raise ValueError("Invalid reminder entry.")
                info = ReminderInfo(**fields)
                due = datetime.fromisoformat(info.due_at_utc)
                if (not re.fullmatch(r"[0-9a-f]{32}", info.reminder_id) or info.reminder_id in entries
                        or not info.message or printable_text(info.message, 160) != info.message
                        or printable_text(info.speaker, 40) != info.speaker or self._room(info.room) != info.room
                        or due.utcoffset() != timedelta(0) or info.repeat not in REPEAT_MODES):
                    raise ValueError("Invalid reminder entry.")
                local_time = time.fromisoformat(row["local_time"]) if "local_time" in row else due.astimezone(self.timezone).time()
                if local_time.tzinfo is not None:
                    raise ValueError("Invalid recurrence time.")
                entries[info.reminder_id] = _Entry(info, due.astimezone(UTC), local_time)
            self._entries = entries
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError):
            log.warning("Reminder store could not be loaded; ignoring persisted reminders.")

    def _save(self, entries: dict[str, _Entry]) -> None:
        rows = [dict(asdict(entry.info), local_time=entry.local_time.isoformat()) for entry in entries.values()]
        data = json.dumps(rows, ensure_ascii=False).encode("utf-8")
        if len(data) > _MAX_STORE_BYTES:
            raise ValueError("Reminder store is full.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(dir=self.path.parent, suffix=".reminders.tmp", delete=False) as file:
                temporary = Path(file.name)  # Created with mode 0o600 on POSIX.
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self._entries = entries
        self._changed.set()

    async def start(self) -> None:
        if not self._closed and self._scheduler is None:
            self._load()
            self._process_due(datetime.now(UTC))
            self._scheduler = asyncio.create_task(self._schedule())

    def _next(self, entry: _Entry, now: datetime) -> _Entry:
        previous = entry.due.astimezone(self.timezone).date()
        date = max(previous + timedelta(days=1), now.astimezone(self.timezone).date())
        if entry.info.repeat == "weekly":
            date += timedelta(days=(previous.weekday() - date.weekday()) % 7)
        step = timedelta(days=7 if entry.info.repeat == "weekly" else 1)
        while True:
            due = datetime.combine(date, entry.local_time, self.timezone).astimezone(UTC)
            if due > now and (entry.info.repeat != "weekdays" or date.weekday() < 5):
                return _Entry(replace(entry.info, due_at_utc=due.isoformat()), due, entry.local_time)
            date += step

    def _process_due(self, now: datetime) -> bool:
        due = sorted((entry for entry in self._entries.values() if entry.due <= now), key=lambda entry: entry.due)
        if not due:
            return True
        entries = self._entries.copy()
        for entry in due:
            key = entry.info.reminder_id
            if entry.info.repeat == "none":
                del entries[key]
            else:
                entries[key] = self._next(entry, now)
        try:
            self._save(entries)
        except (OSError, ValueError):
            log.warning("Unable to persist due reminders; delivery deferred.")
            return False
        for entry in due:
            if now - entry.due <= self._grace and self._on_due is not None:
                task = asyncio.create_task(self._deliver(entry.info))
                self._callbacks.add(task)
                task.add_done_callback(self._callbacks.discard)
        return True

    async def _deliver(self, reminder: ReminderInfo) -> None:
        try:
            if self._on_due is not None:
                result = self._on_due(reminder)
                if result is not None:
                    await result
        except Exception:
            log.warning("Reminder delivery failed.")

    async def _schedule(self) -> None:
        while not self._closed:
            now = datetime.now(UTC)
            updated = self._process_due(now)
            self._changed.clear()
            delay = _POLL_SECONDS
            if updated and self._entries:
                soonest = min(entry.due for entry in self._entries.values())
                delay = min(delay, max(0.0, (soonest - datetime.now(UTC)).total_seconds()))
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=delay)
            except TimeoutError:
                pass

    def set_reminder(
        self, message: str, *, room: str, speaker: str = "", in_seconds: int | None = None,
        at_iso: str | None = None, repeat: str = "none",
    ) -> dict[str, Any]:
        if self._closed:
            return {"ok": False, "error": "Reminder service is closed."}
        if not isinstance(message, str) or not (message := printable_text(message, 160)) or not isinstance(speaker, str):
            return {"ok": False, "error": "Expected reminder text and an optional speaker name."}
        if repeat not in REPEAT_MODES or (in_seconds is None) == (at_iso is None):
            return {"ok": False, "error": "Specify a valid repeat mode and exactly one reminder time."}
        now = datetime.now(UTC)
        try:
            room = self._room(room)
            if in_seconds is not None:
                if type(in_seconds) is not int or not 1 <= in_seconds <= MAX_DELAY:
                    raise ValueError("Invalid duration.")
                due = now + timedelta(seconds=in_seconds)
                local_time = due.astimezone(self.timezone).time()
            else:
                if not isinstance(at_iso, str) or not re.match(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", at_iso):
                    raise ValueError("Expected an ISO datetime.")
                local = datetime.fromisoformat(at_iso)
                if local.tzinfo is None:
                    local = local.replace(tzinfo=self.timezone)
                    local_time = local.time()
                else:
                    local_time = local.astimezone(self.timezone).time()
                due = local.astimezone(UTC)
            if not now < due <= now + timedelta(seconds=MAX_DELAY):
                raise ValueError("Time out of range.")
        except (ValueError, OverflowError):
            return {"ok": False, "error": "Expected a known room and a reminder time within the next 365 days."}
        self._load()
        if len(self._entries) >= self._max_reminders:
            return {"ok": False, "error": "Reminder limit reached."}
        info = ReminderInfo(uuid4().hex, message, room, printable_text(speaker, 40), due.isoformat(), repeat)
        entry = _Entry(info, due, local_time)
        try:
            self._save({**self._entries, info.reminder_id: entry})
        except (OSError, ValueError):
            return {"ok": False, "error": "Unable to save reminder."}
        return {"ok": True, **self._view(entry)}

    def _view(self, entry: _Entry) -> dict[str, Any]:
        info = entry.info
        return {"reminder_id": info.reminder_id, "message": info.message, "room": info.room,
                "due_at_local": entry.due.astimezone(self.timezone).isoformat(), "repeat": info.repeat}

    def list_reminders(self, *, room: str | None = None) -> dict[str, Any]:
        try:
            room = self._room(room) if room is not None else None
        except ValueError:
            return {"ok": False, "error": "Unknown reminder room."}
        self._load()
        now = datetime.now(UTC)
        return {"reminders": [
            {**self._view(entry), "remaining_seconds": max(0, round((entry.due - now).total_seconds()))}
            for entry in sorted(self._entries.values(), key=lambda item: item.due)
            if room is None or entry.info.room == room
        ]}

    def cancel_reminder(self, *, reminder_id: str | None = None, query: str | None = None,
                        room: str | None = None) -> dict[str, Any]:
        if self._closed:
            return {"ok": False, "error": "Reminder service is closed."}
        try:
            room = self._room(room) if room is not None else None
        except ValueError:
            return {"ok": False, "error": "Unknown reminder room."}
        if reminder_id is not None and not isinstance(reminder_id, str):
            return {"ok": False, "error": "Expected a reminder ID."}
        if reminder_id is None and (not isinstance(query, str) or not query.strip()):
            return {"ok": False, "error": "Specify a reminder ID or message to search for."}
        self._load()
        matches = [
            entry.info for entry in self._entries.values()
            if (room is None or entry.info.room == room)
            and (entry.info.reminder_id == reminder_id if reminder_id is not None
                 else (query or "").strip().casefold() in entry.info.message.casefold())
        ]
        if len(matches) > 1:
            return {"ok": False, "error": "Multiple reminders match; specify the reminder ID."}
        if not matches:
            return {"ok": False, "error": "No matching reminder found."}
        key = matches[0].reminder_id
        entries = self._entries.copy()
        del entries[key]
        try:
            self._save(entries)
        except (OSError, ValueError):
            return {"ok": False, "error": "Unable to cancel reminder."}
        return {"ok": True, "reminder_id": key}

    async def aclose(self) -> None:
        self._closed = True
        self._changed.set()
        if self._scheduler is not None:
            await self._scheduler
        await asyncio.gather(*(self._callbacks - {asyncio.current_task()}), return_exceptions=True)
