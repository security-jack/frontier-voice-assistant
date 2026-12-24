"""Event-loop-owned, in-memory room timers."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from .policy import KNOWN_ROOMS, normalize_room

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TimerInfo:
    timer_id: str
    room: str
    label: str
    duration_seconds: int
    expires_at: float


def _label(value: str) -> str:
    return "".join(char for char in value if char.isprintable()).strip()[:40].rstrip()


class TimerManager:
    def __init__(
        self, *, on_expire: Callable[[TimerInfo], Awaitable[None] | None] | None = None,
        max_timers: int = 20, known_rooms: Collection[str] = KNOWN_ROOMS,
    ):
        if type(max_timers) is not int or max_timers < 1:
            raise ValueError("Timer capacity must be a positive integer.")
        self._on_expire = on_expire
        self._max_timers = max_timers
        self._known_rooms = frozenset(known_rooms)
        self._active: dict[str, tuple[TimerInfo, asyncio.Task[None]]] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._closed = False

    def set_timer(self, duration_seconds: int, *, room: str, label: str = "") -> dict[str, Any]:
        if type(duration_seconds) is not int or not 1 <= duration_seconds <= 86_400:
            return {"ok": False, "error": "Duration must be a whole number from 1 to 86400 seconds."}
        room = normalize_room(room, known_rooms=self._known_rooms)
        if not isinstance(label, str):
            return {"ok": False, "error": "Timer label must be text."}
        if self._closed or len(self._active) >= self._max_timers:
            return {"ok": False, "error": "Timer service is closed." if self._closed else "Timer limit reached."}
        info = TimerInfo(uuid4().hex, room, _label(label), duration_seconds, time.monotonic() + duration_seconds)
        task = asyncio.get_running_loop().create_task(self._expire(info))
        self._active[info.timer_id] = (info, task)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return {
            "ok": True, "timer_id": info.timer_id, "room": room,
            "label": info.label, "duration_seconds": duration_seconds,
        }

    async def _expire(self, info: TimerInfo) -> None:
        try:
            await asyncio.sleep(max(0.0, info.expires_at - time.monotonic()))
            if self._on_expire is not None:
                result = self._on_expire(info)
                if result is not None:
                    await result
        except Exception:
            log.warning("Timer expiry callback failed.")
        finally:
            self._active.pop(info.timer_id, None)

    def list_timers(self, *, room: str | None = None) -> dict[str, Any]:
        room = normalize_room(room, known_rooms=self._known_rooms) if room is not None else None
        now = time.monotonic()
        timers = sorted(
            (info for info, _ in self._active.values() if room is None or info.room == room),
            key=lambda info: info.expires_at,
        )
        return {"timers": [
            {"timer_id": info.timer_id, "room": info.room, "label": info.label,
             "remaining_seconds": max(0, round(info.expires_at - now))}
            for info in timers
        ]}

    def cancel_timer(
        self, *, timer_id: str | None = None, label: str | None = None, room: str | None = None,
    ) -> dict[str, Any]:
        room = normalize_room(room, known_rooms=self._known_rooms) if room is not None else None
        if timer_id is not None and (not isinstance(timer_id, str) or not timer_id):
            return {"ok": False, "error": "Timer ID must be nonempty text."}
        if label is not None and not isinstance(label, str):
            return {"ok": False, "error": "Timer label must be text."}
        if timer_id is None and label is None and room is None:
            return {"ok": False, "error": "Specify a timer ID, label or room."}
        name = _label(label).casefold() if label is not None else None
        matches = [
            info for info, _ in self._active.values()
            if (room is None or info.room == room)
            and (info.timer_id == timer_id if timer_id is not None else name is None or info.label.casefold() == name)
        ]
        if not matches:
            return {"ok": False, "error": "No matching timer found."}
        if len(matches) != 1:
            return {"ok": False, "error": "Multiple timers match; specify the timer ID."}
        info = matches[0]
        _, task = self._active.pop(info.timer_id)
        task.cancel()
        return {"ok": True, "timer_id": info.timer_id, "room": info.room, "label": info.label}

    async def aclose(self) -> None:
        self._closed = True
        tasks = self._tasks - {asyncio.current_task()}
        self._active.clear()
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
