"""Home Assistant alarm interlock; all snapshot reads and updates are event-loop local."""

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Any
from urllib.parse import urlsplit

import httpx
from websockets.asyncio.client import ClientConnection, connect

from .config import Settings
from .telemetry import TelemetryRecorder

log = logging.getLogger(__name__)
# websockets debug frames can contain the authentication message.
_wire_log = logging.Logger("alarm.websocket")
_wire_log.disabled = True
ALARM_STATES = frozenset({
    "disarmed", "armed_away", "armed_home", "armed_night", "armed_vacation", "armed_custom_bypass",
    "arming", "disarming", "pending", "triggered", "unknown", "unavailable",
})


class _NoRedirect(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        return exc


def _base_url(settings: Settings) -> str:
    url = urlsplit(settings.ha_url.rstrip("/"))
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise ValueError("Invalid Home Assistant URL.")
    return url.geturl()


def _state(record: Any) -> str | None:
    value = record.get("state") if isinstance(record, dict) else None
    return value if isinstance(value, str) else None


async def fetch_alarm_state(
    settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None
) -> str | None:
    """Read the live alarm regardless of HA dry-run mode; never expose response errors."""
    if not settings.ha_token.strip() or settings.ha_token.startswith("<"):
        return None
    try:
        async with httpx.AsyncClient(
            base_url=_base_url(settings), follow_redirects=False, trust_env=False,
            headers={"Authorization": f"Bearer {settings.ha_token}"}, timeout=5.0, transport=transport,
        ) as client:
            async with asyncio.timeout(5):
                response = await client.get(f"/api/states/{settings.ha_alarm_entity}")
                response.raise_for_status()
                return _state(response.json())
    except Exception:
        log.warning("Home Assistant alarm REST refresh failed.")
        return None


@dataclass(frozen=True, slots=True)
class AlarmSnapshot:
    state: str | None = None
    last_confirmed: float = 0.0
    connected: bool = False


class AlarmGuard:
    def __init__(
        self, settings: Settings, on_alarm_armed: Callable[[str], Awaitable[None]] | None = None,
        *, telemetry: TelemetryRecorder | None = None,
    ) -> None:
        self._settings = settings
        self.on_alarm_armed = on_alarm_armed
        self._telemetry = telemetry if telemetry is not None and telemetry.enabled else None
        self.snapshot = AlarmSnapshot()
        self._task: asyncio.Task[None] | None = None
        self._initial_attempt = asyncio.Event()

    def is_disarmed(self) -> bool:
        snap = self.snapshot
        return snap.connected and snap.state == "disarmed" and (
            time.monotonic() - snap.last_confirmed < self._settings.alarm_stale_seconds
        )

    async def _update(
        self, state: str | None, *, connected: bool, confirmation: bool = True, reason: str | None = None,
    ) -> None:
        before = self.snapshot
        confirmed = time.monotonic() if confirmation and connected else before.last_confirmed if connected else 0.0
        self.snapshot = AlarmSnapshot(state, confirmed, connected)
        # Use pre-transition state, not is_disarmed(), which is already false at expiration.
        left_disarmed = before.connected and before.state == "disarmed" and not self.is_disarmed()
        if (left_disarmed or reason is not None) and self.on_alarm_armed is not None:
            try:
                await self.on_alarm_armed(reason or state or "unavailable")
            except Exception:
                log.warning("Home Assistant alarm lock callback failed.")
        if self._telemetry is not None and (before.state != state or before.connected != connected):
            self._telemetry.emit("alarm_state", state=state if state in ALARM_STATES else "unavailable",
                                 connected=connected, allowed=self.is_disarmed())

    async def __aenter__(self) -> "AlarmGuard":
        self._initial_attempt.clear()
        self._task = asyncio.create_task(self._monitor())
        try:
            await self._initial_attempt.wait()
        except BaseException:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
            raise
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        await self._update(None, connected=False)

    async def _monitor(self) -> None:
        delay = 0.5
        while True:
            entered = False
            try:
                settings = self._settings
                base = _base_url(settings)
                url = ("wss" if base.startswith("https:") else "ws") + base[base.index(":"):] + "/api/websocket"
                async with _NoRedirect(
                    url, proxy=None, logger=_wire_log, open_timeout=5, close_timeout=1,
                    ping_interval=5, ping_timeout=5,
                ) as socket:
                    entered = True
                    try:
                        async with asyncio.timeout(5):
                            await self._subscribe(socket)
                        self._initial_attempt.set()
                        delay = 0.5
                        await self._watch(socket)
                    except TimeoutError:
                        await self._update(None, connected=False, reason="alarm_confirmation_timeout")
                        raise
                    except Exception:
                        # Invalidate before the socket's potentially slow close handshake.
                        await self._update(None, connected=False, reason="alarm_websocket_unavailable")
                        raise
                    except asyncio.CancelledError:
                        await self._update(None, connected=False)
                        raise
            except Exception:
                if not entered:
                    await self._update(None, connected=False, reason="alarm_websocket_unavailable")
                self._initial_attempt.set()
                log.warning("Home Assistant alarm WebSocket unavailable; retrying.")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)

    @staticmethod
    async def _recv(socket: ClientConnection) -> dict[str, Any]:
        message = json.loads(await socket.recv())
        if not isinstance(message, dict):
            raise ValueError("Invalid alarm WebSocket frame.")
        return message

    async def _subscribe(self, socket: ClientConnection) -> None:
        if (await self._recv(socket)).get("type") != "auth_required":
            raise ValueError("Unexpected alarm authentication frame.")
        await socket.send(json.dumps({"type": "auth", "access_token": self._settings.ha_token}))
        if (await self._recv(socket)).get("type") != "auth_ok":
            raise ValueError("Alarm authentication failed.")
        await socket.send(json.dumps({"id": 1, "type": "subscribe_events", "event_type": "state_changed"}))
        await self._result(socket, 1)
        await self._confirm(socket, 2)

    async def _watch(self, socket: ClientConnection) -> None:
        period = self._settings.alarm_stale_seconds / 2
        command_id = 3
        while True:
            confirmed = self.snapshot.last_confirmed
            try:
                async with asyncio.timeout(max(0, confirmed + period - time.monotonic())):
                    while time.monotonic() < confirmed + period:
                        message = await self._recv(socket)
                        if time.monotonic() >= confirmed + 2 * period:
                            raise TimeoutError
                        await self._handle_event(message)
            except TimeoutError:
                pass  # Time to request the next application-level confirmation.
            remaining = confirmed + 2 * period - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            async with asyncio.timeout(remaining):
                await self._confirm(socket, command_id, expires=confirmed + 2 * period)
            command_id += 1

    async def _confirm(
        self, socket: ClientConnection, command_id: int, *, expires: float | None = None,
    ) -> None:
        await socket.send(json.dumps({"id": command_id, "type": "get_states"}))
        states = await self._result(socket, command_id)
        if expires is not None and time.monotonic() >= expires:
            raise TimeoutError
        if not isinstance(states, list):
            raise ValueError("Invalid alarm state snapshot.")
        state = next(
            (_state(item) for item in states
             if isinstance(item, dict) and item.get("entity_id") == self._settings.ha_alarm_entity),
            None,
        )
        if state is None:
            raise ValueError("Alarm state missing from WebSocket snapshot.")
        await self._update(state, connected=True)

    async def _result(self, socket: ClientConnection, command_id: int) -> Any:
        while True:
            message = await self._recv(socket)
            if message.get("type") == "result" and message.get("id") == command_id:
                if message.get("success") is not True:
                    raise ValueError("Alarm WebSocket command failed.")
                return message.get("result")
            await self._handle_event(message)

    async def _handle_event(self, message: dict[str, Any]) -> None:
        if message.get("type") != "event" or message.get("id") != 1:
            return
        event = message.get("event")
        data = event.get("data") if isinstance(event, dict) and event.get("event_type") == "state_changed" else None
        if isinstance(data, dict) and data.get("entity_id") == self._settings.ha_alarm_entity:
            state = _state(data.get("new_state"))
            if self.snapshot.connected:
                if time.monotonic() - self.snapshot.last_confirmed >= self._settings.alarm_stale_seconds:
                    raise TimeoutError
                await self._update(state, connected=True, confirmation=False)
