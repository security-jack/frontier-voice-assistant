#!/usr/local/bin/python
"""Minimal stdlib-only stdio-to-HTTP JSON-RPC 2.0 bridge for local MCP sidecar containers.

Copies Docker-mounted /run/secrets/* into /tmp/mcp-secrets (0400, UID/GID 10001),
drops privileges to 10001:10001, spawns MCP_COMMAND over stdio, and serves POST /mcp
and GET /healthz strictly on the container's private Docker bridge.
"""

from __future__ import annotations

import asyncio
import errno
import json
import math
import os
import shlex
import signal
import stat
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from uuid import uuid4

MCP_UID = 10001
MCP_GID = 10001
SOURCE_DIR = Path("/run/secrets")
RUNTIME_DIR = Path("/tmp/mcp-secrets")
RUNTIME_HOME = Path("/tmp/mcp-runtime")
MAX_BODY_BYTES = 256 * 1024
MAX_HEADERS = 64
MAX_HEADER_BYTES = 16 * 1024
MAX_STDOUT_LINE_BYTES = 2 * 1024 * 1024
MAX_CONCURRENT_CONNECTIONS = 16
DEFAULT_PORT = 8090
DEFAULT_TIMEOUT_S = 14.0
_WRITE_TIMEOUT_S = 5.0
_SHUTDOWN_TIMEOUT_S = 3.0


@contextmanager
def _root_directory(path: Path) -> Iterator[int]:
    path.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid not in {0, MCP_UID}:
            raise RuntimeError("MCP runtime directories must be owned by root or the MCP user.")
        os.fchmod(fd, 0o700)
        yield fd
    finally:
        os.close(fd)


def _copy_secret(src_dir_fd: int, dir_fd: int, name: str) -> None:
    try:
        src_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=src_dir_fd)
    except OSError as exc:
        if exc.errno in {errno.ENOENT, errno.ELOOP, errno.ENXIO}:
            return
        raise
    try:
        if not stat.S_ISREG(os.fstat(src_fd).st_mode):
            return
        tmp_name = f".mcp-{uuid4().hex}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        dst_fd = os.open(tmp_name, flags, 0o400, dir_fd=dir_fd)
        try:
            try:
                while chunk := os.read(src_fd, 64 * 1024):
                    view = memoryview(chunk)
                    while view:
                        written = os.write(dst_fd, view)
                        if written <= 0:
                            raise OSError("Failed to copy MCP runtime secret.")
                        view = view[written:]
                os.fchmod(dst_fd, 0o400)
                os.fchown(dst_fd, MCP_UID, MCP_GID)
            finally:
                os.close(dst_fd)
            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(tmp_name, dir_fd=dir_fd)
    finally:
        os.close(src_fd)


_SERVICE_SECRETS_ENV: dict[str, str] = {
    "anylist": "ANYLIST_SECRETS_DIR",
    "hotukdeals": "HOTUKDEALS_SECRETS_DIR",
    "homeassistant_ro": "HOMEASSISTANT_SECRETS_DIR",
    "rightmove": "HOUSE_HUNTING_SECRETS_DIR",
    "propertytrack": "HOUSE_HUNTING_SECRETS_DIR",
    "land_registry": "HOUSE_HUNTING_SECRETS_DIR",
    "uk_schools": "HOUSE_HUNTING_SECRETS_DIR",
    "property_context": "HOUSE_HUNTING_SECRETS_DIR",
}


def _drop_privileges_and_prepare_secrets() -> None:
    os.umask(0o077)
    service = os.environ.get("MCP_SERVICE", "").strip().lower()
    secrets_env = _SERVICE_SECRETS_ENV.get(service)
    if secrets_env:
        os.environ[secrets_env] = str(RUNTIME_DIR)
    os.environ["HOME"] = str(RUNTIME_HOME)
    os.environ["XDG_CACHE_HOME"] = str(RUNTIME_HOME / ".cache")
    os.environ["XDG_DATA_HOME"] = str(RUNTIME_HOME / ".local/share")
    if os.name != "posix" or os.geteuid() != 0:
        return
    with ExitStack() as stack:
        dir_fd = stack.enter_context(_root_directory(RUNTIME_DIR))
        home_fd = stack.enter_context(_root_directory(RUNTIME_HOME))
        for stale in os.listdir(dir_fd):
            with suppress(FileNotFoundError):
                os.unlink(stale, dir_fd=dir_fd)
        try:
            src_dir_fd = os.open(SOURCE_DIR, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            pass
        else:
            stack.callback(os.close, src_dir_fd)
            for name in os.listdir(src_dir_fd):
                _copy_secret(src_dir_fd, dir_fd, name)
        os.fchmod(dir_fd, 0o500)
        os.fchown(dir_fd, MCP_UID, MCP_GID)
        os.fchown(home_fd, MCP_UID, MCP_GID)
    os.setgroups([])
    os.setgid(MCP_GID)
    os.setuid(MCP_UID)


class _StdioMcpProcess:
    def __init__(self, command: list[str], timeout_s: float):
        self._command = command
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("MCP timeout must be positive and finite.")
        self.timeout_s = timeout_s
        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._pgid: int | None = None
        self._cleanup: asyncio.Task[None] | None = None
        self._closing = False

    async def _ensure_running(self) -> asyncio.subprocess.Process:
        if self._proc is None or self._proc.returncode is not None:
            await self._restart()
            if self._closing:
                raise OSError("MCP backend is closing.")
            kwargs: dict[str, object] = {}
            if os.name == "posix":
                kwargs["start_new_session"] = True
            self._proc = await asyncio.create_subprocess_exec(
                *self._command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=sys.stderr,
                limit=MAX_STDOUT_LINE_BYTES,
                **kwargs,  # type: ignore[arg-type]
            )
            if os.name == "posix":
                self._pgid = self._proc.pid
            if self._closing:
                self._retire()
                raise OSError("MCP backend is closing.")
        return self._proc

    def _retire(self) -> None:
        proc, self._proc = self._proc, None
        pgid, self._pgid = self._pgid, None
        if proc is None and pgid is None:
            return
        with suppress(ProcessLookupError):
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            elif proc is not None and proc.returncode is None:
                proc.terminate()
        self._cleanup = asyncio.create_task(self._reap(proc, pgid))

    @staticmethod
    async def _reap(proc: asyncio.subprocess.Process | None, pgid: int | None) -> None:
        if pgid is not None:
            loop = asyncio.get_running_loop()
            grace = loop.time() + 0.25
            with suppress(ProcessLookupError):
                while loop.time() < grace:
                    os.killpg(pgid, 0)
                    await asyncio.sleep(0.025)
                os.killpg(pgid, signal.SIGKILL)
        elif proc is not None and proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.25)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    proc.kill()
        if proc is not None:
            with suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=1.0)

    async def _restart(self) -> None:
        self._retire()
        cleanup = self._cleanup
        if cleanup is not None:
            await asyncio.shield(cleanup)
            if self._cleanup is cleanup:
                self._cleanup = None

    async def send(
        self, message: dict[str, object], *, request_deadline: float | None = None,
        is_disconnected: Callable[[], bool] | None = None,
    ) -> tuple[int, bytes]:
        loop = asyncio.get_running_loop()
        deadline = request_deadline if request_deadline is not None else loop.time() + self.timeout_s
        unavailable = 503, b'{"error":"MCP backend is unavailable"}'
        timed_out = 504, b'{"error":"MCP request timed out"}'
        if "id" in message:
            req_id = message["id"]
            if isinstance(req_id, bool) or not isinstance(req_id, (str, int)):
                return 400, b'{"jsonrpc":"2.0","error":{"code":-32600,"message":"Invalid JSON-RPC id"}}'
            has_id = True
        else:
            req_id = None
            has_id = False
        encoded = (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")
        if self._closing or (is_disconnected is not None and is_disconnected()):
            return unavailable
        remaining = deadline - loop.time()
        if remaining <= 0:
            return timed_out
        try:
            await asyncio.wait_for(self._lock.acquire(), timeout=remaining)
        except TimeoutError:
            return timed_out
        try:
            if self._closing or (is_disconnected is not None and is_disconnected()):
                return unavailable
            if loop.time() >= deadline:
                return timed_out
            async with asyncio.timeout_at(deadline):
                try:
                    proc = await self._ensure_running()
                except OSError:
                    return 502, b'{"jsonrpc":"2.0","error":{"code":-32000,"message":"MCP backend failed to start"}}'
                assert proc.stdin is not None and proc.stdout is not None
                if self._closing or (is_disconnected is not None and is_disconnected()):
                    return unavailable
                if loop.time() >= deadline:
                    return timed_out
                proc.stdin.write(encoded)
                await proc.stdin.drain()
                if not has_id:
                    return 202, b""
                while True:
                    if loop.time() >= deadline:
                        raise TimeoutError
                    line = await proc.stdout.readline()
                    if not line:
                        raise EOFError("MCP child exited")
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        parsed = json.loads(stripped)
                    except (ValueError, RecursionError):
                        continue
                    if (
                        isinstance(parsed, dict)
                        and "method" not in parsed
                        and ("result" in parsed or "error" in parsed)
                        and type(parsed.get("id")) is type(req_id)
                        and parsed.get("id") == req_id
                    ):
                        return 200, stripped
        except TimeoutError:
            self._retire()
            return timed_out
        except (EOFError, ValueError, OSError):
            self._retire()
            return 502, b'{"jsonrpc":"2.0","error":{"code":-32000,"message":"MCP backend restarted"}}'
        except asyncio.CancelledError:
            self._retire()
            raise
        finally:
            self._lock.release()

    async def close(self) -> None:
        self._closing = True
        self._retire()
        with suppress(TimeoutError):
            async with asyncio.timeout(_SHUTDOWN_TIMEOUT_S), self._lock:
                await self._restart()


async def _write_http(writer: asyncio.StreamWriter, status: int, body: bytes, content_type: str = "application/json") -> None:
    reasons = {
        200: "OK", 202: "Accepted", 400: "Bad Request", 404: "Not Found",
        405: "Method Not Allowed", 413: "Payload Too Large", 431: "Request Header Fields Too Large",
        502: "Bad Gateway", 503: "Service Unavailable", 504: "Gateway Timeout",
    }
    reason = reasons.get(status, "Error")
    header = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii")
    writer.write(header + body)
    await asyncio.wait_for(writer.drain(), timeout=_WRITE_TIMEOUT_S)


class _ConnectionCount:
    def __init__(self) -> None:
        self.active_connections = 0


async def _handle_client(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    bridge: _StdioMcpProcess,
    service_name: str,
    connections: _ConnectionCount | None = None,
) -> None:
    acquired = False
    try:
        if connections is not None:
            if connections.active_connections >= MAX_CONCURRENT_CONNECTIONS:
                await _write_http(writer, 503, b'{"error":"too many connections"}')
                return
            connections.active_connections += 1
            acquired = True
        loop = asyncio.get_running_loop()
        started = loop.time()
        request_deadline = started + bridge.timeout_s
        header_deadline = min(request_deadline, started + 5.0)
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=header_deadline - loop.time())
        except ValueError:
            await _write_http(writer, 431, b'{"error":"request line too large"}')
            return
        if not request_line:
            return
        parts = request_line.decode("latin-1").strip().split()
        if len(parts) != 3 or parts[2] not in {"HTTP/1.0", "HTTP/1.1"}:
            await _write_http(writer, 400, b'{"error":"bad request"}')
            return
        method, path = parts[0].upper(), parts[1].split("?", 1)[0]
        headers: dict[str, str] = {}
        header_bytes = len(request_line)
        header_count = 0
        while True:
            remaining = header_deadline - loop.time()
            if remaining <= 0:
                return
            try:
                line = await asyncio.wait_for(reader.readline(), timeout=remaining)
            except ValueError:
                await _write_http(writer, 431, b'{"error":"header line too large"}')
                return
            if line in {b"\r\n", b"\n", b""}:
                break
            header_count += 1
            header_bytes += len(line)
            if header_count > MAX_HEADERS or header_bytes > MAX_HEADER_BYTES:
                await _write_http(writer, 431, b'{"error":"headers too large"}')
                return
            if b":" not in line:
                await _write_http(writer, 400, b'{"error":"malformed header"}')
                return
            k, v = line.decode("latin-1").split(":", 1)
            key = k.strip().lower()
            val = v.strip()
            if key == "content-length" and key in headers:
                await _write_http(writer, 400, b'{"error":"duplicate content-length"}')
                return
            headers[key] = val
        if "transfer-encoding" in headers:
            await _write_http(writer, 400, b'{"error":"transfer-encoding unsupported"}')
            return
        if path == "/healthz":
            if method != "GET":
                await _write_http(writer, 405, b'{"error":"method not allowed"}')
                return
            payload = json.dumps({"ok": True, "service": service_name}).encode("utf-8")
            await _write_http(writer, 200, payload)
            return
        if path != "/mcp":
            await _write_http(writer, 404, b'{"error":"not found"}')
            return
        if method != "POST":
            await _write_http(writer, 405, b'{"error":"method not allowed"}')
            return
        raw_len = headers.get("content-length", "")
        if not 1 <= len(raw_len) <= 10 or not raw_len.isascii() or not raw_len.isdigit():
            await _write_http(writer, 400, b'{"error":"invalid content-length"}')
            return
        length = int(raw_len)
        if length <= 0 or length > MAX_BODY_BYTES:
            await _write_http(writer, 413 if length > MAX_BODY_BYTES else 400, b'{"error":"invalid body size"}')
            return
        raw_body = await asyncio.wait_for(reader.readexactly(length), timeout=min(10.0, request_deadline - loop.time()))
        try:
            message = json.loads(raw_body.decode("utf-8"))
        except (ValueError, RecursionError):
            await _write_http(writer, 400, b'{"error":"invalid json"}')
            return
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            await _write_http(writer, 400, b'{"error":"expected json-rpc 2.0 request"}')
            return
        status, response_body = await bridge.send(
            message, request_deadline=request_deadline, is_disconnected=lambda: writer.is_closing() or reader.at_eof(),
        )
        await _write_http(writer, status, response_body)
    except (TimeoutError, asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
        pass
    finally:
        writer.close()
        try:
            await asyncio.wait_for(writer.wait_closed(), timeout=_WRITE_TIMEOUT_S)
        except Exception:
            pass
        finally:
            if acquired and connections is not None:
                connections.active_connections -= 1


async def _serve() -> None:
    command_str = os.environ.get("MCP_COMMAND", "").strip()
    if not command_str:
        raise RuntimeError("MCP_COMMAND environment variable is required.")
    service_name = os.environ.get("MCP_SERVICE", "mcp").strip() or "mcp"
    bind_host = os.environ.get("MCP_HTTP_HOST", "0.0.0.0").strip() or "0.0.0.0"
    port = int(os.environ.get("MCP_HTTP_PORT", str(DEFAULT_PORT)))
    timeout_s = float(os.environ.get("MCP_CALL_TIMEOUT_S", str(DEFAULT_TIMEOUT_S)))
    bridge = _StdioMcpProcess(shlex.split(command_str), timeout_s)
    connections = _ConnectionCount()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass
    server = await asyncio.start_server(
        lambda r, w: _handle_client(r, w, bridge, service_name, connections),
        host=bind_host,
        port=port,
    )
    print(f"MCP HTTP bridge ({service_name}) listening on {bind_host}:{port}", flush=True)
    try:
        async with server:
            await stop.wait()
    finally:
        await bridge.close()


def main() -> None:
    _drop_privileges_and_prepare_secrets()
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
