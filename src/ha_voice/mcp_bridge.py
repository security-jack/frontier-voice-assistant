"""Async HTTP JSON-RPC 2.0 client and closed-policy config for local MCP sidecars."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .reminders import printable_text

log = logging.getLogger(__name__)

McpCategory = Literal["pi", "ha", "ha_diag", "lists", "deals", "finance", "property"]
McpAccess = Literal["public", "household", "admin"]

BLOCKED_MCP_SERVERS = frozenset({"trading212"})
MAX_CONFIG_BYTES = 64 * 1024
MAX_HTTP_RESPONSE_BYTES = 512 * 1024
MAX_TOOL_RESULT_CHARS = 6_000
MAX_TOOLS_PER_SERVER = 40
_SERVER_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_PROTOCOL_VERSION = "2025-03-26"
_MUTATING_PREFIXES = (
    "create_", "delete_", "remove_", "update_", "set_", "add_", "write_", "send_", "post_", "put_",
    "patch_", "drop_", "clear_", "exec_", "run_", "place_", "cancel_", "modify_", "edit_",
    "check_item", "uncheck_item", "rename_",
)
_MUTATING_VERBS = frozenset(prefix.rstrip("_") for prefix in _MUTATING_PREFIXES)


def _is_blocked_identifier(text: str) -> bool:
    for _ in range(2):
        text = unquote(text)
    normalized = re.sub(r"[^a-z0-9]", "", text.lower())
    return any(blocked in normalized for blocked in BLOCKED_MCP_SERVERS)


class McpServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    url: str
    category: McpCategory
    description: str
    access: McpAccess = "public"
    read_tools: tuple[str, ...] = ()
    write_tools: tuple[str, ...] = ()
    denied_tools: tuple[str, ...] = ()
    untrusted_external: bool = True
    timeout_s: float = Field(default=15.0, gt=0.0, le=60.0)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        name = value.strip().lower()
        if not _SERVER_NAME.fullmatch(name) or "__" in name:
            raise ValueError("MCP server name must be lowercase ASCII letters, digits, '_' or '-' without '__'.")
        if _is_blocked_identifier(name):
            raise ValueError(f"MCP server '{name}' is prohibited by policy.")
        return name

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        raw = value.strip()
        parsed = urlparse(raw)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("MCP server URL must be an http:// or https:// endpoint with a host.")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("MCP server URL must not embed credentials.")
        if parsed.query or parsed.fragment:
            raise ValueError("MCP server URL must not contain query parameters or fragments.")
        if _is_blocked_identifier(parsed.hostname) or _is_blocked_identifier(parsed.path):
            raise ValueError("MCP server URL targets a prohibited service.")
        return raw

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        clean = printable_text(value, 160)
        if not clean:
            raise ValueError("MCP server description must be non-empty printable text.")
        return clean

    @field_validator("read_tools", "write_tools", "denied_tools")
    @classmethod
    def validate_tool_names(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for item in values:
            name = item.strip()
            if not _TOOL_NAME.fullmatch(name):
                raise ValueError(f"Invalid MCP tool name: {item!r}")
            cleaned.append(name)
        return tuple(cleaned)

    @model_validator(mode="after")
    def require_admin_for_host_tools(self) -> McpServerConfig:
        if (self.category == "pi" or self.name == "pi_health") and self.access != "admin":
            raise ValueError("Host health MCP servers require admin access.")
        if (self.category == "ha_diag" or self.name == "homeassistant_diag") and self.access != "admin":
            raise ValueError("Home Assistant diagnostics MCP servers require admin access.")
        return self

    def permits_read(self, tool: str) -> bool:
        return (
            bool(_TOOL_NAME.fullmatch(tool))
            and not _is_blocked_identifier(tool)
            and tool not in self.denied_tools and tool not in self.write_tools
            and (not self.read_tools or tool in self.read_tools)
            and not any(
                part in _MUTATING_VERBS or part.startswith(_MUTATING_PREFIXES)
                for part in re.split(r"[.:]", tool.lower().replace("-", "_"))
            )
        )


class McpConfigFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    servers: tuple[McpServerConfig, ...] = ()


def load_mcp_servers(path: Path) -> dict[str, McpServerConfig]:
    """Load and validate MCP server definitions; returns empty dict if file does not exist."""
    try:
        with path.open("rb") as file:
            raw = file.read(MAX_CONFIG_BYTES + 1)
    except FileNotFoundError:
        return {}
    if len(raw) > MAX_CONFIG_BYTES:
        raise ValueError("MCP server configuration file exceeds size limit.")
    parsed = McpConfigFile.model_validate_json(raw.decode("utf-8"))
    servers: dict[str, McpServerConfig] = {}
    for server in parsed.servers:
        if server.name in servers:
            raise ValueError(f"Duplicate MCP server name: {server.name}")
        servers[server.name] = server
    return servers


@dataclass(frozen=True, slots=True)
class McpToolInfo:
    server: str
    name: str
    description: str
    input_schema: dict[str, Any]


def _extract_mcp_text(result: Any) -> str:
    """Extract and bound readable text from an MCP tools/call result."""
    parts: list[str] = []
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item, dict):
                    parts.append(json.dumps(item, ensure_ascii=False))
        structured = result.get("structuredContent")
        if not parts and structured is not None:
            parts.append(json.dumps(structured, ensure_ascii=False))
    if not parts:
        parts.append(json.dumps(result, ensure_ascii=False) if not isinstance(result, str) else result)
    combined = "\n".join(parts)
    # Keep newlines for readability while removing control characters.
    sanitized = "".join(c for c in combined if c.isprintable() or c in "\n\t").strip()
    if len(sanitized) > MAX_TOOL_RESULT_CHARS:
        return sanitized[:MAX_TOOL_RESULT_CHARS].rstrip() + "\n...[truncated]"
    return sanitized


def _parse_jsonrpc_bytes(raw: bytes, content_type_header: str) -> dict[str, Any]:
    content_type = content_type_header.split(";", 1)[0].strip().lower()
    text = raw.decode("utf-8")
    if content_type == "text/event-stream":
        # MCP Streamable HTTP may wrap JSON-RPC responses in SSE data frames.
        for line in text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    parsed = json.loads(payload)
                    if isinstance(parsed, dict) and "method" not in parsed and ("result" in parsed or "error" in parsed):
                        return parsed
        raise ValueError("Empty SSE MCP response.")
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON-RPC object response.")
    return parsed


class McpHttpClient:
    """Persistent async HTTP JSON-RPC 2.0 client for local MCP servers."""

    def __init__(
        self,
        servers: dict[str, McpServerConfig],
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.servers = dict(servers)
        self._http = httpx.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            transport=transport,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "Accept-Encoding": "identity",
            },
        )
        self._session_ids: dict[str, str] = {}
        self._session_gen: dict[str, int] = dict.fromkeys(servers, 0)
        self._initialized: set[str] = set()
        self._tools_cache: dict[str, tuple[McpToolInfo, ...]] = {}
        self._locks: dict[str, asyncio.Lock] = {name: asyncio.Lock() for name in servers}
        self._next_id = 0

    async def __aenter__(self) -> McpHttpClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    def _rpc_id(self) -> int:
        self._next_id += 1
        return self._next_id

    async def _post_rpc(
        self,
        config: McpServerConfig,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        notification: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        req_id: int | None = None
        if not notification:
            req_id = self._rpc_id()
            payload["id"] = req_id
        if params is not None:
            payload["params"] = params
        gen = self._session_gen.get(config.name, 0)
        headers: dict[str, str] = {}
        session_id = self._session_ids.get(config.name)
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        buf = bytearray()
        async with asyncio.timeout(config.timeout_s), self._http.stream(
            "POST",
            config.url,
            json=payload,
            headers=headers,
            timeout=config.timeout_s,
        ) as response:
            encoding = response.headers.get("content-encoding", "").strip().lower()
            if encoding and encoding != "identity":
                raise ValueError("Unexpected compressed MCP response.")
            new_session = response.headers.get("mcp-session-id", "").strip()
            if notification and response.status_code in {200, 202, 204}:
                if new_session and self._session_gen.get(config.name, 0) == gen:
                    self._session_ids[config.name] = new_session
                return {}
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                if len(buf) + len(chunk) > MAX_HTTP_RESPONSE_BYTES:
                    raise ValueError("MCP HTTP response exceeds size limit.")
                buf.extend(chunk)
            content_type = response.headers.get("content-type", "")
        body = _parse_jsonrpc_bytes(bytes(buf), content_type)
        if "method" in body:
            raise ValueError("Unexpected JSON-RPC request in MCP response.")
        if req_id is not None and (type(body.get("id")) is not int or body.get("id") != req_id):
            raise ValueError("Mismatched JSON-RPC response ID.")
        if "error" in body and body["error"] is not None:
            err = body["error"]
            msg = err.get("message", "MCP error") if isinstance(err, dict) else str(err)
            raise RuntimeError(printable_text(str(msg), 160) or "MCP error")
        if "result" not in body:
            raise ValueError("Missing result in JSON-RPC response.")
        if new_session and self._session_gen.get(config.name, 0) == gen:
            self._session_ids[config.name] = new_session
        result = body.get("result")
        return result if isinstance(result, dict) else {"value": result}

    async def _ensure_initialized(self, name: str) -> McpServerConfig:
        config = self.servers.get(name)
        if config is None:
            raise ValueError(f"Unknown MCP server: {name}")
        if name in self._initialized:
            return config
        async with self._locks[name]:
            if name in self._initialized:
                return config
            await self._post_rpc(
                config,
                "initialize",
                {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "frontier-voice-hub", "version": "0.1.0"},
                },
            )
            try:
                await self._post_rpc(config, "notifications/initialized", notification=True)
            except httpx.HTTPError:
                pass  # Some lightweight bridges ignore notification endpoints.
            self._initialized.add(name)
        return config

    async def _invalidate(self, name: str, expected_gen: int | None = None) -> None:
        lock = self._locks.get(name)
        if lock is None:
            return
        async with lock:
            if expected_gen is not None and self._session_gen.get(name, 0) != expected_gen:
                return
            self._session_gen[name] = self._session_gen.get(name, 0) + 1
            self._initialized.discard(name)
            self._session_ids.pop(name, None)
            self._tools_cache.pop(name, None)

    async def list_tools(self, server_name: str, *, include_writes: bool = True) -> tuple[McpToolInfo, ...]:
        config = self.servers.get(server_name)
        if config is None:
            raise ValueError(f"Unknown MCP server: {server_name}")
        cached = self._tools_cache.get(server_name)
        if cached is None:
            gen = self._session_gen.get(server_name, 0)
            try:
                await self._ensure_initialized(server_name)
                gen = self._session_gen.get(server_name, 0)
                result = await self._post_rpc(config, "tools/list", {})
            except (httpx.HTTPError, TimeoutError, RuntimeError, ValueError):
                await self._invalidate(server_name, gen)
                await self._ensure_initialized(server_name)
                gen = self._session_gen.get(server_name, 0)
                result = await self._post_rpc(config, "tools/list", {})
            raw_tools = result.get("tools", [])
            parsed: list[McpToolInfo] = []
            if isinstance(raw_tools, list):
                for entry in raw_tools[:MAX_TOOLS_PER_SERVER]:
                    if not isinstance(entry, dict):
                        continue
                    tname = entry.get("name")
                    if not isinstance(tname, str) or not _TOOL_NAME.fullmatch(tname):
                        continue
                    if tname in config.denied_tools or _is_blocked_identifier(tname):
                        continue
                    desc = printable_text(str(entry.get("description", "")), 240)
                    schema = entry.get("inputSchema")
                    parsed.append(McpToolInfo(
                        server=server_name,
                        name=tname,
                        description=desc,
                        input_schema=schema if isinstance(schema, dict) else {"type": "object", "properties": {}},
                    ))
            async with self._locks[server_name]:
                if self._session_gen.get(server_name, 0) == gen:
                    cached = self._tools_cache.setdefault(server_name, tuple(parsed))
                else:
                    cached = self._tools_cache.get(server_name, ())
        return cached if include_writes else tuple(tool for tool in cached if config.permits_read(tool.name))

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        allow_write: bool = False,
        before_call: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        config = self.servers.get(server_name)
        if config is None:
            return {"ok": False, "error": f"Unknown MCP server: {server_name}"}
        if not isinstance(tool_name, str) or not _TOOL_NAME.fullmatch(tool_name):
            return {"ok": False, "error": "Invalid MCP tool name."}
        if tool_name in config.denied_tools or _is_blocked_identifier(tool_name):
            return {"ok": False, "error": f"Tool {tool_name} is denied by policy."}
        is_write = tool_name in config.write_tools
        if is_write and not allow_write:
            return {"ok": False, "error": f"Tool {tool_name} requires a verified household speaker."}
        if not allow_write and not config.permits_read(tool_name):
            return {"ok": False, "error": f"Tool {tool_name} is not permitted for read-only access."}
        args = arguments if isinstance(arguments, dict) else {}
        gen = self._session_gen.get(server_name, 0)

        async def invoke() -> dict[str, Any] | None:
            nonlocal gen
            if before_call is not None and not before_call():
                return None
            await self._ensure_initialized(server_name)
            gen = self._session_gen.get(server_name, 0)
            if before_call is not None and not before_call():
                return None
            return await self._post_rpc(config, "tools/call", {"name": tool_name, "arguments": args})

        try:
            result = await invoke()
        except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.HTTPStatusError) as exc:
            await self._invalidate(server_name, gen)
            # Never auto-retry non-idempotent writes (or ReadTimeout where the sidecar may have applied it).
            if allow_write or is_write:
                log.warning("MCP write call failed on %s (%s); not retrying.", server_name, type(exc).__name__)
                return {"ok": False, "error": f"MCP server '{server_name}' is temporarily unavailable."}
            try:
                result = await invoke()
            except Exception as retry_exc:
                await self._invalidate(server_name, gen)
                log.warning("MCP tool call failed on %s (%s).", server_name, type(retry_exc).__name__)
                return {"ok": False, "error": f"MCP server '{server_name}' is temporarily unavailable."}
        except (httpx.HTTPError, TimeoutError) as exc:
            await self._invalidate(server_name, gen)
            log.warning("MCP tool call timed out on %s (%s).", server_name, type(exc).__name__)
            return {"ok": False, "error": f"MCP server '{server_name}' timed out."}
        except Exception as exc:
            log.warning("MCP tool call rejected on %s (%s).", server_name, type(exc).__name__)
            return {"ok": False, "error": f"MCP tool '{tool_name}' failed."}
        if result is None:
            return {"ok": False, "error": "Operation is no longer permitted."}
        is_error = bool(result.get("isError"))
        text = _extract_mcp_text(result)
        return {
            "ok": not is_error,
            "server": server_name,
            "tool": tool_name,
            "untrusted_data": config.untrusted_external,
            "content": text,
        }
