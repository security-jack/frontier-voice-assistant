"""Local Google OAuth and narrowly scoped Gmail/Calendar API calls."""

import asyncio
import base64
import binascii
import hashlib
import inspect
import json
import re
import secrets
import time
import webbrowser
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.errors import MessageError
from email.headerregistry import Address
from email.message import EmailMessage, Message
from email.policy import SMTP
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Self
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

from .config import Settings

GOOGLE_SCOPES = (
    "https://www.googleapis.com/auth/gmail.messages.readonly",
    "https://www.googleapis.com/auth/gmail.drafts.readonly",
    "https://www.googleapis.com/auth/gmail.drafts.create",
    "https://www.googleapis.com/auth/calendar.readonly",
)
_GMAIL = "https://gmail.googleapis.com/gmail/v1/users/me"
_CALENDAR = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
_AUTH_URIS = frozenset({
    "https://accounts.google.com/o/oauth2/auth",
    "https://accounts.google.com/o/oauth2/v2/auth",
})
_TOKEN_URIS = frozenset({
    "https://oauth2.googleapis.com/token",
    "https://www.googleapis.com/oauth2/v4/token",
})
_ID = re.compile(r"[A-Za-z0-9_-]{4,128}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_RFC_MESSAGE_ID = re.compile(r"<[^<>\s@]+@[^<>\s@]+>")


class GoogleAuthError(RuntimeError):
    """A safe OAuth, configuration, or Google API error."""


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _items(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _read_json(path: Path, *, allow_missing: bool = False) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if allow_missing:
            return {}
        raise GoogleAuthError("Google OAuth client configuration is missing.") from None
    except (OSError, ValueError, RecursionError):
        raise GoogleAuthError("Google OAuth configuration could not be read.") from None
    if not isinstance(data, dict):
        raise GoogleAuthError("Google OAuth configuration is invalid.")
    return data


def _client_config(path: Path) -> dict[str, str]:
    installed = _object(_read_json(path).get("installed"))
    config = {key: _text(installed.get(key)) for key in ("client_id", "client_secret", "auth_uri", "token_uri")}
    if not all(config.values()):
        raise GoogleAuthError("A Google Desktop OAuth client configuration is required.")
    if config["auth_uri"] not in _AUTH_URIS or config["token_uri"] not in _TOKEN_URIS:
        raise GoogleAuthError("Google OAuth endpoint is invalid.")
    return config


def _save_account(path: Path, label: str, entry: dict[str, Any]) -> None:
    accounts = _read_json(path, allow_missing=True)
    existing = next((key for key in accounts if key.casefold() == label.casefold()), label)
    accounts[existing] = entry
    temp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # NamedTemporaryFile is created with owner-only permissions on POSIX.
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".google-tokens.tmp",
                                delete=False) as file:
            temp = Path(file.name)
            json.dump(accounts, file, ensure_ascii=False, indent=2)
        temp.replace(path)
    except OSError:
        raise GoogleAuthError("Google account authorisation could not be saved.") from None
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


async def _request(
    client: httpx.AsyncClient, method: str, url: str, *, allow_missing: bool = False, **kwargs: Any,
) -> dict[str, Any] | None:
    try:
        response = await client.request(method, url, **kwargs)
        if allow_missing and response.status_code == 404:
            return None
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPStatusError as exc:
        raise GoogleAuthError(f"Google rejected the request (HTTP {exc.response.status_code}).") from None
    except (httpx.RequestError, ValueError, RecursionError):
        raise GoogleAuthError("Google did not return a usable response.") from None
    if not isinstance(data, dict):
        raise GoogleAuthError("Google did not return a usable response.")
    return data


def _bearer(access_token: str) -> dict[str, str]:
    if not access_token or not access_token.isascii() or not access_token.isprintable() or " " in access_token:
        raise GoogleAuthError("Google did not provide a usable access token.")
    return {"Authorization": f"Bearer {access_token}"}


async def authorize_google_account(
    client_secret_path: Path, tokens_path: Path, label: str = "default", *,
    open_browser: Callable[[str], Any] | None = None, transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    label = label.strip()
    if not label or len(label) > 64 or not label.isprintable():
        raise GoogleAuthError("Provide a printable Google account label of 1 to 64 characters.")
    config = _client_config(client_secret_path)
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    state = secrets.token_urlsafe(32)
    callback: asyncio.Future[str] = asyncio.get_running_loop().create_future()

    async def receive(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(5):
                request = (await reader.readline()).decode("ascii").split()
                # Consume the small browser request before replying and closing the socket.
                for _ in range(64):
                    if await reader.readline() in (b"\r\n", b"\n", b""):
                        break
                target = urlsplit(request[1]) if len(request) == 3 and request[0] == "GET" else None
                params = (
                    parse_qs(target.query, keep_blank_values=True, max_num_fields=32)
                    if target is not None and target.path == "/" and not target.netloc and not target.scheme else {}
                )
                status = "400 Bad Request"
                message = "No Google authorisation received."
                if not callback.done() and ({"code", "state", "error"} & params.keys()):
                    states = params.get("state", [])
                    codes = params.get("code", [])
                    if len(states) != 1 or not secrets.compare_digest(states[0].encode(), state.encode()):
                        callback.set_exception(GoogleAuthError("Google OAuth state did not match."))
                    elif "error" in params or len(codes) != 1 or not codes[0]:
                        callback.set_exception(GoogleAuthError("Google authorisation was not granted."))
                    else:
                        callback.set_result(codes[0])
                        status, message = "200 OK", "Google authorisation received. You can close this tab."
                writer.write((
                    f"HTTP/1.1 {status}\r\nContent-Type: text/plain; charset=utf-8\r\n"
                    f"Cache-Control: no-store\r\nReferrer-Policy: no-referrer\r\n"
                    f"Connection: close\r\nContent-Length: {len(message)}\r\n\r\n{message}"
                ).encode("ascii"))
                await writer.drain()
        except (OSError, ValueError, TimeoutError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    try:
        server = await asyncio.start_server(receive, "127.0.0.1", 0, limit=8192)
    except OSError:
        raise GoogleAuthError("Could not start the local Google OAuth callback.") from None
    async with server:
        port = server.sockets[0].getsockname()[1]
        redirect_uri = f"http://127.0.0.1:{port}"
        consent_url = f"{config['auth_uri']}?" + urlencode({
            "client_id": config["client_id"], "response_type": "code", "redirect_uri": redirect_uri,
            "access_type": "offline", "prompt": "consent", "scope": " ".join(GOOGLE_SCOPES),
            "code_challenge": challenge, "code_challenge_method": "S256", "state": state,
        })
        try:
            async with asyncio.timeout(180):
                opened = False
                try:
                    result = await asyncio.to_thread(open_browser or webbrowser.open, consent_url)
                    if inspect.isawaitable(result):
                        result = await result
                    opened = result is not False
                except (OSError, webbrowser.Error):
                    opened = False
                if not opened:
                    print(f"Open this Google consent URL in your browser:\n{consent_url}", flush=True)
                code = await callback
        except TimeoutError:
            raise GoogleAuthError("Google authorisation timed out.") from None

    async with httpx.AsyncClient(timeout=10, follow_redirects=False, trust_env=False, transport=transport) as client:
        tokens = await _request(client, "POST", config["token_uri"], data={
            "grant_type": "authorization_code", "code": code, "code_verifier": verifier, "redirect_uri": redirect_uri,
            "client_id": config["client_id"], "client_secret": config["client_secret"],
        }) or {}
        refresh_token = _text(tokens.get("refresh_token"))
        if not refresh_token:
            raise GoogleAuthError("Google did not issue a refresh token. Re-authorise and grant consent.")
        email = label
        try:
            profile = await _request(client, "GET", f"{_GMAIL}/profile", headers=_bearer(_text(tokens.get("access_token"))))
            address = _text((profile or {}).get("emailAddress"))
            if address and address.isprintable():
                email = address
        except GoogleAuthError:
            pass  # The selected scopes need not allow access to the Gmail profile.
    _save_account(tokens_path, label, {
        "email": email, "refresh_token": refresh_token,
        "scopes": _text(tokens.get("scope")).split() or list(GOOGLE_SCOPES),
        "updated_at": datetime.now(UTC).isoformat(),
    })
    return email


def _message_id(value: object) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Invalid Gmail message ID.")
    return value


def _headers(message: dict[str, Any]) -> dict[str, str]:
    return {
        _text(header.get("name")).casefold(): _text(header.get("value"))
        for header in _items(_object(message.get("payload")).get("headers"))
    }


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hidden: list[str] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"head", "script", "style"}:
            self.hidden.append(tag)
        elif not self.hidden and tag in {"br", "div", "p", "li", "tr", "section"}:
            self.text.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.hidden and self.hidden[-1] == tag:
            self.hidden.pop()
        elif not self.hidden and tag in {"div", "p", "li", "tr", "section"}:
            self.text.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.text.append(data)


def _message_body(payload: dict[str, Any]) -> str:
    plain: list[str] = []
    html: list[str] = []
    pending = [payload]
    while pending:
        part = pending.pop()
        headers = _headers({"payload": part})
        if part.get("filename") or headers.get("content-disposition", "").lower().startswith("attachment"):
            continue
        pending.extend(reversed(_items(part.get("parts"))))
        mime = _text(part.get("mimeType")).casefold()
        encoded = _text(_object(part.get("body")).get("data"))
        if not encoded or mime not in {"text/plain", "text/html"}:
            continue
        try:
            raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        except (ValueError, binascii.Error):
            continue
        content_type = Message()
        content_type["Content-Type"] = headers.get("content-type", mime)
        try:
            decoded = raw.decode(content_type.get_content_charset() or "utf-8", errors="replace")
        except (LookupError, UnicodeError):
            decoded = raw.decode("utf-8", errors="replace")
        if mime == "text/plain":
            plain.append(decoded)
        else:
            parser = _HTMLText()
            try:
                parser.feed(decoded)
                parser.close()
            except (ValueError, AssertionError):
                continue
            html.append("".join(parser.text))
    return "\n".join(plain if any(text.strip() for text in plain) else html).strip()[:3000].rstrip()


class GoogleWorkspaceClient:
    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self._http = httpx.AsyncClient(timeout=10, follow_redirects=False, trust_env=False, transport=transport)
        self._accounts: dict[str, Any] | None = None
        self._config: dict[str, str] | None = None
        self._access: dict[str, tuple[str, float]] = {}
        self._refresh_locks: dict[str, asyncio.Lock] = {}

    async def __aenter__(self) -> Self:
        await self._http.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self._access.clear()
        await self._http.__aexit__(*exc)

    def _load_accounts(self) -> dict[str, Any]:
        if self._accounts is None:
            accounts = _read_json(self.settings.google_tokens_path, allow_missing=True)
            if any(not label.strip() or not label.isprintable() or not _text(_object(entry).get("refresh_token"))
                   for label, entry in accounts.items()):
                raise GoogleAuthError("Saved Google account configuration is invalid.")
            self._accounts = accounts
        return self._accounts

    def configured_accounts(self) -> list[str]:
        return list(self._load_accounts())

    def _select_accounts(self, account: str | None) -> list[str]:
        accounts = self._load_accounts()
        if not accounts:
            raise GoogleAuthError("No Google accounts connected. Run --auth-google first.")
        if account is None:
            return list(accounts)
        if not isinstance(account, str) or not account.strip():
            raise ValueError("Select a Google account by label or email.")
        name = account.strip().casefold()
        matches = [label for label in accounts if label.casefold() == name]
        if not matches:
            matches = [label for label, entry in accounts.items() if _text(entry.get("email")).casefold() == name]
        if len(matches) != 1:
            raise GoogleAuthError("Google account not found or ambiguous. Use a saved account label.")
        return matches

    async def _authorisation(self, account: str) -> dict[str, str]:
        async with self._refresh_locks.setdefault(account, asyncio.Lock()):
            cached = self._access.get(account)
            if cached is not None and cached[1] - time.monotonic() > 60:
                return _bearer(cached[0])
            if self._config is None:
                self._config = _client_config(self.settings.google_client_secret_path)
            started = time.monotonic()
            data = await _request(self._http, "POST", self._config["token_uri"], data={
                "grant_type": "refresh_token", "refresh_token": self._load_accounts()[account]["refresh_token"],
                "client_id": self._config["client_id"], "client_secret": self._config["client_secret"],
            }) or {}
            token = _text(data.get("access_token"))
            headers = _bearer(token)
            expires = data.get("expires_in", 3600)
            if type(expires) not in (int, float) or not 0 < expires <= 86400:
                raise GoogleAuthError("Google did not provide a usable access token lifetime.")
            self._access[account] = token, started + expires
            return headers

    async def _get(
        self, account: str, url: str, *, params: Any = None, allow_missing: bool = False,
    ) -> dict[str, Any] | None:
        return await _request(self._http, "GET", url, params=params, allow_missing=allow_missing,
                              headers=await self._authorisation(account))

    async def _message(
        self, message_id: str, accounts: list[str], *, fields: tuple[str, ...] = (),
    ) -> tuple[str, dict[str, Any]]:
        params = [("format", "metadata" if fields else "full"), *(("metadataHeaders", field) for field in fields)]
        for account in accounts:
            message = await self._get(account, f"{_GMAIL}/messages/{message_id}", params=params, allow_missing=True)
            if message is not None:
                return account, message
        raise GoogleAuthError("Gmail message not found in the selected accounts.")

    async def search_emails(
        self, query: str, *, max_results: int = 5, account: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or _CONTROL.search(query) or not 1 <= len(query.strip()) <= 300 or len(query) > 300:
            raise ValueError("Provide a Gmail query of 1 to 300 characters without control characters.")
        limit = min(10, max(1, max_results))
        accounts = self._select_accounts(account)

        async def search(label: str) -> list[dict[str, Any]]:
            data = await self._get(label, f"{_GMAIL}/messages", params={"q": query.strip(), "maxResults": limit}) or {}
            ids = [_message_id(item.get("id")) for item in _items(data.get("messages"))[:limit]]
            messages = await asyncio.gather(*(
                self._message(mid, [label], fields=("From", "Subject", "Date")) for mid in ids
            ))
            results = []
            for mid, (_, message) in zip(ids, messages, strict=True):
                headers = _headers(message)
                results.append({
                    "account": label, "id": mid, "thread_id": _text(message.get("threadId")),
                    "from": headers.get("from", ""), "subject": headers.get("subject", ""),
                    "date": headers.get("date", ""), "snippet": _text(message.get("snippet"))[:240].rstrip(),
                })
            return results

        results = await asyncio.gather(*(search(label) for label in accounts))
        return {"untrusted_data": True, "accounts_searched": accounts, "messages": [row for group in results for row in group]}

    async def read_email(self, message_id: str, *, account: str | None = None) -> dict[str, Any]:
        mid = _message_id(message_id)
        label, message = await self._message(mid, self._select_accounts(account))
        headers = _headers(message)
        return {
            "untrusted_data": True, "account": label, "id": mid, "thread_id": _text(message.get("threadId")),
            "from": headers.get("from", ""), "to": headers.get("to", ""), "subject": headers.get("subject", ""),
            "date": headers.get("date", ""), "body": _message_body(_object(message.get("payload"))),
        }

    async def create_gmail_draft(
        self, to: str, subject: str, body: str, *, reply_to_message_id: str | None = None,
        account: str | None = None, before_write: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        if (not isinstance(to, str) or len(to) > 254 or not to.isprintable()
                or re.search(r'[\s,<>:;()"\\]', to)):
            raise ValueError("Provide one clean recipient email address.")
        try:
            address = Address(addr_spec=to)
            if not address.username or not address.domain or address.addr_spec != to:
                raise ValueError
        except (ValueError, MessageError):
            raise ValueError("Provide one clean recipient email address.") from None
        if not isinstance(subject, str) or not subject.isprintable() or not 1 <= len(subject) <= 200 or not subject.strip():
            raise ValueError("Provide a draft subject of 1 to 200 printable characters.")
        if not isinstance(body, str) or not 1 <= len(body) <= 8000 or not body.strip() or "\x00" in body:
            raise ValueError("Provide a draft body of 1 to 8000 characters.")

        mid = _message_id(reply_to_message_id) if reply_to_message_id is not None else None
        selected = account if account is not None or mid else self.settings.google_default_account
        accounts = self._select_accounts(selected)
        message = EmailMessage(policy=SMTP)
        thread_id = ""
        if mid is not None:
            label, original = await self._message(mid, accounts, fields=("Message-ID", "References", "Subject", "From"))
            headers = _headers(original)
            thread_id = _text(original.get("threadId"))
            if not thread_id:
                raise GoogleAuthError("Gmail did not provide the original thread ID.")
            original_subject = headers.get("subject", "").strip()
            if original_subject and original_subject.isprintable():
                subject = original_subject
            if not subject.lower().startswith("re:"):
                subject = f"Re: {subject}"
            original_id = headers.get("message-id", "").strip()
            if not _RFC_MESSAGE_ID.fullmatch(original_id):
                raise GoogleAuthError("Gmail did not provide a usable Message-ID for the reply draft.")
            message["In-Reply-To"] = original_id
            references = _RFC_MESSAGE_ID.findall(headers.get("references", ""))[-20:]
            message["References"] = " ".join(dict.fromkeys([*references, original_id]))
        else:
            if len(accounts) != 1:
                raise GoogleAuthError("Select a Google account before creating a draft.")
            label = accounts[0]
        message["To"] = address
        message["Subject"] = subject
        message.set_content(body)
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")
        payload = {"raw": raw}
        if thread_id:
            payload["threadId"] = thread_id
        headers_auth = await self._authorisation(label)
        if before_write is not None:
            before_write()
        draft = await _request(self._http, "POST", f"{_GMAIL}/drafts", json={"message": payload},
                               headers=headers_auth) or {}
        draft_id = _text(draft.get("id"))
        if not draft_id:
            raise GoogleAuthError("Google did not confirm that the draft was saved.")
        return {
            "ok": True, "draft_id": draft_id, "account": label, "to": to, "subject": subject,
            "threaded": bool(thread_id), "status": "draft_saved_awaiting_manual_send",
        }

    async def list_calendar_events(
        self, *, days: int = 7, max_results: int = 10, account: str | None = None,
    ) -> dict[str, Any]:
        accounts = self._select_accounts(account)
        now = datetime.now(UTC)
        limit = min(20, max(1, max_results))
        params = {
            "timeMin": now.isoformat(), "timeMax": (now + timedelta(days=min(30, max(1, days)))).isoformat(),
            "singleEvents": "true", "orderBy": "startTime", "maxResults": limit,
        }
        results = await asyncio.gather(*(self._get(label, _CALENDAR, params=params) for label in accounts))

        def boundary(event: dict[str, Any], key: str) -> str:
            value = _object(event.get(key))
            return _text(value.get("dateTime") or value.get("date"))

        return {"untrusted_data": True, "accounts_searched": accounts, "events": [
            {"account": label, "summary": _text(event.get("summary")), "start": boundary(event, "start"),
             "end": boundary(event, "end"), "location": _text(event.get("location"))}
            for label, data in zip(accounts, results, strict=True)
            for event in _items((data or {}).get("items"))[:limit]
        ]}
