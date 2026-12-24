"""Curated, read-only RSS/Atom newsfeed fetcher (cybersecurity, UK, and tech)."""

from __future__ import annotations

import asyncio
import html
import logging
import re
import xml.etree.ElementTree as ET
from xml.parsers import expat
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from .reminders import printable_text

log = logging.getLogger(__name__)

FeedTopic = Literal["cybersecurity", "uk_news", "tech"]

MAX_FEED_BYTES = 512 * 1024
MAX_HEADLINES_OUTPUT_CHARS = 6_000
MAX_FEEDS_PER_CALL = 4
DEFAULT_FEED_TIMEOUT_S = 8.0
_HTML_TAG = re.compile(r"<[^<>]*>")
_WHITESPACE = re.compile(r"\s+")
_ATOM_NS = "{http://www.w3.org/2005/Atom}"


@dataclass(frozen=True, slots=True)
class NewsFeedSpec:
    name: str
    title: str
    topic: FeedTopic
    url: str


DEFAULT_NEWS_FEEDS: dict[str, NewsFeedSpec] = {
    "bleeping_computer": NewsFeedSpec(
        "bleeping_computer", "BleepingComputer", "cybersecurity", "https://www.bleepingcomputer.com/feed/",
    ),
    "the_hacker_news": NewsFeedSpec(
        "the_hacker_news", "The Hacker News", "cybersecurity", "https://feeds.feedburner.com/TheHackersNews",
    ),
    "bbc_uk": NewsFeedSpec(
        "bbc_uk", "BBC News UK", "uk_news", "https://feeds.bbci.co.uk/news/uk/rss.xml",
    ),
    "bbc_tech": NewsFeedSpec(
        "bbc_tech", "BBC Technology", "tech", "https://feeds.bbci.co.uk/news/technology/rss.xml",
    ),
}

_FEED_ALIASES: dict[str, str] = {
    "hacker_news": "the_hacker_news",
    "thehackernews": "the_hacker_news",
    "thn": "the_hacker_news",
    "bleepingcomputer": "bleeping_computer",
    "bleeping": "bleeping_computer",
    "bbc": "bbc_uk",
}


def _clean_feed_text(raw: str | None, limit: int) -> str:
    if not raw:
        return ""
    bounded = raw[:max(limit * 8, 2048)]
    unescaped = html.unescape(bounded)
    stripped = _HTML_TAG.sub(" ", unescaped)
    collapsed = _WHITESPACE.sub(" ", stripped).strip()
    return printable_text(collapsed, limit)


def _reject_dtd_or_entity(*_args: object) -> None:
    raise ValueError("Feed XML contains disallowed DTD/entity declarations.")


def _parse_feed_xml(raw: bytes, *, limit: int) -> list[dict[str, str]]:
    """Safely parse RSS 2.0 or Atom XML without DTDs or external entities."""
    upper_sample = raw[:4096].upper()
    if b"<!DOCTYPE" in upper_sample or b"<!ENTITY" in upper_sample:
        raise ValueError("Feed XML contains disallowed DTD/entity declarations.")
    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = _reject_dtd_or_entity
    parser.EntityDeclHandler = _reject_dtd_or_entity
    parser.UnparsedEntityDeclHandler = _reject_dtd_or_entity
    parser.NotationDeclHandler = _reject_dtd_or_entity
    try:
        parser.Parse(raw, True)
    except expat.ExpatError as exc:
        raise ValueError("Malformed feed XML.") from exc
    root = ET.fromstring(raw)
    items: list[dict[str, str]] = []
    rss_items = root.findall(".//item")
    if rss_items:
        for item in rss_items[:limit]:
            title = _clean_feed_text(item.findtext("title"), 160)
            if not title:
                continue
            pub = _clean_feed_text(item.findtext("pubDate"), 40)
            summary = _clean_feed_text(item.findtext("description"), 220)
            entry = {"title": title}
            if pub:
                entry["published"] = pub
            if summary and summary.casefold() != title.casefold():
                entry["summary"] = summary
            items.append(entry)
        return items
    for atom_entry in root.findall(f".//{_ATOM_NS}entry")[:limit]:
        title = _clean_feed_text(atom_entry.findtext(f"{_ATOM_NS}title"), 160)
        if not title:
            continue
        pub = _clean_feed_text(
            atom_entry.findtext(f"{_ATOM_NS}updated") or atom_entry.findtext(f"{_ATOM_NS}published"), 40,
        )
        summary = _clean_feed_text(
            atom_entry.findtext(f"{_ATOM_NS}summary") or atom_entry.findtext(f"{_ATOM_NS}content"), 220,
        )
        entry = {"title": title}
        if pub:
            entry["published"] = pub
        if summary and summary.casefold() != title.casefold():
            entry["summary"] = summary
        items.append(entry)
    return items


class NewsFeedClient:
    """Fetches headlines strictly from the static curated HTTPS RSS/Atom allowlist."""

    def __init__(
        self,
        feeds: dict[str, NewsFeedSpec] | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = DEFAULT_FEED_TIMEOUT_S,
    ):
        self.feeds = dict(DEFAULT_NEWS_FEEDS if feeds is None else feeds)
        for spec in self.feeds.values():
            if not spec.url.startswith("https://"):
                raise ValueError(f"News feed URL for {spec.name!r} must use https://.")
        self._timeout_s = timeout_s
        self._http = httpx.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            transport=transport,
            headers={
                "User-Agent": "FrontierVoiceAssistant/1.0",
                "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml",
                "Accept-Encoding": "identity",
            },
        )

    async def __aenter__(self) -> NewsFeedClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    def list_feeds(self) -> dict[str, Any]:
        return {
            "ok": True,
            "feeds": [
                {"name": spec.name, "title": spec.title, "topic": spec.topic}
                for spec in self.feeds.values()
            ],
        }

    async def _fetch_one(
        self, spec: NewsFeedSpec, *, limit: int, before_call: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if before_call is not None and not before_call():
            return {"feed": spec.name, "title": spec.title, "ok": False, "error": "Cancelled."}
        buf = bytearray()
        try:
            async with asyncio.timeout(self._timeout_s):
                async with self._http.stream("GET", spec.url) as response:
                    encoding = response.headers.get("content-encoding", "").strip().lower()
                    if encoding and encoding != "identity":
                        raise ValueError("Unexpected compressed feed response.")
                    response.raise_for_status()
                    async for chunk in response.aiter_bytes():
                        if before_call is not None and not before_call():
                            return {"feed": spec.name, "title": spec.title, "ok": False, "error": "Cancelled."}
                        if len(buf) + len(chunk) > MAX_FEED_BYTES:
                            raise ValueError("Feed response exceeds size limit.")
                        buf.extend(chunk)
            items = _parse_feed_xml(bytes(buf), limit=limit)
            return {"feed": spec.name, "title": spec.title, "topic": spec.topic, "ok": True, "items": items}
        except Exception as exc:
            log.warning("News feed fetch failed for %s (%s).", spec.name, type(exc).__name__)
            return {"feed": spec.name, "title": spec.title, "ok": False, "error": "Feed unavailable."}

    async def fetch_headlines(
        self,
        *,
        feeds: list[str] | None = None,
        topic: str | None = None,
        limit: int = 5,
        before_call: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        safe_limit = max(1, min(int(limit) if isinstance(limit, int) and not isinstance(limit, bool) else 5, 10))
        selected: list[NewsFeedSpec] = []
        if feeds:
            for raw in feeds:
                if not isinstance(raw, str):
                    continue
                key = raw.strip().lower().replace("-", "_").replace(" ", "_")
                key = _FEED_ALIASES.get(key, key)
                if key in self.feeds and self.feeds[key] not in selected:
                    selected.append(self.feeds[key])
        elif topic and isinstance(topic, str):
            norm_topic = topic.strip().lower().replace("-", "_").replace(" ", "_")
            if norm_topic in {"cyber", "security", "cyber_security", "infosec"}:
                norm_topic = "cybersecurity"
            elif norm_topic in {"uk", "news", "general"}:
                norm_topic = "uk_news"
            selected = [spec for spec in self.feeds.values() if spec.topic == norm_topic]
        if not selected:
            # Default balanced selection when caller gives no valid feed/topic filter.
            selected = [self.feeds[name] for name in ("bleeping_computer", "the_hacker_news", "bbc_uk") if name in self.feeds]
            if not selected:
                selected = list(self.feeds.values())
        selected = selected[:MAX_FEEDS_PER_CALL]

        results = await asyncio.gather(
            *(self._fetch_one(spec, limit=safe_limit, before_call=before_call) for spec in selected),
            return_exceptions=True,
        )
        lines: list[str] = []
        succeeded: list[str] = []
        for outcome in results:
            if isinstance(outcome, asyncio.CancelledError):
                raise outcome
            if isinstance(outcome, BaseException) or not outcome.get("ok"):
                continue
            succeeded.append(str(outcome["feed"]))
            lines.append(f"[{outcome['title']}]")
            for item in outcome.get("items", ()):
                pub = f" ({item['published']})" if item.get("published") else ""
                summary = f" — {item['summary']}" if item.get("summary") else ""
                lines.append(f"- {item['title']}{pub}{summary}")
        if not succeeded:
            return {"ok": False, "error": "Requested newsfeeds are currently unavailable."}
        content = "\n".join(lines)
        if len(content) > MAX_HEADLINES_OUTPUT_CHARS:
            content = content[:MAX_HEADLINES_OUTPUT_CHARS].rstrip() + "\n...[truncated]"
        return {
            "ok": True,
            "untrusted_data": True,
            "feeds": succeeded,
            "content": content,
        }
