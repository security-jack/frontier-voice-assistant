"""Deterministic tests for newsfeeds, HA history timestamps, web/news routing and active delivery."""

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from google.genai import types
from pydantic import ValidationError

from ha_voice import hub_server
from ha_voice.config import Settings
from ha_voice.ha_client import HomeAssistantClient
from ha_voice.hub_server import VoiceHubServer, _Satellite
from ha_voice.mcp_bridge import McpServerConfig, McpToolInfo
from ha_voice.mcp_router import (
    MAX_DIAG_WORKER_STEPS,
    McpLookupRouter,
    _HA_DIAG_SYSTEM_INSTRUCTION,
)
from ha_voice.news_feeds import (
    DEFAULT_NEWS_FEEDS,
    MAX_FEED_BYTES,
    MAX_HEADLINES_OUTPUT_CHARS,
    NewsFeedClient,
    NewsFeedSpec,
    _parse_feed_xml,
)
from ha_voice.reminders import ReminderInfo
from ha_voice.satellite_protocol import (
    AUDIO_ANNOUNCEMENT,
    decode_control,
    encode_control,
    unpack_audio,
)
from ha_voice.timers import TimerInfo
from ha_voice.usage import MODEL_PRICING, UsageLedger
from ha_voice.voice_id import VoiceVerdict

ROLES = {"alex": "admin", "sam": "household"}
DECISION_MODEL = "gemini-decision-2"
FAST_MODEL = "gemini-3.5-flash-lite"
DEEP_MODEL = "gemini-4-helium"
SERVICE_URL = "https://feeds.example.test/rss.xml"


def _settings(tmp_path: Path, **overrides) -> Settings:
    base = {
        "ha_dry_run": True,
        "alarm_guard_enabled": False,
        "voice_id_enabled": False,
        "house_config_path": tmp_path / "house_config.json",
        "reminders_path": tmp_path / "reminders.json",
        "mcp_servers_path": tmp_path / "mcp_servers.json",
        "debug_log_path": tmp_path / "debug.jsonl",
        "google_client_secret_path": tmp_path / "google_secret.json",
        "google_tokens_path": tmp_path / "google_tokens.json",
        "usage_ledger_path": tmp_path / "usage.json",
        "satellites_path": tmp_path / "satellites.json",
        "esphome_satellites_path": tmp_path / "esphome_satellites.json",
        "hub_tls_cert_path": tmp_path / "tls" / "hub_server.crt",
        "hub_tls_key_path": tmp_path / "tls" / "hub_server.key",
        "hub_ca_cert_path": tmp_path / "tls" / "hub_ca.crt",
        "satellite_ca_cert_path": tmp_path / "tls" / "hub_ca.crt",
        "ota_dir": tmp_path / "ota",
        "ota_private_key_dir": tmp_path / "ota_keys",
        "ota_public_key_path": tmp_path / "ota" / "ota_signing.pub",
        "ota_root": tmp_path / "ota_slots",
        "voiceprints_path": tmp_path / "voiceprints.json",
        "voice_id_model_path": tmp_path / "model.onnx",
        "data_dir": tmp_path,
    }
    base.update(overrides)
    return Settings(**base)


def _write_house_config(path: Path, *, timezone: str = "Europe/London") -> Path:
    path.write_text(json.dumps({"timezone": timezone}), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# NewsFeedClient
# ---------------------------------------------------------------------------


_RSS_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel><title>Test Feed</title>
<item>
  <title>&lt;b&gt;Big &amp; Bold&lt;/b&gt; News</title>
  <pubDate>Mon, 01 Jan 2026 10:00:00 GMT</pubDate>
  <description>&lt;b&gt;Big &amp; Bold&lt;/b&gt; News</description>
</item>
<item>
  <title>Second Story</title>
  <description><![CDATA[<p>Summary &amp; more</p>]]></description>
</item>
<item><title>   </title><description>Skip me</description></item>
</channel></rss>"""

_ATOM_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Atom Feed</title>
<entry>
  <title>&lt;i&gt;Atom &amp; HTML&lt;/i&gt; Title</title>
  <updated>2026-01-02T10:00:00Z</updated>
  <summary>&lt;i&gt;Atom &amp; HTML&lt;/i&gt; Title</summary>
</entry>
<entry>
  <title>Atom Second</title>
  <published>2026-01-02T11:00:00Z</published>
  <summary><![CDATA[<b>Summary <em>with</em> tags &amp; entities</b>]]></summary>
</entry>
<entry>
  <title>Atom Content</title>
  <content type="html">&lt;p&gt;Content text&lt;/p&gt;</content>
</entry>
<entry><title>   </title></entry>
</feed>"""

_MINIMAL_RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>Minimal</title>
<item><title>Headline</title><pubDate>2026-01-01</pubDate></item></channel></rss>"""


def _rss_with_items(count: int, *, suffix: str = "") -> bytes:
    items = "".join(
        f"<item><title>Item {index}{suffix}</title></item>" for index in range(count)
    )
    return f'<?xml version="1.0"?><rss version="2.0"><channel>{items}</channel></rss>'.encode()


def _single_feed_client(handler, *, name="test_feed", title="Test Feed", topic="tech"):
    feeds = {name: NewsFeedSpec(name, title, topic, SERVICE_URL)}
    return NewsFeedClient(feeds=feeds, transport=httpx.MockTransport(handler))


def test_default_news_feeds_are_curated_allowlist_without_krebs_or_ycombinator():
    assert set(DEFAULT_NEWS_FEEDS) == {
        "bleeping_computer", "the_hacker_news", "bbc_uk", "bbc_tech",
    }
    assert "krebs_on_security" not in DEFAULT_NEWS_FEEDS
    assert all("ycombinator" not in spec.url.casefold() for spec in DEFAULT_NEWS_FEEDS.values())
    assert all("krebs" not in name.casefold() and "krebs" not in spec.url.casefold()
               for name, spec in DEFAULT_NEWS_FEEDS.items())
    assert {spec.topic for spec in DEFAULT_NEWS_FEEDS.values()} == {
        "cybersecurity", "uk_news", "tech",
    }
    assert all(spec.url.startswith("https://") for spec in DEFAULT_NEWS_FEEDS.values())


async def test_list_feeds_returns_structured_metadata():
    async with NewsFeedClient() as client:
        result = client.list_feeds()
    assert result == {
        "ok": True,
        "feeds": [
            {"name": spec.name, "title": spec.title, "topic": spec.topic}
            for spec in DEFAULT_NEWS_FEEDS.values()
        ],
    }
    assert all(set(item) == {"name", "title", "topic"} for item in result["feeds"])


async def test_rss_2_parsing_html_stripping_entity_unescaping_and_summary_dedup():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, content=_RSS_XML, headers={"Content-Type": "application/rss+xml"})

    async with _single_feed_client(handler) as client:
        result = await client.fetch_headlines(feeds=["test_feed"], limit=10)
    assert result == {
        "ok": True,
        "untrusted_data": True,
        "feeds": ["test_feed"],
        "content": (
            "[Test Feed]\n"
            "- Big & Bold News (Mon, 01 Jan 2026 10:00:00 GMT)\n"
            "- Second Story — Summary & more"
        ),
    }
    assert len(requests) == 1
    assert str(requests[0].url) == SERVICE_URL
    assert requests[0].headers["accept-encoding"] == "identity"


async def test_atom_parsing_supports_updated_published_summary_content_and_dedup():
    def handler(request):
        return httpx.Response(200, content=_ATOM_XML, headers={"Content-Type": "application/atom+xml"})

    async with _single_feed_client(handler, name="atom_feed", title="Atom Feed") as client:
        result = await client.fetch_headlines(feeds=["atom_feed"], limit=10)
    assert result["ok"] is True
    content = result["content"]
    assert "[Atom Feed]" in content
    assert "- Atom & HTML Title (2026-01-02T10:00:00Z)" in content
    assert content.count("Atom & HTML Title") == 1  # Identical summary omitted.
    assert "- Atom Second (2026-01-02T11:00:00Z) — Summary with tags & entities" in content
    assert "- Atom Content — Content text" in content
    assert "Skip" not in content and "   " not in content


@pytest.mark.parametrize(("limit", "expected_count"), [
    (0, 1),
    (-5, 1),
    (3, 3),
    (99, 10),
    (True, 5),
])
async def test_fetch_headlines_clamps_limit(limit, expected_count):
    def handler(request):
        return httpx.Response(200, content=_rss_with_items(12))

    async with _single_feed_client(handler) as client:
        result = await client.fetch_headlines(feeds=["test_feed"], limit=limit)
    assert result["ok"] is True
    headlines = [line for line in result["content"].splitlines() if line.startswith("- ")]
    assert len(headlines) == expected_count


@pytest.mark.parametrize("payload", [
    b'<!DOCTYPE rss [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><rss><channel/></rss>',
    b'<?xml version="1.0"?><!DOCTYPE foo><rss><channel/></rss>',
    b'<!ENTITY xxe "boom"><rss><channel/></rss>',
])
def test_parse_feed_xml_explicitly_rejects_dtd_and_entity_declarations(payload):
    with pytest.raises(ValueError, match="disallowed DTD/entity"):
        _parse_feed_xml(payload, limit=5)


async def test_fetch_rejects_dtd_and_entity_payloads(caplog):
    def handler(request):
        return httpx.Response(
            200, content=b'<!DOCTYPE rss [<!ENTITY xxe "boom">]><rss><channel/></rss>',
        )

    async with _single_feed_client(handler) as client:
        result = await client.fetch_headlines(feeds=["test_feed"])
    assert result == {
        "ok": False, "error": "Requested newsfeeds are currently unavailable.",
    }
    assert "News feed fetch failed for test_feed (ValueError)." in caplog.text


async def test_fetch_rejects_response_exceeding_max_feed_bytes():
    def handler(request):
        return httpx.Response(200, content=b"x" * (MAX_FEED_BYTES + 10))

    async with _single_feed_client(handler) as client:
        result = await client.fetch_headlines(feeds=["test_feed"])
    assert result == {
        "ok": False, "error": "Requested newsfeeds are currently unavailable.",
    }


@pytest.mark.parametrize("encoding", ["gzip", "br"])
async def test_fetch_rejects_unexpected_compressed_content_encoding(encoding):
    def handler(request):
        return httpx.Response(
            200, content=_MINIMAL_RSS, headers={"Content-Encoding": encoding},
        )

    async with _single_feed_client(handler) as client:
        result = await client.fetch_headlines(feeds=["test_feed"])
    assert result == {
        "ok": False, "error": "Requested newsfeeds are currently unavailable.",
    }


async def test_fetch_fails_closed_on_redirect_without_following_location():
    requests = []

    def handler(request):
        requests.append(str(request.url))
        if str(request.url) == SERVICE_URL:
            return httpx.Response(
                302, headers={"Location": "https://redirect.example.test/elsewhere"},
            )
        raise AssertionError("redirect target must not be fetched")

    async with _single_feed_client(handler) as client:
        result = await client.fetch_headlines(feeds=["test_feed"])
    assert result == {
        "ok": False, "error": "Requested newsfeeds are currently unavailable.",
    }
    assert requests == [SERVICE_URL]


async def test_unknown_feed_names_fall_back_without_fetching_arbitrary_urls():
    requested = []

    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(200, content=_MINIMAL_RSS)

    async with NewsFeedClient(transport=httpx.MockTransport(handler)) as client:
        result = await client.fetch_headlines(
            feeds=["unknown_feed", "https://evil.example.test/feed", "not a feed"],
        )
    assert result["ok"] is True
    assert result["feeds"] == ["bleeping_computer", "the_hacker_news", "bbc_uk"]
    assert requested == [
        DEFAULT_NEWS_FEEDS["bleeping_computer"].url,
        DEFAULT_NEWS_FEEDS["the_hacker_news"].url,
        DEFAULT_NEWS_FEEDS["bbc_uk"].url,
    ]
    assert "evil.example.test" not in requested


@pytest.mark.parametrize(("raw_name", "expected"), [
    ("hacker_news", "the_hacker_news"),
    ("thn", "the_hacker_news"),
    ("thehackernews", "the_hacker_news"),
    ("bleepingcomputer", "bleeping_computer"),
    (" Bleeping ", "bleeping_computer"),
])
async def test_feed_aliases_resolve_to_curated_names(raw_name, expected):
    requested = []

    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(200, content=_MINIMAL_RSS)

    async with NewsFeedClient(transport=httpx.MockTransport(handler)) as client:
        result = await client.fetch_headlines(feeds=[raw_name], limit=1)
    assert result["ok"] is True
    assert result["feeds"] == [expected]
    assert requested == [DEFAULT_NEWS_FEEDS[expected].url]


async def test_alias_duplicates_are_deduplicated_in_one_fetch():
    requested = []

    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(200, content=_MINIMAL_RSS)

    async with NewsFeedClient(transport=httpx.MockTransport(handler)) as client:
        result = await client.fetch_headlines(
            feeds=["hacker_news", "thn", "bleepingcomputer"], limit=1,
        )
    assert result["feeds"] == ["the_hacker_news", "bleeping_computer"]
    assert requested == [
        DEFAULT_NEWS_FEEDS["the_hacker_news"].url,
        DEFAULT_NEWS_FEEDS["bleeping_computer"].url,
    ]


@pytest.mark.parametrize(("topic", "expected_feeds"), [
    ("cybersecurity", {"bleeping_computer", "the_hacker_news"}),
    ("cyber", {"bleeping_computer", "the_hacker_news"}),
    ("uk_news", {"bbc_uk"}),
    ("uk", {"bbc_uk"}),
    ("tech", {"bbc_tech"}),
])
async def test_topic_filter_selects_matching_feeds(topic, expected_feeds):
    requested = []

    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(200, content=_MINIMAL_RSS)

    async with NewsFeedClient(transport=httpx.MockTransport(handler)) as client:
        result = await client.fetch_headlines(topic=topic, limit=1)
    assert result["ok"] is True
    assert set(result["feeds"]) == expected_feeds
    assert set(requested) == {DEFAULT_NEWS_FEEDS[name].url for name in expected_feeds}


async def test_before_call_false_cancels_all_fetches_without_http():
    def handler(request):
        raise AssertionError("HTTP must not be called when cancelled")

    async with _single_feed_client(handler) as client:
        result = await client.fetch_headlines(
            feeds=["test_feed"], before_call=lambda: False,
        )
    assert result == {
        "ok": False, "error": "Requested newsfeeds are currently unavailable.",
    }


async def test_news_output_is_bounded_and_reports_successful_feeds():
    def handler(request):
        return httpx.Response(200, content=_rss_with_items(10, suffix=" " + "x" * 150))

    feeds = {
        f"feed_{index}": NewsFeedSpec(
            f"feed_{index}", f"Feed {index}", "tech", SERVICE_URL,
        )
        for index in range(4)
    }
    async with NewsFeedClient(feeds=feeds, transport=httpx.MockTransport(handler)) as client:
        result = await client.fetch_headlines(feeds=list(feeds), limit=10)
    assert result["ok"] is True
    assert len(result["content"]) <= MAX_HEADLINES_OUTPUT_CHARS + len("\n...[truncated]")
    assert result["content"].endswith("\n...[truncated]")
    assert result["feeds"] == list(feeds)


# ---------------------------------------------------------------------------
# HomeAssistantClient.get_state timestamps
# ---------------------------------------------------------------------------


async def test_get_state_formats_timestamps_in_house_config_timezone(tmp_path):
    house_path = _write_house_config(tmp_path / "house_config.json", timezone="Europe/London")
    settings = _settings(
        tmp_path, house_config_path=house_path, ha_url="http://ha.test",
        ha_token="synthetic-ha-token", ha_dry_run=False,
    )
    payload = {
        "state": "playing",
        "attributes": {"volume_level": 0.5},
        "last_changed": "2026-01-15T12:00:00+00:00",
        "last_updated": "2026-07-01T12:00:00+00:00",
    }

    def handler(request):
        return httpx.Response(200, json=payload)

    async with HomeAssistantClient(settings, transport=httpx.MockTransport(handler)) as ha:
        result = await ha.get_state("media_player.living_room")
    assert result["state"] == "playing"
    assert result["last_changed"] == "2026-01-15 12:00:00 GMT"
    assert result["last_updated"] == "2026-07-01 13:00:00 BST"
    assert result["attributes"] == {"volume_level": 0.5}


@pytest.mark.parametrize(("timestamps", "expected"), [
    ({}, {}),
    ({"last_changed": None, "last_updated": 123}, {}),
    ({"last_changed": "not-a-date", "last_updated": "x" * 65}, {}),
    ({"last_changed": "   ", "last_updated": []}, {}),
    ({"last_changed": True, "last_updated": {}}, {}),
    (
        {"last_changed": "2026-01-15T12:00:00+00:00", "last_updated": "bad"},
        {"last_changed": "2026-01-15 12:00:00 GMT"},
    ),
])
async def test_get_state_omits_missing_or_malformed_timestamps_safely(
    tmp_path, timestamps, expected,
):
    house_path = _write_house_config(tmp_path / "house_config.json", timezone="Europe/London")
    settings = _settings(
        tmp_path, house_config_path=house_path, ha_url="http://ha.test",
        ha_token="synthetic-ha-token", ha_dry_run=False,
    )
    payload = {"state": "on", "attributes": {}, **timestamps}

    def handler(request):
        return httpx.Response(200, json=payload)

    async with HomeAssistantClient(settings, transport=httpx.MockTransport(handler)) as ha:
        result = await ha.get_state("media_player.living_room")
    assert result["state"] == "on"
    if "last_changed" in expected:
        assert result["last_changed"] == expected["last_changed"]
    else:
        assert "last_changed" not in result
    if "last_updated" in expected:
        assert result["last_updated"] == expected["last_updated"]
    else:
        assert "last_updated" not in result


async def test_get_state_dry_run_omits_timestamps(tmp_path):
    house_path = _write_house_config(tmp_path / "house_config.json", timezone="Europe/London")
    settings = _settings(
        tmp_path, house_config_path=house_path, ha_dry_run=True,
    )

    def handler(request):
        raise AssertionError("dry run must not send HTTP")

    async with HomeAssistantClient(settings, transport=httpx.MockTransport(handler)) as ha:
        result = await ha.get_state("media_player.living_room")
    assert result["dry_run"] is True
    assert "last_changed" not in result
    assert "last_updated" not in result


# ---------------------------------------------------------------------------
# McpLookupRouter: news/web/ha routing, screening, alarm and cancellation
# ---------------------------------------------------------------------------


def _server_config(
    name: str, category: str, *, access: str = "public",
    read_tools: tuple[str, ...] = (), write_tools: tuple[str, ...] = (),
    denied_tools: tuple[str, ...] = (), untrusted_external: bool = True,
) -> McpServerConfig:
    return McpServerConfig(
        name=name,
        url=f"http://mcp-{name.replace('_', '-')}:8090/mcp",
        category=category,
        description=f"Synthetic {name} server",
        access=access,
        read_tools=read_tools,
        write_tools=write_tools,
        denied_tools=denied_tools,
        untrusted_external=untrusted_external,
    )


def _tool(server: str, name: str) -> McpToolInfo:
    return McpToolInfo(
        server=server,
        name=name,
        description=f"{server} {name}",
        input_schema={"type": "object", "properties": {}},
    )


class _FakeMcpClient:
    def __init__(self, servers: dict[str, McpServerConfig], tools: dict[str, tuple[McpToolInfo, ...]]):
        self.servers = dict(servers)
        self.tools = tools
        self.list_calls: list[dict] = []
        self.call_calls: list[dict] = []
        self.call_guards = []
        self.call_hook = None
        self.call_results: dict[tuple[str, str], object] = {}

    async def list_tools(self, server_name: str, *, include_writes: bool = True):
        self.list_calls.append({"server": server_name, "include_writes": include_writes})
        if server_name not in self.servers:
            raise ValueError(f"Unknown MCP server: {server_name}")
        return tuple(self.tools.get(server_name, ()))

    async def call_tool(
        self, server_name: str, tool_name: str, arguments: dict | None = None,
        *, allow_write: bool = False, before_call=None,
    ):
        self.call_guards.append(before_call)
        if before_call is not None and not before_call():
            return {"ok": False, "error": "Operation is no longer permitted."}
        record = {
            "server": server_name,
            "tool": tool_name,
            "arguments": dict(arguments or {}),
            "allow_write": allow_write,
        }
        self.call_calls.append(record)
        if self.call_hook is not None:
            self.call_hook(self, server_name, tool_name, record["arguments"], allow_write)
        override = self.call_results.get((server_name, tool_name))
        if override is not None:
            return override
        return {
            "ok": True,
            "server": server_name,
            "tool": tool_name,
            "untrusted_data": self.servers[server_name].untrusted_external,
            "content": f"content:{tool_name}",
        }


class _FakeNewsClient:
    def __init__(self, *, fetch_result=None, list_feeds_result=None):
        self.fetch_result = fetch_result or {
            "ok": True,
            "untrusted_data": True,
            "feeds": ["bleeping_computer"],
            "content": "DEFAULT_NEWS_CONTENT",
        }
        self.list_feeds_result = list_feeds_result or {
            "ok": True,
            "feeds": [{"name": "bleeping_computer", "title": "BleepingComputer", "topic": "cybersecurity"}],
        }
        self.list_feeds_calls = 0
        self.fetch_calls: list[dict] = []
        self.before_calls = []
        self.closed = False

    def list_feeds(self):
        self.list_feeds_calls += 1
        return self.list_feeds_result

    async def fetch_headlines(self, *, feeds=None, topic=None, limit=5, before_call=None):
        self.before_calls.append(before_call)
        if before_call is not None and not before_call():
            return {"ok": False, "error": "Cancelled."}
        self.fetch_calls.append({"feeds": feeds, "topic": topic, "limit": limit})
        result = self.fetch_result(feeds=feeds, topic=topic, limit=limit) if callable(self.fetch_result) else self.fetch_result
        return result

    async def aclose(self):
        self.closed = True


class _FakeDecisions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.on_call = None

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.on_call is not None:
            self.on_call(kwargs)
        if not self.responses:
            raise AssertionError("Unexpected decisions.create call")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return SimpleNamespace(answers=response)


class _FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.on_call = None

    async def generate_content(self, **kwargs):
        record = dict(kwargs)
        if isinstance(record.get("contents"), list):
            record["contents"] = list(record["contents"])
        self.calls.append(record)
        if self.on_call is not None:
            self.on_call(kwargs)
        if not self.responses:
            raise AssertionError("Unexpected generate_content call")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class _FakeGenai:
    def __init__(self, decisions_responses=(), model_responses=()):
        self.decisions = _FakeDecisions(decisions_responses)
        self.models = _FakeModels(model_responses)
        self.aio = self
        self.closed = False

    async def aclose(self):
        self.closed = True

    def close(self):
        self.closed = True


def _setup_router(
    tmp_path: Path,
    servers: dict[str, McpServerConfig] | None = None,
    *,
    tools: dict[str, tuple[McpToolInfo, ...]] | None = None,
    decisions_responses=(),
    model_responses=(),
    voice_id_enabled: bool = True,
    web_search_enabled: bool = False,
    news_feeds_enabled: bool = False,
    news_client=None,
    api_key: str = "synthetic-mcp-gemini-key",
):
    settings = _settings(
        tmp_path,
        voice_id_enabled=voice_id_enabled,
        gemini_api_key=api_key,
        web_search_enabled=web_search_enabled,
        news_feeds_enabled=news_feeds_enabled,
    )
    mcp_client = _FakeMcpClient(servers or {}, tools or {})
    fake_genai = _FakeGenai(decisions_responses, model_responses)
    factory_keys = []

    def factory(key):
        factory_keys.append(key)
        return fake_genai

    router = McpLookupRouter(
        settings, mcp_client, genai_client_factory=factory, news_client=news_client,
    )
    return router, mcp_client, fake_genai, settings, factory_keys


def _route_answers(category: str, deep_score: float, server_scores: dict[str, float] | None = None):
    answers = {
        "category": {"choice": category},
        "needs_deep": {"noul": deep_score},
    }
    for name, score in (server_scores or {}).items():
        answers[f"srv_{name}"] = {"noul": score}
    return answers


def _gen_response(*, text="", calls=(), usage=None, model_content=None):
    candidates = [SimpleNamespace(content=model_content)] if model_content is not None else []
    return SimpleNamespace(
        candidates=candidates,
        function_calls=list(calls),
        text=text,
        usage_metadata=usage,
    )


def _call(name: str, args: dict | None = None):
    return SimpleNamespace(name=name, args=args or {})


def _ledger_by_model(settings: Settings):
    records = UsageLedger(settings.usage_ledger_path)._load()
    return {record.model: record for record in records}, records


@pytest.mark.parametrize(("web", "news", "expected"), [
    (True, False, True),
    (False, True, True),
    (True, True, True),
    (False, False, False),
])
def test_has_lookup_true_with_web_or_news_even_with_zero_mcp_servers(
    tmp_path, web, news, expected,
):
    router, mcp_client, _genai, settings, _keys = _setup_router(
        tmp_path, {}, web_search_enabled=web, news_feeds_enabled=news,
    )
    assert mcp_client.servers == {}
    assert settings.web_search_enabled is web
    assert settings.news_feeds_enabled is news
    assert router.has_lookup is expected


async def test_route_query_includes_news_and_web_criteria_when_enabled_and_routes_empty_servers(
    tmp_path,
):
    for category in ("news", "web"):
        router, mcp_client, genai, _settings_obj, _keys = _setup_router(
            tmp_path / category, {},
            decisions_responses=[_route_answers(category, 0.10)],
            web_search_enabled=True,
            news_feeds_enabled=True,
        )
        decision = await router.route_query(f"Ask about {category}")
        assert decision.category == category
        assert decision.servers == ()
        assert decision.model == FAST_MODEL
        assert mcp_client.list_calls == []
        questions = genai.decisions.calls[0]["questions"]
        assert set(questions["category"]["criteria"]) == {"news", "web"}
        assert "needs_deep" in questions

    router_disabled, _mcp, _genai, _settings_obj, _keys = _setup_router(
        tmp_path / "disabled", {},
        web_search_enabled=False, news_feeds_enabled=False,
    )
    assert router_disabled.has_lookup is False
    with pytest.raises(ValueError, match="No MCP lookup servers are configured"):
        await router_disabled.route_query("Anything")


@pytest.mark.parametrize(("category", "expected_servers"), [
    ("ha", ("homeassistant_ro",)),
    ("news", ()),
    ("web", ()),
])
async def test_route_query_routes_ha_news_and_web_categories(tmp_path, category, expected_servers):
    servers = {
        "homeassistant_ro": _server_config(
            "homeassistant_ro", "ha", access="public", untrusted_external=False,
            read_tools=("ha_get_history",), denied_tools=("ha_get_logs",),
        ),
    }
    router, _mcp, genai, _settings_obj, _keys = _setup_router(
        tmp_path, servers,
        decisions_responses=[_route_answers(category, 0.10)],
        web_search_enabled=True,
        news_feeds_enabled=True,
    )
    decision = await router.route_query("Question")
    assert decision.category == category
    assert decision.servers == expected_servers
    assert decision.model == FAST_MODEL
    criteria = genai.decisions.calls[0]["questions"]["category"]["criteria"]
    assert {"ha", "news", "web"} <= set(criteria)


async def test_lookup_web_uses_google_search_screens_and_records_usage(tmp_path):
    answer = "The library opens at nine on weekdays."
    router, mcp_client, genai, settings, keys = _setup_router(
        tmp_path, {},
        decisions_responses=[
            {"needs_deep": {"noul": 0.10}},
            {"is_injection": {"noul": 0.20}},
        ],
        model_responses=[_gen_response(
            text=answer,
            usage={"prompt_token_count": 400, "candidates_token_count": 100},
        )],
        web_search_enabled=True,
        news_feeds_enabled=False,
    )
    verify = AsyncMock(side_effect=AssertionError("web lookup must not verify speaker"))
    result = await router.lookup(
        "When does the library open?", room="kitchen", alarm_allows=lambda: True,
        verify_speaker=verify, speaker_roles=ROLES,
    )
    assert result == {
        "ok": True,
        "restricted": False,
        "untrusted_data": True,
        "answer": answer,
        "sources": ["google_search"],
        "model": FAST_MODEL,
    }
    verify.assert_not_awaited()
    assert mcp_client.list_calls == [] and mcp_client.call_calls == []
    assert keys == ["synthetic-mcp-gemini-key"]
    assert len(genai.decisions.calls) == 2
    route_call, screen_call = genai.decisions.calls
    assert route_call["model"] == DECISION_MODEL
    assert "category" not in route_call["questions"]  # only web enabled
    assert screen_call["input"] == answer
    assert "is_injection" in screen_call["questions"]
    assert len(genai.models.calls) == 1
    model_call = genai.models.calls[0]
    assert model_call["model"] == FAST_MODEL
    tool = model_call["config"].tools[0]
    assert getattr(tool, "google_search", None) is not None
    assert not getattr(tool, "function_declarations", None)
    assert model_call["config"].max_output_tokens == 700

    by_model, records = _ledger_by_model(settings)
    assert set(by_model) == {FAST_MODEL, DECISION_MODEL}
    assert len(records) == 2
    worker = by_model[FAST_MODEL]
    assert worker.usage_events == 1
    assert worker.input_tokens["text"] == 400
    assert worker.output_tokens["text"] == 100
    assert worker.cost_usd == (
        Decimal(400) * MODEL_PRICING[FAST_MODEL].text_input
        + Decimal(100) * MODEL_PRICING[FAST_MODEL].text_output
    ) / Decimal(1_000_000)
    decision = by_model[DECISION_MODEL]
    route_tokens = max(1, (len(route_call["input"]) + 400 + 80 * len(route_call["questions"])) // 4)
    screen_tokens = max(1, (len(screen_call["input"]) + 200) // 4)
    assert decision.usage_events == 2
    assert decision.input_tokens["text"] == route_tokens + screen_tokens
    assert decision.cost_usd == (
        Decimal(route_tokens + screen_tokens) * MODEL_PRICING[DECISION_MODEL].text_input
        / Decimal(1_000_000)
    )


@pytest.mark.parametrize("screen_response", [
    {"is_injection": {"noul": 0.70}},
    RuntimeError("screen service down"),
])
async def test_lookup_web_blocks_high_injection_and_screening_errors(tmp_path, screen_response):
    answer_canary = "WEB_ANSWER_CANARY_SHOULD_NOT_RETURN"
    router, _mcp, genai, _settings_obj, _keys = _setup_router(
        tmp_path, {},
        decisions_responses=[{"needs_deep": {"noul": 0.10}}, screen_response],
        model_responses=[_gen_response(text=answer_canary)],
        web_search_enabled=True,
        news_feeds_enabled=False,
    )
    result = await router.lookup(
        "Question", room="kitchen", alarm_allows=lambda: True,
        verify_speaker=AsyncMock(), speaker_roles=ROLES,
    )
    assert result == {
        "ok": False,
        "restricted": False,
        "error": "Web search output was blocked by the safety filter.",
    }
    assert answer_canary not in repr(result)
    assert len(genai.decisions.calls) == 2
    assert genai.decisions.calls[1]["input"] == answer_canary


@pytest.mark.parametrize(("mode", "expected_error"), [
    ("alarm_initial", "Home Assistant alarm interlock is locked."),
    ("alarm_mid", "Home Assistant alarm interlock is locked."),
    ("cancel_initial", "Voice turn is no longer active."),
    ("cancel_mid", "Voice turn is no longer active."),
])
async def test_lookup_web_respects_alarm_interlock_and_cancellation(
    tmp_path, mode, expected_error,
):
    alarm = {"ok": True}
    cancelled = {"value": False}
    router, _mcp, genai, _settings_obj, _keys = _setup_router(
        tmp_path, {},
        decisions_responses=[{"needs_deep": {"noul": 0.10}}, {"is_injection": {"noul": 0.0}}],
        model_responses=[_gen_response(text="Answer")],
        web_search_enabled=True,
        news_feeds_enabled=False,
    )
    if mode == "alarm_initial":
        alarm["ok"] = False
    elif mode == "cancel_initial":
        cancelled["value"] = True
    elif mode == "alarm_mid":
        genai.models.on_call = lambda _kwargs: alarm.__setitem__("ok", False)
    else:
        genai.models.on_call = lambda _kwargs: cancelled.__setitem__("value", True)
    result = await router.lookup(
        "Question", room="kitchen", alarm_allows=lambda: alarm["ok"],
        verify_speaker=AsyncMock(), speaker_roles=ROLES,
        is_cancelled=lambda: cancelled["value"],
    )
    assert result == {"ok": False, "error": expected_error}
    if mode.endswith("initial"):
        assert genai.decisions.calls == []
        assert genai.models.calls == []
    else:
        assert len(genai.decisions.calls) == 1  # Route only; screen never runs.
        assert len(genai.models.calls) == 1


async def test_screen_prompt_injection_threshold_and_fail_closed_error(tmp_path):
    for prob, blocked in ((0.70, True), (0.699, False)):
        router, _mcp, _genai, _settings_obj, _keys = _setup_router(
            tmp_path / f"p{prob}", {},
            decisions_responses=[{"is_injection": {"noul": prob}}],
        )
        result = await router.screen_prompt_injection("Untrusted text")
        assert result == (blocked, pytest.approx(prob))
    router_error, _mcp, _genai, _s, _k = _setup_router(
        tmp_path / "error", {},
        decisions_responses=[RuntimeError("screen failure")],
    )
    assert await router_error.screen_prompt_injection("Untrusted text") == (True, 1.0)


async def test_lookup_news_invokes_list_and_fetch_tools_screens_both_and_records_usage(tmp_path):
    raw_content = "RAW_NEWS_FEED_CANARY_ALPHA"
    answer = "Latest cybersecurity summary."
    news_client = _FakeNewsClient(fetch_result={
        "ok": True,
        "untrusted_data": True,
        "feeds": ["bleeping_computer"],
        "content": raw_content,
    })
    router, mcp_client, genai, settings, _keys = _setup_router(
        tmp_path, {},
        decisions_responses=[
            {"needs_deep": {"noul": 0.10}},
            {"is_injection": {"noul": 0.10}},
            {"is_injection": {"noul": 0.20}},
        ],
        model_responses=[
            _gen_response(
                calls=[
                    _call("news_list_feeds"),
                    _call("news_fetch_headlines", {
                        "feeds": ["bleeping_computer"], "limit": 3,
                    }),
                ],
                usage={"prompt_token_count": 1000, "candidates_token_count": 200},
                model_content=types.Content(role="model", parts=[types.Part(text="step 1")]),
            ),
            _gen_response(
                text=answer,
                usage={"prompt_token_count": 500, "candidates_token_count": 100},
            ),
        ],
        news_feeds_enabled=True,
        news_client=news_client,
    )
    verify = AsyncMock(side_effect=AssertionError("news lookup must not verify speaker"))
    result = await router.lookup(
        "Latest cybersecurity news?", room="living_room", alarm_allows=lambda: True,
        verify_speaker=verify, speaker_roles=ROLES,
    )
    assert result == {
        "ok": True,
        "restricted": False,
        "untrusted_data": True,
        "answer": answer,
        "sources": ["bleeping_computer"],
        "model": FAST_MODEL,
    }
    verify.assert_not_awaited()
    assert mcp_client.list_calls == [] and mcp_client.call_calls == []
    assert news_client.list_feeds_calls == 1
    assert news_client.fetch_calls == [{
        "feeds": ["bleeping_computer"], "topic": None, "limit": 3,
    }]
    assert len(news_client.before_calls) == 1
    assert news_client.before_calls[0]() is True

    assert len(genai.decisions.calls) == 3
    route_call, raw_screen_call, final_screen_call = genai.decisions.calls
    assert route_call["model"] == DECISION_MODEL
    assert raw_screen_call["input"] == raw_content
    assert final_screen_call["input"] == answer
    assert all("is_injection" in call["questions"] for call in (raw_screen_call, final_screen_call))

    assert len(genai.models.calls) == 2
    first_config = genai.models.calls[0]["config"]
    declarations = first_config.tools[0].function_declarations
    assert [decl.name for decl in declarations] == [
        "news_list_feeds", "news_fetch_headlines",
    ]
    second_contents = genai.models.calls[1]["contents"]
    parts = second_contents[-1].parts
    assert [part.function_response.name for part in parts] == [
        "news_list_feeds", "news_fetch_headlines",
    ]
    assert parts[0].function_response.response == news_client.list_feeds_result
    assert parts[1].function_response.response["content"] == raw_content

    by_model, records = _ledger_by_model(settings)
    assert set(by_model) == {FAST_MODEL, DECISION_MODEL}
    assert len(records) == 2
    worker = by_model[FAST_MODEL]
    assert worker.usage_events == 2
    assert worker.input_tokens["text"] == 1500
    assert worker.output_tokens["text"] == 300
    assert worker.cost_usd == (
        Decimal(1500) * MODEL_PRICING[FAST_MODEL].text_input
        + Decimal(300) * MODEL_PRICING[FAST_MODEL].text_output
    ) / Decimal(1_000_000)
    decision = by_model[DECISION_MODEL]
    route_tokens = max(1, (len(route_call["input"]) + 400 + 80 * len(route_call["questions"])) // 4)
    raw_tokens = max(1, (len(raw_content) + 200) // 4)
    final_tokens = max(1, (len(answer) + 200) // 4)
    assert decision.usage_events == 3
    assert decision.input_tokens["text"] == route_tokens + raw_tokens + final_tokens
    assert decision.cost_usd == (
        Decimal(route_tokens + raw_tokens + final_tokens)
        * MODEL_PRICING[DECISION_MODEL].text_input / Decimal(1_000_000)
    )


@pytest.mark.parametrize("raw_screen_response", [
    {"is_injection": {"noul": 0.75}},
    RuntimeError("raw screen failure"),
])
async def test_lookup_news_blocks_raw_feed_content_before_model(
    tmp_path, raw_screen_response,
):
    raw_canary = "RAW_FEED_CANARY_BLOCKED_BEFORE_MODEL"
    news_client = _FakeNewsClient(fetch_result={
        "ok": True,
        "untrusted_data": True,
        "feeds": ["bleeping_computer"],
        "content": raw_canary,
    })
    router, _mcp, genai, _settings_obj, _keys = _setup_router(
        tmp_path, {},
        decisions_responses=[
            {"needs_deep": {"noul": 0.10}},
            raw_screen_response,
            {"is_injection": {"noul": 0.0}},
        ],
        model_responses=[
            _gen_response(calls=[_call("news_fetch_headlines", {"topic": "cybersecurity"})]),
            _gen_response(text="I could not read the feed."),
        ],
        news_feeds_enabled=True,
        news_client=news_client,
    )
    result = await router.lookup(
        "Latest cybersecurity news?", room="kitchen", alarm_allows=lambda: True,
        verify_speaker=AsyncMock(), speaker_roles=ROLES,
    )
    assert result["ok"] is True
    assert "sources" in result and result["sources"] == ["news_feeds"]
    assert raw_canary not in repr(genai.models.calls[1]["contents"])
    parts = genai.models.calls[1]["contents"][-1].parts
    assert parts[0].function_response.name == "news_fetch_headlines"
    assert parts[0].function_response.response == {
        "ok": False,
        "error": "Newsfeed content was blocked by the safety filter.",
    }
    assert genai.decisions.calls[1]["input"] == raw_canary
    assert genai.decisions.calls[2]["input"] == "I could not read the feed."


@pytest.mark.parametrize("final_screen_response", [
    {"is_injection": {"noul": 0.70}},
    RuntimeError("final screen failure"),
])
async def test_lookup_news_blocks_final_answer_and_screen_errors_fail_closed(
    tmp_path, final_screen_response,
):
    final_canary = "FINAL_ANSWER_CANARY_NEVER_RETURNED"
    news_client = _FakeNewsClient(fetch_result={
        "ok": True,
        "untrusted_data": True,
        "feeds": ["bleeping_computer"],
        "content": "Safe raw feed content",
    })
    router, _mcp, genai, _settings_obj, _keys = _setup_router(
        tmp_path, {},
        decisions_responses=[
            {"needs_deep": {"noul": 0.10}},
            {"is_injection": {"noul": 0.0}},
            final_screen_response,
        ],
        model_responses=[
            _gen_response(calls=[_call("news_fetch_headlines", {"topic": "tech"})]),
            _gen_response(text=final_canary),
        ],
        news_feeds_enabled=True,
        news_client=news_client,
    )
    result = await router.lookup(
        "Latest tech news?", room="kitchen", alarm_allows=lambda: True,
        verify_speaker=AsyncMock(), speaker_roles=ROLES,
    )
    assert result == {
        "ok": False,
        "restricted": False,
        "error": "Newsfeed output was blocked by the safety filter.",
    }
    assert final_canary not in repr(result)
    assert genai.decisions.calls[2]["input"] == final_canary


@pytest.mark.parametrize(("mode", "expected_error"), [
    ("alarm_initial", "Home Assistant alarm interlock is locked."),
    ("alarm_mid", "Home Assistant alarm interlock is locked."),
])
async def test_lookup_news_respects_alarm_interlock_before_tools(
    tmp_path, mode, expected_error,
):
    alarm = {"ok": True}
    news_client = _FakeNewsClient()
    router, _mcp, genai, _settings_obj, _keys = _setup_router(
        tmp_path, {},
        decisions_responses=[{"needs_deep": {"noul": 0.10}}],
        model_responses=[_gen_response(
            calls=[_call("news_fetch_headlines", {"topic": "tech"})],
        )],
        news_feeds_enabled=True,
        news_client=news_client,
    )
    if mode == "alarm_initial":
        alarm["ok"] = False
    else:
        genai.models.on_call = lambda _kwargs: alarm.__setitem__("ok", False)
    result = await router.lookup(
        "Latest tech news?", room="kitchen", alarm_allows=lambda: alarm["ok"],
        verify_speaker=AsyncMock(), speaker_roles=ROLES,
    )
    assert result == {"ok": False, "error": expected_error}
    assert news_client.fetch_calls == []
    if mode == "alarm_initial":
        assert genai.decisions.calls == []
        assert genai.models.calls == []
    else:
        assert len(genai.decisions.calls) == 1
        assert len(genai.models.calls) == 1


@pytest.mark.parametrize("room", ["kitchen", "living_room", "office"])
async def test_ha_category_respects_read_tools_allowlist_and_denied_tools(tmp_path, room):
    allowed_reads = (
        "ha_overview", "ha_get_states", "ha_search_entities",
        "ha_get_history", "ha_get_logbook", "ha_get_registry",
    )
    denied = (
        "ha_get_logs", "ha_get_automation_config", "ha_get_script_config",
        "ha_get_automation_traces", "ha_get_automation_trace", "ha_get_config",
        "ha_list_dashboards", "ha_get_dashboard", "ha_get_services",
    )
    servers = {
        "homeassistant_ro": _server_config(
            "homeassistant_ro", "ha", access="public", untrusted_external=False,
            read_tools=allowed_reads, denied_tools=denied,
        ),
    }
    tools = {
        "homeassistant_ro": tuple(
            _tool("homeassistant_ro", name)
            for name in (*allowed_reads, *denied, "ha_unlisted_tool", "delete_history")
        ),
    }
    router, mcp_client, genai, _settings_obj, _keys = _setup_router(
        tmp_path, servers, tools=tools,
        decisions_responses=[_route_answers("ha", 0.10)],
        model_responses=[
            _gen_response(calls=[
                _call("homeassistant_ro__ha_get_history", {"entity_id": "light.living_room"}),
                _call("homeassistant_ro__ha_get_logs"),
                _call("homeassistant_ro__ha_get_automation_config"),
                _call("homeassistant_ro__delete_history"),
            ]),
            _gen_response(text="The light was on at nine."),
        ],
        web_search_enabled=False,
        news_feeds_enabled=False,
        voice_id_enabled=True,
    )
    verify = AsyncMock(side_effect=AssertionError("public HA reads must not verify speaker"))
    result = await router.lookup(
        "Was the living room light on earlier?", room=room,
        alarm_allows=lambda: True, verify_speaker=verify, speaker_roles=ROLES,
    )
    assert result == {
        "ok": True,
        "restricted": False,
        "untrusted_data": False,
        "answer": "The light was on at nine.",
        "sources": ["homeassistant_ro"],
        "model": FAST_MODEL,
    }
    verify.assert_not_awaited()
    assert mcp_client.list_calls == [{"server": "homeassistant_ro", "include_writes": False}]
    declarations = genai.models.calls[0]["config"].tools[0].function_declarations
    declared = {decl.name for decl in declarations}
    assert declared == {f"homeassistant_ro__{name}" for name in allowed_reads}
    for forbidden in denied:
        assert f"homeassistant_ro__{forbidden}" not in declared
    assert "homeassistant_ro__ha_unlisted_tool" not in declared
    assert "homeassistant_ro__delete_history" not in declared

    assert mcp_client.call_calls == [{
        "server": "homeassistant_ro",
        "tool": "ha_get_history",
        "arguments": {"entity_id": "light.living_room"},
        "allow_write": False,
    }]
    parts = genai.models.calls[1]["contents"][-1].parts
    assert [part.function_response.name for part in parts] == [
        "homeassistant_ro__ha_get_history",
        "homeassistant_ro__ha_get_logs",
        "homeassistant_ro__ha_get_automation_config",
        "homeassistant_ro__delete_history",
    ]
    assert parts[0].function_response.response["ok"] is True
    assert all(
        part.function_response.response == {"ok": False, "error": "Unknown tool."}
        for part in parts[1:]
    )
    assert len(genai.decisions.calls) == 1  # trusted server skips injection screen


# ---------------------------------------------------------------------------
# Hub active-session timer/reminder delivery
# ---------------------------------------------------------------------------


def _make_hub(tmp_path):
    settings = _settings(tmp_path)
    hub = VoiceHubServer(settings)
    hub.ha = SimpleNamespace(
        notify_reminder=AsyncMock(), control_entity=AsyncMock(), get_state=AsyncMock(),
        get_home_summary=AsyncMock(), get_camera_snapshot=AsyncMock(),
    )
    hub.google = SimpleNamespace()
    hub._verify_link = lambda satellite: True
    return hub, settings


async def _close_hub(hub):
    await hub.timers.aclose()
    await hub.reminders.aclose()


class _ActiveBridge:
    def __init__(self):
        self.pending = True
        self.enqueued: list[bytes] = []
        self.finished = 0
        self.pending_checked = asyncio.Event()

    def output_pending(self):
        self.pending_checked.set()
        return self.pending

    def enqueue_output(self, pcm: bytes):
        self.enqueued.append(pcm)

    def finish_response(self):
        self.finished += 1

    def clear_output(self):
        return None


def _pop_frames(satellite: _Satellite) -> list:
    frames = []
    while not satellite.outbound.empty():
        raw = satellite.outbound.get_nowait()
        if isinstance(raw, str):
            frames.append(("control", decode_control(raw)))
        else:
            direction, pcm = unpack_audio(raw)
            frames.append((direction, pcm))
    return frames


def _expiry_for(kind: str, room: str = "living_room") -> tuple[object, str]:
    if kind == "timer":
        return TimerInfo("a" * 32, room, "Pasta", 60, 0.0), "Your Pasta timer is done."
    return (
        ReminderInfo(
            "b" * 32, "Take a break", room, "Alex", "2026-01-15T12:01:00+00:00", "none",
        ),
        "Reminder: Take a break",
    )


def _dispatch_expiry(hub: VoiceHubServer, kind: str, item) -> asyncio.Task:
    if kind == "timer":
        return asyncio.create_task(hub._on_timer_expired(item))
    return asyncio.create_task(hub._on_reminder_due(item))


@pytest.mark.parametrize("kind", ["timer", "reminder"])
async def test_active_session_delivery_waits_for_output_pending_then_enqueues_bridge(
    tmp_path, monkeypatch, kind,
):
    hub, _settings_obj = _make_hub(tmp_path)
    await hub.alarm_guard._update("disarmed", connected=True)
    active = _Satellite("living_room", SimpleNamespace(), "0" * 64, announcements=True)
    bridge = _ActiveBridge()
    active.bridge = bridge
    hub._satellites["living_room"] = active
    hub._active = active
    pcm = b"\x01\x00" * 20_000
    announce = AsyncMock(return_value=pcm)
    monkeypatch.setattr(hub_server, "announcement_pcm", announce)
    item, expected_speech = _expiry_for(kind)
    task = _dispatch_expiry(hub, kind, item)
    try:
        await asyncio.wait_for(bridge.pending_checked.wait(), 1)
        assert not task.done()
        await asyncio.sleep(0)
        assert bridge.enqueued == []
        assert bridge.finished == 0

        bridge.pending = False
        await asyncio.wait_for(task, 1)
        announce.assert_awaited_once_with(expected_speech, settings=hub.settings)
        assert b"".join(bridge.enqueued) == pcm
        assert len(bridge.enqueued) >= 2
        assert all(len(chunk) <= 16_384 and len(chunk) % 2 == 0 for chunk in bridge.enqueued)
        assert bridge.finished == 1
        assert active.outbound.empty()
        hub.ha.notify_reminder.assert_not_awaited()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await _close_hub(hub)


@pytest.mark.parametrize("kind", ["timer", "reminder"])
async def test_active_session_ending_while_waiting_falls_back_to_idle_satellite(
    tmp_path, monkeypatch, kind,
):
    hub, _settings_obj = _make_hub(tmp_path)
    await hub.alarm_guard._update("disarmed", connected=True)
    active = _Satellite("living_room", SimpleNamespace(), "0" * 64, announcements=True)
    bridge = _ActiveBridge()
    active.bridge = bridge
    hub._satellites["living_room"] = active
    hub._active = active
    pcm = b"\x02\x00" * 20_000
    monkeypatch.setattr(hub_server, "announcement_pcm", AsyncMock(return_value=pcm))
    item, _expected_speech = _expiry_for(kind)
    task = _dispatch_expiry(hub, kind, item)
    try:
        await asyncio.wait_for(bridge.pending_checked.wait(), 1)
        assert not task.done()
        active.bridge = None
        hub._active = None
        await asyncio.wait_for(task, 1)
        assert bridge.enqueued == []
        assert bridge.finished == 0
        frames = _pop_frames(active)
        assert frames[0] == ("control", {"type": "announcement_start", "size": len(pcm)})
        assert frames[-1] == ("control", {"type": "announcement_end"})
        audio = [chunk for direction, chunk in frames if direction == AUDIO_ANNOUNCEMENT]
        assert b"".join(audio) == pcm
        assert active.announcement_seconds > 0
        hub.ha.notify_reminder.assert_not_awaited()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await _close_hub(hub)


@pytest.mark.parametrize("kind", ["timer", "reminder"])
async def test_alarm_arming_while_waiting_queues_nothing_and_reminder_notifies(
    tmp_path, monkeypatch, kind,
):
    hub, _settings_obj = _make_hub(tmp_path)
    await hub.alarm_guard._update("disarmed", connected=True)
    active = _Satellite("living_room", SimpleNamespace(), "0" * 64, announcements=True)
    bridge = _ActiveBridge()
    active.bridge = bridge
    hub._satellites["living_room"] = active
    hub._active = active
    pcm = b"\x03\x00" * 20_000
    monkeypatch.setattr(hub_server, "announcement_pcm", AsyncMock(return_value=pcm))
    item, _expected_speech = _expiry_for(kind)
    task = _dispatch_expiry(hub, kind, item)
    try:
        await asyncio.wait_for(bridge.pending_checked.wait(), 1)
        assert not task.done()
        await hub.alarm_guard._update("armed_away", connected=True)
        await asyncio.wait_for(task, 1)
        assert bridge.enqueued == []
        assert bridge.finished == 0
        if kind == "reminder":
            hub.ha.notify_reminder.assert_awaited_once_with(
                "Alex", title="Reminder", message="Take a break",
            )
        else:
            hub.ha.notify_reminder.assert_not_awaited()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await _close_hub(hub)


# ---------------------------------------------------------------------------
# homeassistant_diag (category="ha_diag") tier
# ---------------------------------------------------------------------------


_DIAG_READ_TOOLS = (
    "ha_overview", "ha_get_states", "ha_search_entities", "ha_get_history",
    "ha_get_logbook", "ha_get_registry", "ha_get_automation_traces",
    "ha_get_automation_trace", "ha_get_automation_config", "ha_get_logs",
)
_DIAG_DENIED_TOOLS = (
    "ha_get_config", "ha_list_dashboards", "ha_get_dashboard",
    "ha_get_services", "ha_get_script_config",
)


def _diag_config(*, access: str = "admin", untrusted_external: bool = True) -> McpServerConfig:
    return _server_config(
        "homeassistant_diag", "ha_diag", access=access,
        read_tools=_DIAG_READ_TOOLS, denied_tools=_DIAG_DENIED_TOOLS,
        untrusted_external=untrusted_external,
    )


@pytest.mark.parametrize(("name", "category"), [
    ("diag_server", "ha_diag"),
    ("homeassistant_diag", "ha"),
    ("homeassistant_diag", "ha_diag"),
])
@pytest.mark.parametrize("access", ["public", "household"])
def test_mcp_server_config_requires_admin_for_ha_diag(name, category, access):
    with pytest.raises(
        ValidationError,
        match="Home Assistant diagnostics MCP servers require admin access.",
    ):
        McpServerConfig(
            name=name,
            url="http://mcp-diag.example.test:8090/mcp",
            category=category,
            description="Synthetic Home Assistant diagnostics server",
            access=access,
        )


@pytest.mark.parametrize(("name", "category"), [
    ("diag_server", "ha_diag"),
    ("homeassistant_diag", "ha"),
    ("homeassistant_diag", "ha_diag"),
])
def test_mcp_server_config_accepts_admin_ha_diag(name, category):
    config = McpServerConfig(
        name=name,
        url="http://mcp-diag.example.test:8090/mcp",
        category=category,
        description="Synthetic Home Assistant diagnostics server",
        access="admin",
    )
    assert config.access == "admin"


async def test_route_query_always_escalates_ha_diag_to_deep_model(tmp_path):
    servers = {"homeassistant_diag": _diag_config()}
    router, _mcp, genai, settings, _keys = _setup_router(
        tmp_path, servers,
        decisions_responses=[_route_answers("ha_diag", 0.10)],
    )
    decision = await router.route_query("Why did the synthetic heater not turn on?")
    assert decision.category == "ha_diag"
    assert decision.servers == ("homeassistant_diag",)
    assert decision.deep_score == pytest.approx(0.10)
    assert decision.needs_deep is True
    assert decision.model == DEEP_MODEL == "gemini-4-helium"
    assert settings.mcp_deep_model == DEEP_MODEL
    assert genai.decisions.calls[0]["model"] == DECISION_MODEL


async def _run_diag_lookup(
    tmp_path, *, verdict, room: str = "living_room", answer: str = "Root cause found.",
):
    servers = {"homeassistant_diag": _diag_config()}
    tools = {"homeassistant_diag": (_tool("homeassistant_diag", "ha_get_history"),)}
    router, mcp_client, genai, settings, keys = _setup_router(
        tmp_path, servers, tools=tools,
        decisions_responses=[
            _route_answers("ha_diag", 0.10),
            {"is_injection": {"noul": 0.0}},
        ],
        model_responses=[_gen_response(text=answer)],
        voice_id_enabled=True,
    )
    verify = AsyncMock(return_value=verdict)
    result = await router.lookup(
        "Why did the synthetic heater not turn on?", room=room,
        alarm_allows=lambda: True, verify_speaker=verify, speaker_roles=ROLES,
    )
    return result, mcp_client, genai, settings, keys, verify


@pytest.mark.parametrize("room", ["living_room", "kitchen"])
async def test_lookup_homeassistant_diag_allows_admin_high_from_any_room(tmp_path, room):
    result, mcp_client, genai, _settings_obj, _keys, verify = await _run_diag_lookup(
        tmp_path, verdict=VoiceVerdict(
            True, "Alex", 0.9, 5.0, "matched", tier="high",
        ), room=room,
    )
    assert result == {
        "ok": True,
        "restricted": True,
        "untrusted_data": True,
        "answer": "Root cause found.",
        "sources": ["homeassistant_diag"],
        "model": DEEP_MODEL,
    }
    verify.assert_awaited_once_with(True)
    assert mcp_client.list_calls == [{
        "server": "homeassistant_diag", "include_writes": False,
    }]
    assert genai.models.calls[0]["model"] == DEEP_MODEL
    assert len(genai.decisions.calls) == 2  # route + final-answer screen


@pytest.mark.parametrize(("verdict", "expected_error"), [
    (
        VoiceVerdict(False, "Alex", 0.2, 5.0, "no_match", tier="none"),
        "Voice not verified for this lookup.",
    ),
    (
        None,
        "Voice not verified for this lookup.",
    ),
    (
        VoiceVerdict(True, "Sam", 0.9, 5.0, "matched", tier="high"),
        "Only an authorised admin with high-confidence voice can access this.",
    ),
    (
        VoiceVerdict(True, "Alex", 0.4, 5.0, "grace_matched", tier="grace"),
        "Only an authorised admin with high-confidence voice can access this.",
    ),
])
async def test_lookup_homeassistant_diag_requires_admin_and_high_tier(
    tmp_path, verdict, expected_error,
):
    result, mcp_client, genai, _settings_obj, _keys, verify = await _run_diag_lookup(
        tmp_path, verdict=verdict,
    )
    assert result["ok"] is False
    assert result["error"].startswith(expected_error)
    verify.assert_awaited_once_with(True)
    assert mcp_client.list_calls == []
    assert mcp_client.call_calls == []
    assert genai.models.calls == []


async def test_homeassistant_diag_worker_uses_diag_instruction_six_steps_and_diag_tools(
    tmp_path,
):
    sequence = [
        ("ha_get_automation_config", {"entity_id": "automation.synthetic_heater"}),
        ("ha_get_automation_traces", {"entity_id": "automation.synthetic_heater"}),
        ("ha_get_automation_trace", {"trace_id": "synthetic-trace-1"}),
        ("ha_get_logs", {"limit": 20}),
        ("ha_get_history", {"entity_id": "light.living_room"}),
    ]
    raw_canaries = {tool: f"RAW_DIAG_OUTPUT_{tool}_CANARY" for tool, _args in sequence}
    final_answer = "The synthetic heater automation was paused."
    servers = {"homeassistant_diag": _diag_config()}
    tools = {
        "homeassistant_diag": tuple(
            _tool("homeassistant_diag", name)
            for name in (
                *_DIAG_READ_TOOLS, *_DIAG_DENIED_TOOLS,
                "ha_unlisted_tool", "delete_automation",
            )
        ),
    }
    decisions_responses = [_route_answers("ha_diag", 0.10)] + [
        {"is_injection": {"noul": 0.10}} for _ in range(6)
    ]
    model_responses = [
        _gen_response(
            calls=[_call(f"homeassistant_diag__{tool}", args)],
            usage={"prompt_token_count": 1000, "candidates_token_count": 200},
            model_content=types.Content(
                role="model", parts=[types.Part(text=f"step {index}")],
            ),
        )
        for index, (tool, args) in enumerate(sequence)
    ] + [
        _gen_response(
            text=final_answer,
            usage={"prompt_token_count": 500, "candidates_token_count": 100},
        ),
    ]
    router, mcp_client, genai, settings, _keys = _setup_router(
        tmp_path, servers, tools=tools,
        decisions_responses=decisions_responses,
        model_responses=model_responses,
        voice_id_enabled=True,
    )
    for tool, _args in sequence:
        mcp_client.call_results[("homeassistant_diag", tool)] = {
            "ok": True,
            "server": "homeassistant_diag",
            "tool": tool,
            "untrusted_data": True,
            "content": raw_canaries[tool],
        }
    verify = AsyncMock(return_value=VoiceVerdict(
        True, "Alex", 0.9, 5.0, "matched", tier="high",
    ))
    assert MAX_DIAG_WORKER_STEPS == 6

    result = await router.lookup(
        "Why did the synthetic heater not turn on?", room="living_room",
        alarm_allows=lambda: True, verify_speaker=verify, speaker_roles=ROLES,
    )
    assert result == {
        "ok": True,
        "restricted": True,
        "untrusted_data": True,
        "answer": final_answer,
        "sources": ["homeassistant_diag"],
        "model": DEEP_MODEL,
    }
    verify.assert_awaited_once_with(True)
    assert len(mcp_client.call_calls) == 5 == len(sequence)
    assert [
        (call["server"], call["tool"], call["allow_write"]) for call in mcp_client.call_calls
    ] == [("homeassistant_diag", tool, False) for tool, _args in sequence]
    assert len(genai.models.calls) == 6  # Five tool steps + the final answer step.
    assert genai.models.calls[0]["model"] == DEEP_MODEL
    assert genai.models.calls[0]["config"].system_instruction == _HA_DIAG_SYSTEM_INSTRUCTION
    assert genai.models.calls[-1]["config"].system_instruction == _HA_DIAG_SYSTEM_INSTRUCTION
    declarations = genai.models.calls[0]["config"].tools[0].function_declarations
    declared = {decl.name for decl in declarations}
    for permitted in (
        "ha_get_automation_traces", "ha_get_automation_trace",
        "ha_get_automation_config", "ha_get_logs",
    ):
        assert f"homeassistant_diag__{permitted}" in declared
    for denied in _DIAG_DENIED_TOOLS:
        assert f"homeassistant_diag__{denied}" not in declared
    assert "homeassistant_diag__ha_unlisted_tool" not in declared
    assert "homeassistant_diag__delete_automation" not in declared

    assert len(genai.decisions.calls) == 7  # Route + 5 raw screens + final answer screen.
    assert genai.decisions.calls[0]["model"] == DECISION_MODEL
    raw_inputs = [call["input"] for call in genai.decisions.calls[1:6]]
    assert raw_inputs == [raw_canaries[tool] for tool, _args in sequence]
    assert all("is_injection" in call["questions"] for call in genai.decisions.calls[1:])
    assert genai.decisions.calls[6]["input"] == final_answer
    by_model, _records = _ledger_by_model(settings)
    assert DEEP_MODEL in by_model and DECISION_MODEL in by_model


@pytest.mark.parametrize("raw_screen_response", [
    {"is_injection": {"noul": 0.75}},
    RuntimeError("raw diagnostic screen failure"),
])
async def test_homeassistant_diag_blocks_raw_tool_output_before_model(
    tmp_path, raw_screen_response,
):
    raw_canary = "RAW_DIAG_TOOL_CANARY_BLOCKED"
    servers = {"homeassistant_diag": _diag_config()}
    tools = {"homeassistant_diag": (_tool("homeassistant_diag", "ha_get_logs"),)}
    router, mcp_client, genai, _settings_obj, _keys = _setup_router(
        tmp_path, servers, tools=tools,
        decisions_responses=[
            _route_answers("ha_diag", 0.10),
            raw_screen_response,
            {"is_injection": {"noul": 0.0}},
        ],
        model_responses=[
            _gen_response(calls=[_call("homeassistant_diag__ha_get_logs")]),
            _gen_response(text="Diagnostic summary."),
        ],
        voice_id_enabled=True,
    )
    mcp_client.call_results[("homeassistant_diag", "ha_get_logs")] = {
        "ok": True,
        "server": "homeassistant_diag",
        "tool": "ha_get_logs",
        "untrusted_data": True,
        "content": raw_canary,
    }
    verify = AsyncMock(return_value=VoiceVerdict(
        True, "Alex", 0.9, 5.0, "matched", tier="high",
    ))
    result = await router.lookup(
        "Why did the synthetic heater not turn on?", room="living_room",
        alarm_allows=lambda: True, verify_speaker=verify, speaker_roles=ROLES,
    )
    assert result["ok"] is True
    assert result["answer"] == "Diagnostic summary."
    assert raw_canary not in repr(genai.models.calls[1]["contents"])
    parts = genai.models.calls[1]["contents"][-1].parts
    assert parts[0].function_response.name == "homeassistant_diag__ha_get_logs"
    assert parts[0].function_response.response == {
        "ok": False,
        "error": "External tool output was blocked by the safety filter.",
    }
    assert genai.decisions.calls[1]["input"] == raw_canary
    assert genai.decisions.calls[2]["input"] == "Diagnostic summary."


@pytest.mark.parametrize("final_screen_response", [
    {"is_injection": {"noul": 0.70}},
    RuntimeError("final diagnostic screen failure"),
])
async def test_homeassistant_diag_blocks_final_answer_and_screen_errors(
    tmp_path, final_screen_response,
):
    final_canary = "FINAL_DIAG_ANSWER_CANARY_NEVER_RETURNED"
    servers = {"homeassistant_diag": _diag_config()}
    tools = {"homeassistant_diag": (_tool("homeassistant_diag", "ha_get_logs"),)}
    router, mcp_client, genai, _settings_obj, _keys = _setup_router(
        tmp_path, servers, tools=tools,
        decisions_responses=[
            _route_answers("ha_diag", 0.10),
            {"is_injection": {"noul": 0.10}},
            final_screen_response,
        ],
        model_responses=[
            _gen_response(calls=[_call("homeassistant_diag__ha_get_logs")]),
            _gen_response(text=final_canary),
        ],
        voice_id_enabled=True,
    )
    mcp_client.call_results[("homeassistant_diag", "ha_get_logs")] = {
        "ok": True,
        "server": "homeassistant_diag",
        "tool": "ha_get_logs",
        "untrusted_data": True,
        "content": "Safe raw log output",
    }
    verify = AsyncMock(return_value=VoiceVerdict(
        True, "Alex", 0.9, 5.0, "matched", tier="high",
    ))
    result = await router.lookup(
        "Why did the synthetic heater not turn on?", room="living_room",
        alarm_allows=lambda: True, verify_speaker=verify, speaker_roles=ROLES,
    )
    assert result == {
        "ok": False,
        "restricted": True,
        "error": "External lookup output was blocked by the safety filter.",
    }
    assert final_canary not in repr(result)
    assert genai.decisions.calls[1]["input"] == "Safe raw log output"
    assert genai.decisions.calls[2]["input"] == final_canary
