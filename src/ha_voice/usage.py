"""Estimate Gemini Live spend from reported token counts, never from audio or text content."""

import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, Field, ValidationError

from .telemetry import TelemetryRecorder

log = logging.getLogger(__name__)
Modality = Literal["audio", "text", "visual"]
_MODALITIES: tuple[Modality, ...] = ("audio", "text", "visual")
_LEDGER_LOCK = threading.Lock()


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens."""

    audio_input: Decimal = Decimal("3")
    audio_cached: Decimal = Decimal("0.15")
    audio_output: Decimal = Decimal("12")
    text_input: Decimal = Decimal("0.75")
    text_cached: Decimal = Decimal("0.0375")
    text_output: Decimal = Decimal("4.50")
    visual_input: Decimal = Decimal("1")
    visual_cached: Decimal = Decimal("0.05")


DEFAULT_PRICING = Pricing()
_FLASH_LITE_PRICING = Pricing(
    audio_input=Decimal("0.30"), audio_cached=Decimal("0.03"), audio_output=Decimal("2.50"),
    text_input=Decimal("0.30"), text_cached=Decimal("0.03"), text_output=Decimal("2.50"),
    visual_input=Decimal("0.30"), visual_cached=Decimal("0.03"),
)
_HELIUM_PRICING = Pricing(
    audio_input=Decimal("1.50"), audio_cached=Decimal("0.075"), audio_output=Decimal("7.50"),
    text_input=Decimal("1.50"), text_cached=Decimal("0.075"), text_output=Decimal("7.50"),
    visual_input=Decimal("1.50"), visual_cached=Decimal("0.075"),
)
_DECISION_PRICING = Pricing(
    audio_input=Decimal("0.10"), audio_cached=Decimal("0.10"), audio_output=Decimal("0"),
    text_input=Decimal("0.10"), text_cached=Decimal("0.10"), text_output=Decimal("0"),
    visual_input=Decimal("0.10"), visual_cached=Decimal("0.10"),
)
MODEL_PRICING: dict[str, Pricing] = {
    **dict.fromkeys(("gemini-live-1", "gemini-4-live", "gemini-3.8-live"), DEFAULT_PRICING),
    "gemini-3.5-flash-lite": _FLASH_LITE_PRICING,
    "gemini-4-helium": _HELIUM_PRICING,
    "gemini-helium": _HELIUM_PRICING,
    "gemini-decision-2": _DECISION_PRICING,
    "gemini-decision-1": _DECISION_PRICING,
}


def _counts() -> dict[Modality, int]:
    return dict.fromkeys(_MODALITIES, 0)


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _count(value: Any) -> int:
    return max(0, value) if type(value) is int else 0


def _details(entries: Any, default: Modality) -> dict[Modality, int]:
    counts = _counts()
    for entry in entries or ():
        modality = _field(entry, "modality")
        name = str(getattr(modality, "value", modality)).upper()
        if name == "AUDIO":
            bucket: Modality = "audio"
        elif name == "TEXT":
            bucket = "text"
        elif name in {"IMAGE", "VIDEO"}:
            bucket = "visual"
        else:
            bucket = default
        counts[bucket] += _count(_field(entry, "token_count"))
    return counts


def _fill_missing(counts: dict[Modality, int], total: int, default: Modality) -> None:
    # Details can include reprocessed context not reflected in the top-level count.
    counts[default] += max(0, total - sum(counts.values()))


class SessionUsageRecord(BaseModel):
    started_at: AwareDatetime
    ended_at: AwareDatetime
    duration_s: float = Field(ge=0, allow_inf_nan=False)
    model: str
    usage_events: int = Field(ge=0)
    input_tokens: dict[Modality, int]
    cached_input_tokens: dict[Modality, int]
    tool_input_tokens: dict[Modality, int]
    output_tokens: dict[Modality, int]
    thoughts_tokens: int = Field(ge=0)
    cost_usd: Decimal = Field(ge=0, allow_inf_nan=False)
    cost_gbp: Decimal = Field(ge=0, allow_inf_nan=False)


class SessionUsageTracker:
    def __init__(self, model: str, usd_to_gbp: float = 0.79, *, default_modality: Modality = "audio"):
        self.model = model
        self._default_modality: Modality = default_modality
        self._pricing = MODEL_PRICING.get(model.rsplit("/", 1)[-1].casefold(), DEFAULT_PRICING)
        self._exchange = Decimal(str(usd_to_gbp))
        self.started_at = datetime.now(UTC)
        self._started = time.monotonic()
        self.events = 0
        self._inputs = _counts()
        self._cached = _counts()
        self._tools = _counts()
        self._outputs = _counts()
        self._thoughts = 0

    @property
    def duration_s(self) -> float:
        return time.monotonic() - self._started

    def record(self, usage_metadata: Any, *, telemetry: TelemetryRecorder | None = None) -> None:
        """Fold one usage event into constant-size, session-local counters."""
        data = usage_metadata
        default = self._default_modality
        prompt = _details(_field(data, "prompt_tokens_details"), default)
        cached_detail = _details(_field(data, "cache_tokens_details"), default)
        tools = _details(_field(data, "tool_use_prompt_tokens_details"), "text")
        response_details = _field(data, "response_tokens_details") or _field(data, "candidates_tokens_details")
        output = _details(response_details, default)
        prompt_total = _count(_field(data, "prompt_token_count"))
        if not any(prompt.values()):
            # Preserve known cache modalities even when only the prompt total is supplied.
            remaining = prompt_total or sum(cached_detail.values())
            for key in _MODALITIES:
                prompt[key] = min(cached_detail[key], remaining)
                remaining -= prompt[key]
            prompt[default] += remaining
        else:
            _fill_missing(prompt, prompt_total, default)
        cached = {key: min(prompt[key], cached_detail[key]) for key in _MODALITIES}
        unattributed_cache = max(0, _count(_field(data, "cached_content_token_count")) - sum(cached_detail.values()))
        for key in _MODALITIES:
            # In the absence of cache modality details, prefer audio, then any
            # remaining known prompt capacity. Never discount non-prompt tokens.
            extra = min(unattributed_cache, prompt[key] - cached[key])
            cached[key] += extra
            unattributed_cache -= extra
        _fill_missing(tools, _count(_field(data, "tool_use_prompt_token_count")), "text")
        response_total = _field(data, "response_token_count")
        if response_total is None:
            response_total = _field(data, "candidates_token_count")
        _fill_missing(output, _count(response_total), default)
        for key in _MODALITIES:
            self._inputs[key] += prompt[key] + tools[key]
            self._cached[key] += cached[key]
            self._tools[key] += tools[key]
            self._outputs[key] += output[key]
        thoughts = _count(_field(data, "thoughts_token_count"))
        self._thoughts += thoughts
        self.events += 1
        if telemetry is not None and telemetry.enabled:
            telemetry.emit("usage_delta", in_audio=prompt["audio"] + tools["audio"],
                           in_text=prompt["text"] + tools["text"], in_cached_text=cached["text"],
                           out_audio=output["audio"], out_text=output["text"], out_thoughts=thoughts)

    def finish(self) -> SessionUsageRecord:
        price = self._pricing
        full = self._inputs
        cached = self._cached
        output = self._outputs
        usd = (
            (full["audio"] - cached["audio"]) * price.audio_input + cached["audio"] * price.audio_cached
            + (full["text"] - cached["text"]) * price.text_input + cached["text"] * price.text_cached
            + (full["visual"] - cached["visual"]) * price.visual_input + cached["visual"] * price.visual_cached
            + output["audio"] * price.audio_output
            + (output["text"] + output["visual"] + self._thoughts) * price.text_output
        ) / 1_000_000
        return SessionUsageRecord(
            started_at=self.started_at, ended_at=datetime.now(UTC), duration_s=self.duration_s,
            model=self.model, usage_events=self.events, input_tokens=full.copy(), cached_input_tokens=cached.copy(),
            tool_input_tokens=self._tools.copy(), output_tokens=output.copy(), thoughts_tokens=self._thoughts,
            cost_usd=usd, cost_gbp=usd * self._exchange,
        )


@dataclass(frozen=True)
class UsageTotals:
    sessions: int
    cost_usd: Decimal
    cost_gbp: Decimal

    @classmethod
    def from_records(cls, records: list[SessionUsageRecord]) -> "UsageTotals":
        return cls(len(records), sum((r.cost_usd for r in records), Decimal(0)),
                   sum((r.cost_gbp for r in records), Decimal(0)))


@dataclass(frozen=True)
class UsageSummary:
    today: UsageTotals
    this_month: UsageTotals
    all_time: UsageTotals
    month: str
    monthly_credit_gbp: Decimal
    remaining_credit_pct: Decimal
    recent: tuple[SessionUsageRecord, ...]


def _duration(seconds: float) -> str:
    minutes, sec = divmod(int(seconds), 60)
    return f"{minutes}m {sec:02}s" if minutes else f"{sec}s"


def _modalities(counts: Mapping[Modality, int]) -> str:
    return " / ".join(f"{counts[key]:,} {key}" for key in _MODALITIES if counts.get(key)) or "0"


class UsageLedger:
    def __init__(self, path: Path):
        self.path = path

    def _load(self) -> list[SessionUsageRecord]:
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError, RecursionError):
            log.warning("Usage ledger could not be read; treating it as empty.")
            return []
        if not isinstance(rows, list):
            log.warning("Usage ledger has an invalid format; treating it as empty.")
            return []
        records = []
        for row in rows:
            try:
                records.append(SessionUsageRecord.model_validate(row))
            except ValidationError:
                continue
        return records

    def append(self, record: SessionUsageRecord) -> None:
        # Serialize in-process read/modify/write; replacement also protects readers in other processes.
        with _LEDGER_LOCK:
            records = self._load()
            records.append(record)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.path.parent, suffix=".usage-ledger.tmp", delete=False,
                ) as file:
                    temp = Path(file.name)
                    json.dump([r.model_dump(mode="json") for r in records], file, indent=2)
                    file.write("\n")
                os.replace(temp, self.path)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)

    def summarize(self, monthly_credit_gbp: float = 7.63, *, now: datetime | None = None) -> UsageSummary:
        records = self._load()
        date = (now if now is not None else datetime.now().astimezone()).date()
        month = date.strftime("%Y-%m")
        today, this_month = [], []
        for record in records:
            ended_date = record.ended_at.astimezone(now.tzinfo if now is not None else None).date()
            if ended_date == date:
                today.append(record)
            if (ended_date.year, ended_date.month) == (date.year, date.month):
                this_month.append(record)
        monthly = UsageTotals.from_records(this_month)
        credit = Decimal(str(monthly_credit_gbp))
        remaining = max(Decimal(0), (credit - monthly.cost_gbp) * 100 / credit) if credit > 0 else Decimal(0)
        conversational = [
            record for record in records if not record.model.rsplit("/", 1)[-1].casefold().startswith("gemini-decision-")
        ]
        recent = sorted(conversational or records, key=lambda record: record.ended_at, reverse=True)[:5]
        return UsageSummary(UsageTotals.from_records(today), monthly, UsageTotals.from_records(records),
                            month, credit, remaining, tuple(recent))

    def format_report(self, monthly_credit_gbp: float = 7.63) -> str:
        summary = self.summarize(monthly_credit_gbp)
        lines = ["Gemini usage & cost estimates"]
        for label, totals in (
            ("Today", summary.today), (f"This Month ({summary.month})", summary.this_month),
            ("All-Time", summary.all_time),
        ):
            lines.append(f"{label}: £{totals.cost_gbp:.4f} (${totals.cost_usd:.4f}) | {totals.sessions} session(s)")
        lines.append(f"Monthly credit: £{summary.this_month.cost_gbp:.4f} / £{summary.monthly_credit_gbp:.2f}"
                     f" | {summary.remaining_credit_pct:.1f}% remaining")
        lines.append("Recent Sessions (up to 5):")
        for record in summary.recent:
            date = record.ended_at.astimezone().strftime("%Y-%m-%d %H:%M")
            cost = f"£{record.cost_gbp:.4f} (${record.cost_usd:.4f})" if record.usage_events else "usage unavailable"
            lines.append(f"  {date} | {record.model!r} | {_duration(record.duration_s)} | {cost}")
        if not summary.recent:
            lines.append("  No sessions recorded.")
        return "\n".join(lines)


def format_session_cost(record: SessionUsageRecord, summary: UsageSummary | None) -> str:
    inputs = sum(record.input_tokens.values())
    cached_pct = sum(record.cached_input_tokens.values()) * 100 / inputs if inputs else 0
    thought = f" / {record.thoughts_tokens:,} thinking" if record.thoughts_tokens else ""
    estimate = f"${record.cost_usd:.4f} (£{record.cost_gbp:.4f})" if record.usage_events else "unavailable"
    month = "" if summary is None else f" | Month: £{summary.this_month.cost_gbp:.2f} / £{summary.monthly_credit_gbp:.2f}"
    return (f"Session Cost | {_duration(record.duration_s)} | In: {_modalities(record.input_tokens)} "
            f"({cached_pct:.0f}% cached) | Out: {_modalities(record.output_tokens)}{thought} | Est: {estimate}{month}")
