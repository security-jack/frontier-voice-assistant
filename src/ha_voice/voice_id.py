"""Local speaker profiles and single-worker, per-utterance verification."""

import asyncio
import hashlib
import json
import logging
import math
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from numpy.typing import NDArray

from .audio import MIC_RATE, is_voiced
from .config import VOICE_ID_MODEL_URL, VOICE_ID_WINDOW_S, Settings

log = logging.getLogger(__name__)
Embedding = NDArray[np.float32]
_MAX_MODEL_BYTES = 100_000_000
_DOWNLOAD_TIMEOUT_S = 120
_ROLLING_BYTES = round(VOICE_ID_WINDOW_S * MIC_RATE) * 2
_RESCORE_BYTES = MIC_RATE * 2
_ACTION_RESCORE_BYTES = round(0.4 * MIC_RATE) * 2
_MAX_PROFILE_SAMPLES = 16


def _https_url(url: str | httpx.URL) -> httpx.URL:
    parsed = httpx.URL(url)
    if parsed.scheme != "https" or not parsed.host or parsed.userinfo:
        raise ValueError("Speaker model downloads require HTTPS without URL credentials.")
    return parsed


def _check_model(path: Path, sha256: str | None) -> None:
    if not 0 < path.stat().st_size <= _MAX_MODEL_BYTES:
        raise ValueError("Cached speaker model has an invalid size.")
    if sha256 is not None:
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != sha256.lower():
                raise ValueError("Cached speaker model SHA-256 mismatch.")


async def ensure_model(
    path: Path, url: str = VOICE_ID_MODEL_URL,
    *, sha256: str | None = None, transport: httpx.AsyncBaseTransport | None = None,
) -> Path:
    target = _https_url(url)
    if path.is_file():
        await asyncio.to_thread(_check_model, path, sha256)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp: Path | None = None
    try:
        log.info("Downloading speaker embedding model: %s", path.name)
        async with asyncio.timeout(_DOWNLOAD_TIMEOUT_S), httpx.AsyncClient(
            follow_redirects=False, timeout=15, trust_env=False, transport=transport,
            headers={"Accept-Encoding": "identity"},
        ) as client:
            for _ in range(6):
                async with client.stream("GET", target) as response:
                    if response.is_redirect and "location" in response.headers:
                        target = _https_url(target.join(response.headers["location"]))
                        continue
                    response.raise_for_status()
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        raise ValueError("Compressed speaker model downloads are not supported.")
                    length = response.headers.get("content-length")
                    if length is not None and not 0 < int(length) <= _MAX_MODEL_BYTES:
                        raise ValueError("Speaker model has an invalid download size.")
                    count = 0
                    next_report = 10 * 1024**2
                    digest = hashlib.sha256()
                    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as file:
                        temp = Path(file.name)
                        async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                            count += len(chunk)
                            if count > _MAX_MODEL_BYTES:
                                raise ValueError("Speaker model exceeded the download limit.")
                            file.write(chunk)
                            if sha256 is not None:
                                digest.update(chunk)
                            if count >= next_report:
                                log.info("Speaker model download: %.1f MiB", count / 1024**2)
                                next_report = count + 10 * 1024**2
                    if not count:
                        raise ValueError("Empty speaker model download.")
                    if sha256 is not None and digest.hexdigest() != sha256.lower():
                        raise ValueError("Downloaded speaker model SHA-256 mismatch.")
                    temp.replace(path)
                    break
            else:
                raise ValueError("Too many speaker model redirects.")
        log.info("Speaker model ready: %s (%.1f MiB)", path.name, count / 1024**2)
        return path
    except httpx.HTTPError:
        raise ValueError("Speaker model download failed.") from None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _normalize(value: Any) -> Embedding:
    embedding = np.asarray(value, dtype=np.float32)
    norm = float(np.linalg.norm(embedding))
    if embedding.ndim != 1 or not math.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid speaker embedding.")
    return (embedding / norm).astype(np.float32, copy=False)


def _cosine(left: Embedding, right: Embedding) -> float:
    return float(np.clip(np.dot(left, right), -1, 1))


@dataclass(frozen=True, slots=True)
class _Profile:
    embeddings: tuple[Embedding, ...]
    centroid: Embedding
    created_at: str


class VoiceProfileStore:
    def __init__(self, path: Path, model_name: str):
        self.path = path
        self.model_name = model_name
        self._profiles: dict[str, _Profile] = {}
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                return
            data = json.loads(text)
            if data == {}:
                return
            if data["model_name"] != model_name:
                raise ValueError("Voiceprints use a different embedding model.")
            for name, profile in data["speakers"].items():
                self._profiles[name] = self._profile(profile["embeddings"], profile["created_at"])
            if len({profile.centroid.size for profile in self._profiles.values()}) > 1:
                raise ValueError("Inconsistent voiceprint dimensions.")

    @staticmethod
    def _profile(values: Sequence[Any], created_at: str) -> _Profile:
        embeddings = tuple(_normalize(value) for value in values)
        return _Profile(embeddings, _normalize(np.stack(embeddings).mean(axis=0)), created_at)

    @property
    def enrolled(self) -> bool:
        return bool(self._profiles)

    def sample_count(self, name: str) -> int:
        profile = self._profiles.get(name.strip())
        return len(profile.embeddings) if profile is not None else 0

    def enroll(self, name: str, embeddings: Sequence[Embedding], *, append: bool = False) -> float:
        name = name.strip()
        if not name or not name.isprintable() or not embeddings:
            raise ValueError("Provide a printable speaker name and at least one embedding.")
        samples = tuple(_normalize(sample) for sample in embeddings)
        dimension = samples[0].size
        if any(sample.size != dimension for sample in samples) or any(
            p.centroid.size != dimension for p in self._profiles.values()
        ):
            raise ValueError("Voiceprint dimensions differ from existing enrollment.")
        existing = self._profiles.get(name) if append else None
        stored = ((existing.embeddings if existing is not None else ()) + samples)[-_MAX_PROFILE_SAMPLES:]
        created_at = existing.created_at if existing is not None else datetime.now(UTC).isoformat()
        profile = _Profile(stored, _normalize(np.stack(stored).mean(axis=0)), created_at)
        profiles = {**self._profiles, name: profile}
        data = {
            "model_name": self.model_name,
            "speakers": {
                speaker: {
                    "embeddings": [sample.tolist() for sample in p.embeddings],
                    "centroid": p.centroid.tolist(),
                    "created_at": p.created_at,
                }
                for speaker, p in profiles.items()
            },
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.path.parent, suffix=".voiceprint.tmp", delete=False
        ) as file:
            temp = Path(file.name)
        try:
            temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)
        self._profiles = profiles
        pairs = [
            _cosine(left, right)
            for index, left in enumerate(samples)
            for right in samples[index + 1:]
        ]
        return sum(pairs) / len(pairs) if pairs else 1.0

    def match(self, embedding: Embedding) -> tuple[str | None, float]:
        if not self._profiles:
            return None, 0.0
        query = _normalize(embedding)

        def score(profile: _Profile) -> float:
            centroid_score = _cosine(query, profile.centroid)
            if len(profile.embeddings) < 4:
                return centroid_score
            best, second = sorted((_cosine(query, sample) for sample in profile.embeddings), reverse=True)[:2]
            return max(centroid_score, (best + second) / 2)

        return max(
            ((name, score(profile)) for name, profile in self._profiles.items()),
            key=lambda result: result[1],
        )


class SherpaExtractor:
    def __init__(self, path: Path, threads: int):
        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(path), num_threads=threads, provider="cpu", debug=False,
        )
        if not config.validate():
            raise ValueError("Invalid speaker embedding model configuration.")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def __call__(self, pcm: bytes) -> Embedding:
        waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        stream = self._extractor.create_stream()
        stream.accept_waveform(MIC_RATE, waveform)
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise ValueError("Not enough audio for speaker embedding.")
        return _normalize(self._extractor.compute(stream))


@dataclass(frozen=True, slots=True)
class VoiceVerdict:
    verified: bool
    speaker: str | None
    score: float
    elapsed_ms: float
    reason: str
    audio_ms: float = 0.0
    tier: str = "none"


class ParallelVoiceVerifier:
    """Turn state belongs to the event loop; only inference runs on the worker."""

    def __init__(self, settings: Settings, store: VoiceProfileStore, extract: Callable[[bytes], Embedding]):
        self._settings = settings
        self._store = store
        self._extract = extract
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-id")
        self._future: Future[VoiceVerdict] | None = None
        self._buffer = bytearray()
        self._chunks: list[tuple[float, bytes]] = []
        self._generation = 0
        self._target_bytes = min(_ROLLING_BYTES, math.ceil(settings.voice_id_min_speech_s * MIC_RATE) * 2)
        self._closed = False
        self._new_voiced_bytes = 0
        self._last_voiced_ts: float | None = None
        self.verdict_timestamp: float | None = None
        self._grace_speaker: str | None = None
        self._grace_until = 0.0

    def clear_grace(self) -> None:
        self._grace_speaker = None
        self._grace_until = 0.0

    def active_grace_speaker(self, now: float | None = None) -> str | None:
        if self._settings.voice_id_grace_seconds > 0 and self._grace_speaker is not None:
            if (time.monotonic() if now is None else now) < self._grace_until:
                return self._grace_speaker
        return None

    @property
    def buffer_seconds(self) -> float:
        return len(self._buffer) / (2 * MIC_RATE)

    @property
    def voiced_since_last_score_s(self) -> float:
        return self._new_voiced_bytes / (2 * MIC_RATE)

    def feed_pcm16(
        self, pcm_bytes: bytes, *, voiced: bool | None = None, captured_ts: float | None = None,
    ) -> None:
        if self._closed or not self._store.enrolled:
            return
        if voiced is None:
            voiced = is_voiced(pcm_bytes, self._settings.voice_id_vad_rms)
        if voiced and pcm_bytes:
            ts = time.monotonic() if captured_ts is None else captured_ts
            self._last_voiced_ts = ts
            clipped = pcm_bytes[-_ROLLING_BYTES:]
            self._buffer.extend(clipped)
            self._chunks.append((ts, clipped))
            if len(self._buffer) > _ROLLING_BYTES:
                del self._buffer[:-_ROLLING_BYTES]
            cutoff = ts - VOICE_ID_WINDOW_S
            while len(self._chunks) > 1 and self._chunks[0][0] < cutoff:
                self._chunks.pop(0)
            self._new_voiced_bytes += len(pcm_bytes)
            if self._future is None and self._new_voiced_bytes >= self._target_bytes:
                self._schedule(self._target_bytes)
            elif self._future is not None and self._new_voiced_bytes >= _RESCORE_BYTES:
                # Don't mix the earlier speaker into the new decision. The prior result
                # becomes ineligible as soon as enough fresh speech needs another score.
                self._schedule(min(self._new_voiced_bytes, _ROLLING_BYTES))

    def _schedule(self, size: int) -> None:
        if self._future is not None:
            self._future.cancel()  # Drop queued superseded work; at most one older inference can be running.
        self.verdict_timestamp = self._last_voiced_ts
        self._new_voiced_bytes = 0
        self._future = self._executor.submit(self._score, bytes(self._buffer[-size:]))

    def _score(self, audio: bytes) -> VoiceVerdict:
        start = time.perf_counter()
        audio_ms = len(audio) * 1000 / (2 * MIC_RATE)
        try:
            name, score = self._store.match(self._extract(audio))
            verified = name is not None and score >= self._settings.voice_id_threshold
            return VoiceVerdict(verified, name, score, (time.perf_counter() - start) * 1000,
                                "matched" if verified else "no_match", audio_ms=audio_ms,
                                tier="high" if verified else "none")
        except Exception:
            log.warning("Speaker embedding inference failed.")
            return VoiceVerdict(False, None, 0.0, (time.perf_counter() - start) * 1000, "inference_error", audio_ms)

    def completed_verdict(self) -> VoiceVerdict | None:
        future = self._future
        if self._closed:
            return VoiceVerdict(False, None, 0.0, 0.0, "closed")
        if future is None or not future.done():
            return None
        if self._verdict_expired():
            return VoiceVerdict(False, None, 0.0, 0.0, "stale")
        return future.result()

    def _verdict_expired(self) -> bool:
        ts = self.verdict_timestamp
        return ts is None or time.monotonic() - ts >= self._settings.voice_id_max_verdict_age_s

    def reset_turn(self, *, keep_recent_s: float = 0.0) -> None:
        self._generation += 1
        if self._future is not None:
            self._future.cancel()
        self._future = None
        self.verdict_timestamp = None
        if keep_recent_s > 0 and self._chunks:
            now = time.monotonic()
            recent = [(ts, data) for ts, data in self._chunks if now - ts <= keep_recent_s]
            self._chunks = recent
            self._buffer = bytearray(b"".join(data for _, data in recent)[-_ROLLING_BYTES:])
            self._new_voiced_bytes = len(self._buffer)
            self._last_voiced_ts = recent[-1][0] if recent else None
        else:
            self._chunks.clear()
            self._buffer.clear()
            self._new_voiced_bytes = 0
            self._last_voiced_ts = None

    def _apply_policy(
        self, verdict: VoiceVerdict, *, require_high_tier: bool, now: float | None = None,
    ) -> VoiceVerdict:
        # Policy runs on the event loop, not on the embedding worker.
        ts = time.monotonic() if now is None else now
        if verdict.verified:
            if self._settings.voice_id_grace_seconds > 0 and verdict.speaker:
                self._grace_speaker = verdict.speaker
                self._grace_until = ts + self._settings.voice_id_grace_seconds
            return verdict if verdict.tier == "high" else replace(verdict, tier="high")
        if verdict.reason == "no_match":
            grace_speaker = self.active_grace_speaker(ts)
            if (grace_speaker is not None and verdict.speaker == grace_speaker
                    and verdict.score >= self._settings.voice_id_grace_threshold):
                if require_high_tier:
                    return replace(verdict, reason="requires_high_confidence", tier="none")
                # A grace match must not extend the window.
                return replace(verdict, verified=True, reason="grace_matched", tier="grace")
        return verdict

    async def verify_for_action(
        self, timeout_s: float | None = None, *, require_high_tier: bool = False,
    ) -> VoiceVerdict:
        if self._closed:
            return VoiceVerdict(False, None, 0.0, 0.0, "closed")
        if not self._store.enrolled:
            return VoiceVerdict(False, None, 0.0, 0.0, "not_enrolled")
        if self._future is None:
            min_audio_s = (
                self._settings.voice_id_grace_min_audio_s
                if not require_high_tier and self.active_grace_speaker() is not None else 0.6
            )
            if len(self._buffer) < round(min_audio_s * MIC_RATE) * 2:
                return VoiceVerdict(False, None, 0.0, 0.0, "insufficient_audio")
            self._schedule(len(self._buffer))
        generation = self._generation
        start = time.perf_counter()
        timeout = timeout_s if timeout_s is not None else self._settings.voice_id_wait_timeout_s
        try:
            async with asyncio.timeout(timeout):
                while generation == self._generation and self._future is not None:
                    # Re-score on the full rolling voiced window (up to 3.5 s) so ResNet34
                    # gets maximum acoustic context (~23 ms) rather than a tiny fragment.
                    if self._new_voiced_bytes >= _ACTION_RESCORE_BYTES:
                        self._schedule(min(len(self._buffer), _ROLLING_BYTES))
                    future = self._future
                    ready = self.completed_verdict()
                    if ready is not None:
                        return self._apply_policy(ready, require_high_tier=require_high_tier)
                    try:
                        await asyncio.shield(asyncio.wrap_future(future))
                    except asyncio.CancelledError:
                        task = asyncio.current_task()
                        if task is not None and task.cancelling():
                            raise
                        # A queued score was superseded by a newer sample.
        except TimeoutError:
            return VoiceVerdict(False, None, 0.0, (time.perf_counter() - start) * 1000, "timeout")
        return VoiceVerdict(False, None, 0.0, 0.0, "closed" if self._closed else "turn_changed")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.clear_grace()
        self.reset_turn()
        self._executor.shutdown(wait=False, cancel_futures=True)


async def create_verifier(settings: Settings) -> ParallelVoiceVerifier:
    store = VoiceProfileStore(settings.voiceprints_path, settings.voice_id_model_path.name)
    if not store.enrolled:
        log.warning("No voiceprints enrolled; voice actions %s.",
                    "are locked" if settings.voice_id_require_enrolled or not settings.ha_dry_run
                    else "are locked except for simulated HA writes")

        def extract(_: bytes) -> Embedding:
            raise ValueError("No voiceprints enrolled.")
        return ParallelVoiceVerifier(settings, store, extract)
    path = await ensure_model(
        settings.voice_id_model_path, settings.voice_id_model_url, sha256=settings.voice_id_model_sha256,
    )
    sherpa = await asyncio.to_thread(SherpaExtractor, path, settings.voice_id_threads)
    return ParallelVoiceVerifier(settings, store, sherpa)
