"""Wire framing and local trust material for the LAN satellite link."""

import asyncio
import hashlib
import hmac
import json
import logging
import re
import secrets
import ssl
import time
from collections.abc import Collection, Sequence
from datetime import UTC, datetime, timedelta
from ipaddress import ip_address
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from .policy import KNOWN_ROOMS, normalize_room

AUDIO_UP = 0x01
AUDIO_DOWN = 0x02
OTA_CHUNK = 0x03
AUDIO_ANNOUNCEMENT = 0x04
MAX_OTA_CHUNK = 32 * 1024
MAX_AUDIO_FRAME = 64 * 1024
MAX_AUDIO_PCM = (MAX_AUDIO_FRAME - 1) & ~1
MAX_CONTROL_FRAME = 4 * 1024

# Never pass WebSocket headers or control payloads through debug logging.
WIRE_LOGGER = logging.Logger("ha_voice.satellite_wire")
WIRE_LOGGER.disabled = True


def _validate_audio(direction: int, size: int) -> None:
    if type(direction) is not int or direction not in (AUDIO_UP, AUDIO_DOWN, AUDIO_ANNOUNCEMENT):
        raise ValueError("Unknown audio direction.")
    if not 0 < size <= MAX_AUDIO_PCM or size % 2:
        raise ValueError("Invalid PCM16 frame size.")


def pack_audio(direction: int, pcm: bytes) -> bytes:
    _validate_audio(direction, len(pcm))
    return bytes((direction,)) + pcm


def unpack_audio(frame: bytes) -> tuple[int, bytes]:
    if not frame:
        raise ValueError("Missing audio direction.")
    _validate_audio(frame[0], len(frame) - 1)
    return frame[0], frame[1:]


def pack_ota_chunk(chunk: bytes) -> bytes:
    if not 0 < len(chunk) <= MAX_OTA_CHUNK:
        raise ValueError("Invalid OTA chunk size.")
    return bytes((OTA_CHUNK,)) + chunk


def unpack_ota_chunk(frame: bytes) -> bytes:
    if not frame or frame[0] != OTA_CHUNK or not 1 < len(frame) <= 1 + MAX_OTA_CHUNK:
        raise ValueError("Invalid OTA chunk.")
    return frame[1:]


def encode_control(msg_type: str, **fields: Any) -> str:
    if not isinstance(msg_type, str) or not msg_type or "type" in fields:
        raise ValueError("Invalid control message type.")
    raw = json.dumps({"type": msg_type, **fields}, separators=(",", ":"), allow_nan=False)
    if len(raw) > MAX_CONTROL_FRAME:  # json.dumps uses ASCII escapes by default.
        raise ValueError("Control message too large.")
    return raw


def _reject_constant(_: str) -> None:
    raise ValueError("Non-finite control value.")


def decode_control(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str) or len(raw) > MAX_CONTROL_FRAME or len(raw.encode("utf-8")) > MAX_CONTROL_FRAME:
        raise ValueError("Invalid control message size.")
    try:
        result = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise ValueError("Invalid control JSON.") from None
    if not isinstance(result, dict):
        raise ValueError("Control message must be an object.")
    return result


def _atomic_write(path: Path, data: bytes, *, suffix: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp: Path | None = None
    try:
        # NamedTemporaryFile creates a private (0600) file on POSIX.
        with NamedTemporaryFile(dir=path.parent, suffix=suffix, delete=False) as file:
            temp = Path(file.name)
            file.write(data)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


class SatelliteRegistry:
    def __init__(
        self, path: Path = Path("data/satellites.json"), *, known_rooms: Collection[str] = KNOWN_ROOMS,
    ):
        self.path = path
        self._known_rooms = frozenset(known_rooms)
        self._cache: tuple[tuple[int, int, int, int] | None, dict[str, dict[str, str]]] = (None, {})
        self._snapshot: dict[str, dict[str, str]] | None = None
        self._snapshot_ts = 0.0
        self._refresh_gen = 0

    def _load(self, *, force_read: bool = False) -> dict[str, dict[str, str]]:
        try:
            key = None
            if not force_read:
                stat = self.path.stat()
                key = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino)
                cached_key, cached_entries = self._cache
                if key == cached_key:
                    return cached_entries
            entries = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if force_read:
                raise
            self._cache = (None, {})
            return {}
        except (ValueError, RecursionError):
            raise ValueError("Invalid satellite registry.") from None
        if not isinstance(entries, dict):
            raise ValueError("Invalid satellite registry.")
        clean: dict[str, dict[str, str]] = {}
        for room, entry in entries.items():
            if room != normalize_room(room, known_rooms=self._known_rooms) or not isinstance(entry, dict):
                raise ValueError("Invalid satellite registry entry.")
            digest, created_at = entry.get("token_sha256"), entry.get("created_at")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or not isinstance(created_at, str):
                raise ValueError("Invalid satellite registry entry.")
            clean[room] = {"token_sha256": digest, "created_at": created_at}
        if not force_read:
            self._cache = (key, clean)
        return clean

    async def refresh_async(self) -> None:
        started = time.monotonic()
        self._refresh_gen += 1
        gen = self._refresh_gen
        try:
            snapshot = await asyncio.to_thread(self._load, force_read=True)
        except (OSError, ValueError):
            if gen == self._refresh_gen:
                self.invalidate_snapshot()
            raise
        if gen == self._refresh_gen:
            self._snapshot = snapshot
            self._snapshot_ts = started

    def invalidate_snapshot(self) -> None:
        self._refresh_gen += 1
        self._snapshot = None
        self._snapshot_ts = 0.0

    def is_digest_valid_cached(self, room: str, token_sha256: str, *, max_age_s: float = 5.0) -> bool:
        if self._snapshot is None or time.monotonic() - self._snapshot_ts > max_age_s:
            return False
        entry = self._snapshot.get(room)
        try:
            return entry is not None and hmac.compare_digest(entry["token_sha256"], token_sha256)
        except TypeError:
            return False

    def authenticate_cached(self, token: str) -> str | None:
        if not token or self._snapshot is None:
            return None
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        matches = [room for room in self._snapshot if self.is_digest_valid_cached(room, digest)]
        return matches[0] if len(matches) == 1 else None

    def provision(self, room: str) -> str:
        room = normalize_room(room, known_rooms=self._known_rooms)
        entries = self._load().copy()
        token = secrets.token_urlsafe(32)
        entries[room] = {
            "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
            "created_at": datetime.now(UTC).isoformat(),
        }
        _atomic_write(self.path, json.dumps(entries, indent=2).encode("utf-8"), suffix=".satellites.tmp")
        self._cache = (None, {})
        self._refresh_gen += 1
        self._snapshot = entries
        self._snapshot_ts = time.monotonic()
        return token

    def is_digest_valid(self, room: str, token_sha256: str) -> bool:
        try:
            entry = self._load().get(room)
            return entry is not None and hmac.compare_digest(entry["token_sha256"], token_sha256)
        except (OSError, ValueError, TypeError):
            return False

    def authenticate(self, token: str) -> str | None:
        if not token:
            return None
        try:
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            entries = self._load()
        except (OSError, ValueError):
            return None
        matches = [room for room, entry in entries.items() if hmac.compare_digest(digest, entry["token_sha256"])]
        return matches[0] if len(matches) == 1 else None


def init_hub_tls(
    tls_dir: Path, *, san_ips: Sequence[str] = ("127.0.0.1",),
    san_dns: Sequence[str] = ("localhost",),
) -> tuple[Path, Path, Path]:
    """Generate a new CA and server identity; never silently replace existing trust."""
    ca_cert_path = tls_dir / "hub_ca.crt"
    ca_key_path = tls_dir.parent / "tls_ca" / "hub_ca.key"
    cert_path = tls_dir / "hub_server.crt"
    key_path = tls_dir / "hub_server.key"
    names: list[x509.GeneralName] = [x509.IPAddress(ip_address(ip)) for ip in san_ips]
    names.extend(x509.DNSName(name) for name in san_dns)
    if not names:
        raise ValueError("Specify at least one server IP or DNS name.")
    tls_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = tls_dir / ".initializing"
    lock.mkdir()
    written: list[Path] = []
    try:
        existing = (ca_cert_path, ca_key_path, cert_path, key_path, tls_dir / "hub_ca.key")
        if any(path.exists() or path.is_symlink() for path in existing):
            raise FileExistsError("Hub TLS files already exist; refusing to replace them.")
        ca_key_path.parent.mkdir(mode=0o700, exist_ok=True)
        ca_key = ec.generate_private_key(ec.SECP256R1())
        server_key = ec.generate_private_key(ec.SECP256R1())
        ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "HA Voice LAN CA")])
        server_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "HA Voice Hub")])
        now = datetime.now(UTC)

        def builder(subject: x509.Name, key: ec.EllipticCurvePrivateKey) -> x509.CertificateBuilder:
            return (
                x509.CertificateBuilder().subject_name(subject).issuer_name(ca_name).public_key(key.public_key())
                .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=5))
                .not_valid_after(now + timedelta(days=3 * 365))
            )

        ca_cert = (
            builder(ca_name, ca_key)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256())
        )
        server_cert = (
            builder(server_name, server_key)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.SubjectAlternativeName(names), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256())
        )
        for path, key in ((ca_key_path, ca_key), (key_path, server_key)):
            _atomic_write(path, key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
            ), suffix=".tls.tmp")
            written.append(path)
        for path, cert in ((ca_cert_path, ca_cert), (cert_path, server_cert)):
            _atomic_write(path, cert.public_bytes(serialization.Encoding.PEM), suffix=".tls.tmp")
            written.append(path)
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    finally:
        lock.rmdir()
    return ca_cert_path, cert_path, key_path


def make_server_ssl_context(cert_path: Path, key_path: Path) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(certfile=cert_path, keyfile=key_path)
    return context


def make_client_ssl_context(ca_cert_path: Path) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = True
    context.hostname_checks_common_name = False
    context.load_verify_locations(cafile=ca_cert_path)
    return context
