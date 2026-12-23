"""Signed OTA releases and local, offline A/B installation."""

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import shutil
import stat
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, BinaryIO

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from . import PROTOCOL_VERSION, __version__

MAX_OTA_WHEEL_BYTES = 25 * 1024 * 1024
OTA_RESTART_EXIT_CODE = 42
_MAX_MANIFEST_BYTES = 2048
_MAX_INSTALLED_BYTES = 128 * 1024 * 1024
_SLOTS = ("a", "b")


class OtaError(RuntimeError):
    """An OTA failure whose message is safe for the console."""


def parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str) or len(version) > 64 or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise OtaError("OTA versions must contain three numeric components.")
    major, minor, patch = version.split(".")
    return int(major), int(minor), int(patch)


@dataclass(frozen=True, slots=True)
class OtaManifest:
    version: str
    filename: str
    sha256: str
    size: int
    min_protocol: int
    created_at: str


def _validate_manifest(manifest: OtaManifest) -> OtaManifest:
    parse_version(manifest.version)
    if (not isinstance(manifest.filename, str) or len(manifest.filename) > 255
            or not re.fullmatch(r"[A-Za-z0-9._-]+\.whl", manifest.filename)):
        raise OtaError("Invalid OTA wheel filename.")
    if not isinstance(manifest.sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", manifest.sha256):
        raise OtaError("Invalid OTA wheel digest.")
    if type(manifest.size) is not int or not 1 <= manifest.size <= MAX_OTA_WHEEL_BYTES:
        raise OtaError("Invalid OTA wheel size.")
    if type(manifest.min_protocol) is not int or not 1 <= manifest.min_protocol <= 2**31 - 1:
        raise OtaError("Invalid OTA protocol version.")
    try:
        if datetime.fromisoformat(manifest.created_at).utcoffset() is None:
            raise ValueError
    except (ValueError, TypeError):
        raise OtaError("Invalid OTA creation timestamp.") from None
    return manifest


def _parse_manifest(raw: bytes) -> OtaManifest:
    if not 0 < len(raw) <= _MAX_MANIFEST_BYTES:
        raise OtaError("Invalid OTA manifest size.")
    try:
        fields = json.loads(raw.decode("utf-8"))
        return _validate_manifest(OtaManifest(**fields))
    except (ValueError, TypeError, RecursionError):
        raise OtaError("Invalid OTA manifest.") from None


def _fsync_directory(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write(path: Path, data: bytes) -> None:
    temp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".ota.tmp", delete=False) as file:
            temp = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        temp.replace(path)
        _fsync_directory(path.parent)
    except OSError:
        raise OtaError("Could not write OTA files.") from None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


@contextmanager
def open_ota_file(path: Path) -> Iterator[BinaryIO]:
    """Open a regular file without following a substituted symlink on POSIX."""
    try:
        if path.is_symlink() or not path.is_file():
            raise OSError
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(path, flags), "rb") as file:
            if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                raise OSError
            yield file
    except OSError:
        raise OtaError("Could not read an OTA file.") from None


def _read(path: Path, limit: int) -> bytes:
    with open_ota_file(path) as file:
        raw = file.read(limit + 1)
    if not 0 < len(raw) <= limit:
        raise OtaError("Invalid OTA file size.")
    return raw


def init_ota_keys(private_dir: Path, public_path: Path) -> tuple[Path, Path]:
    if private_dir.resolve().is_relative_to(public_path.parent.resolve()):
        raise OtaError("Keep the OTA private key outside the published OTA directory.")
    private_path = private_dir / "ota_signing.key"
    if any(path.exists() or path.is_symlink() for path in (private_path, public_path)):
        raise OtaError("OTA signing files already exist; refusing to replace them.")
    private_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = Ed25519PrivateKey.generate()
    _write(private_path, key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ))
    _write(public_path, key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
    ))
    return private_path, public_path


def build_ota_release(
    wheel_path: Path, private_key_path: Path, output_dir: Path, *, version: str,
    min_protocol: int = PROTOCOL_VERSION,
) -> OtaManifest:
    if private_key_path.resolve().is_relative_to(output_dir.resolve()):
        raise OtaError("Keep the OTA private key outside the published OTA directory.")
    if not re.fullmatch(r"[A-Za-z0-9._-]+\.whl", wheel_path.name):
        raise OtaError("Invalid OTA wheel filename.")
    payload = _read(wheel_path, MAX_OTA_WHEEL_BYTES)
    manifest = _validate_manifest(OtaManifest(
        version, wheel_path.name, hashlib.sha256(payload).hexdigest(), len(payload), min_protocol, datetime.now(UTC).isoformat(),
    ))
    try:
        key = serialization.load_pem_private_key(_read(private_key_path, 8192), password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        raise OtaError("Invalid OTA signing key.") from None
    if not isinstance(key, Ed25519PrivateKey):
        raise OtaError("OTA signing requires an Ed25519 key.")
    raw = json.dumps(asdict(manifest), sort_keys=True, separators=(",", ":")).encode("utf-8")
    _write(output_dir / manifest.filename, payload)
    _write(output_dir / "manifest.sig", base64.b64encode(key.sign(raw)))
    _write(output_dir / "manifest.json", raw)
    return manifest


def _check_wheel(manifest: OtaManifest, payload: bytes) -> None:
    if len(payload) != manifest.size or not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), manifest.sha256.lower()):
        raise OtaError("OTA wheel size or digest does not match the manifest.")


def _signature(value: str | bytes) -> bytes:
    try:
        if len(value) != 88:
            raise ValueError
        signature = base64.b64decode(value, validate=True)
        if len(signature) != 64:
            raise ValueError
        return signature
    except (ValueError, TypeError, binascii.Error):
        raise OtaError("Invalid OTA signature encoding.") from None


def _verify_manifest_signature(manifest_bytes: bytes, sig_b64: str | bytes, public_key_path: Path) -> None:
    if not 0 < len(manifest_bytes) <= _MAX_MANIFEST_BYTES:
        raise OtaError("Invalid OTA manifest size.")
    signature = _signature(sig_b64)
    try:
        key = serialization.load_pem_public_key(_read(public_key_path, 8192))
        if not isinstance(key, Ed25519PublicKey):
            raise OtaError("OTA verification requires an Ed25519 public key.")
        key.verify(signature, manifest_bytes)
    except (ValueError, InvalidSignature, UnsupportedAlgorithm):
        raise OtaError("OTA signature verification failed.") from None


def load_hub_ota_release(
    ota_dir: Path, *, public_key_path: Path | None = None,
) -> tuple[OtaManifest, bytes, bytes, Path] | None:
    signing_key = ota_dir / "ota_signing.key"
    if signing_key.exists() or signing_key.is_symlink():
        raise OtaError("A private signing key must not be present in the hub OTA directory.")
    manifest_path, sig_path = ota_dir / "manifest.json", ota_dir / "manifest.sig"
    if not manifest_path.exists() or not sig_path.exists():
        return None
    raw = _read(manifest_path, _MAX_MANIFEST_BYTES)
    sig = _read(sig_path, 128)
    key_path = public_key_path
    if key_path is None or not (key_path.exists() or key_path.is_symlink()):
        key_path = ota_dir / "ota_signing.pub"
    if key_path.exists() or key_path.is_symlink():
        _verify_manifest_signature(raw, sig, key_path)
    else:
        _signature(sig)
    manifest = _parse_manifest(raw)
    wheel = ota_dir / manifest.filename
    with open_ota_file(wheel) as file:
        if os.fstat(file.fileno()).st_size != manifest.size:
            raise OtaError("OTA wheel size does not match the manifest.")
        hasher = hashlib.sha256()
        while chunk := file.read(65_536):
            hasher.update(chunk)
        digest = hasher.hexdigest()
    if not hmac.compare_digest(digest, manifest.sha256.lower()):
        raise OtaError("OTA wheel digest does not match the manifest.")
    return manifest, raw, sig, wheel


def verify_ota_manifest(
    manifest_bytes: bytes, sig_b64: str, public_key_path: Path, *,
    current_version: str, protocol_version: int = PROTOCOL_VERSION,
) -> OtaManifest:
    _verify_manifest_signature(manifest_bytes, sig_b64, public_key_path)
    manifest = _parse_manifest(manifest_bytes)
    if parse_version(manifest.version) <= parse_version(current_version):
        raise OtaError("OTA downgrade or reinstall refused.")
    if manifest.min_protocol > protocol_version:
        raise OtaError("OTA requires a newer satellite protocol.")
    return manifest


def verify_ota_bundle(
    manifest_bytes: bytes, sig_b64: str, wheel_bytes: bytes, public_key_path: Path, *,
    current_version: str, protocol_version: int = PROTOCOL_VERSION,
) -> OtaManifest:
    manifest = verify_ota_manifest(
        manifest_bytes, sig_b64, public_key_path, current_version=current_version, protocol_version=protocol_version,
    )
    _check_wheel(manifest, wheel_bytes)
    return manifest


def _install_wheel(slot: Path, wheel: Path) -> None:
    target = slot / "site-packages"
    target.mkdir()
    try:
        with zipfile.ZipFile(wheel) as archive:
            members = archive.infolist()
            if len(members) > 8192 or sum(member.file_size for member in members) > _MAX_INSTALLED_BYTES:
                raise OtaError("OTA wheel expands beyond the installation limit.")
            for member in members:
                name = member.orig_filename
                parts = (name[:-1] if member.is_dir() else name).split("/")
                if ("\\" in name or ":" in name or any(
                    not part or part.endswith((".", " ")) or any(ord(char) < 32 for char in part)
                    for part in parts
                ) or stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFDIR, stat.S_IFREG)):
                    raise OtaError("Unsafe path or member in OTA wheel.")
                destination = target.joinpath(*parts)
                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as source, destination.open("xb") as output:
                        shutil.copyfileobj(source, output)
                        output.flush()
                        os.fsync(output.fileno())
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, NotImplementedError) as exc:
        if isinstance(exc, OtaError):
            raise
        raise OtaError("Could not install OTA wheel offline.") from None


class OtaSlotManager:
    def __init__(self, root: Path):
        self.root = root

    @property
    def state(self) -> dict[str, Any]:
        path = self.root / "state.json"
        if not path.exists() and not path.is_symlink():
            return {
                "active_slot": "a", "previous_slot": None, "pending_slot": None, "pending_version": None,
                "active_version": __version__, "healthy": True, "failed_versions": [], "boot_attempted": False,
            }
        try:
            state = json.loads(_read(path, 64 * 1024))
            if (not isinstance(state, dict) or state.get("active_slot") not in _SLOTS
                    or any(state.get(field) not in (*_SLOTS, None) for field in ("previous_slot", "pending_slot"))
                    or type(state.get("healthy")) is not bool or not isinstance(state.get("failed_versions"), list)):
                raise ValueError
            parse_version(state["active_version"])
            if state.get("pending_slot") is not None:
                parse_version(state["pending_version"])
                if state["pending_slot"] != state["active_slot"] or state.get("previous_slot") not in _SLOTS:
                    raise ValueError
            for version in state["failed_versions"]:
                parse_version(version)
            return state
        except (ValueError, KeyError, RecursionError):
            raise OtaError("Invalid OTA slot state.") from None

    def _save(self, state: dict[str, Any]) -> None:
        _write(self.root / "state.json", json.dumps(state, sort_keys=True).encode("utf-8"))

    def _point_to(self, slot: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root) as directory:
            link = Path(directory) / "current"
            try:
                link.symlink_to(Path("slots") / slot, target_is_directory=True)
            except OSError:
                if os.name != "nt":
                    raise
                _write(self.root / "current.slot", slot.encode("ascii"))
                (self.root / "current").unlink(missing_ok=True)
            else:
                link.replace(self.root / "current")
                (self.root / "current.slot").unlink(missing_ok=True)
                _fsync_directory(self.root)

    def _switch(self, previous: dict[str, Any], updated: dict[str, Any]) -> None:
        self._save(updated)
        try:
            self._point_to(updated["active_slot"])
        except (OSError, OtaError):
            self._save(previous)
            raise OtaError("Could not switch the OTA slot pointer.") from None

    def stage_and_activate(
        self, manifest: OtaManifest, wheel_bytes: bytes, *,
        install_fn: Callable[[Path, Path], None] | None = None,
    ) -> Path:
        _validate_manifest(manifest)
        _check_wheel(manifest, wheel_bytes)
        state = self.state
        version = parse_version(manifest.version)
        if any(version == parse_version(failed) for failed in state["failed_versions"]):
            raise OtaError("Version previously failed health check.")
        if state["pending_slot"] is not None or version <= parse_version(state["active_version"]):
            raise OtaError("OTA activation requires a newer version and no pending slot.")
        active = state["active_slot"]
        target = "b" if active == "a" else "a"
        slot = self.root / "slots" / target
        try:
            if slot.parent.is_symlink() or slot.is_symlink():
                raise OtaError("Unsafe OTA slot path.")
            if slot.exists():
                shutil.rmtree(slot)
            slot.mkdir(parents=True)
            wheel = slot / manifest.filename
            _write(wheel, wheel_bytes)
            _write(slot / "version.txt", manifest.version.encode("ascii"))
            (install_fn or _install_wheel)(slot, wheel)
            for directory, _, _ in os.walk(slot, topdown=False):
                _fsync_directory(Path(directory))
            _fsync_directory(slot.parent)
        except OtaError:
            raise
        except Exception:
            raise OtaError("Could not stage the OTA slot.") from None
        updated = {**state, "previous_slot": active, "active_slot": target, "pending_slot": target,
                   "pending_version": manifest.version, "healthy": False, "boot_attempted": False}
        self._switch(state, updated)
        return slot

    def confirm_healthy(self, version: str) -> None:
        state = self.state
        if state["pending_version"] not in (None, version) or parse_version(version) < parse_version(state["active_version"]):
            raise OtaError("Running version does not match the OTA slot.")
        if state["healthy"] and state["active_version"] == version:
            return
        self._save({**state, "active_version": version, "pending_slot": None, "pending_version": None,
                    "healthy": True, "boot_attempted": False})

    def rollback_if_unhealthy(self) -> bool:
        state = self.state
        if state["pending_slot"] is None or state["healthy"] or state["previous_slot"] is None:
            return False
        updated = {**state, "active_slot": state["previous_slot"], "previous_slot": None, "pending_slot": None,
                   "pending_version": None, "healthy": True, "boot_attempted": False,
                   "failed_versions": [*state["failed_versions"], state["pending_version"]]}
        self._switch(state, updated)
        return True

    def prepare_boot(self) -> bool:
        """Give a new slot one boot attempt; roll back on the next service start."""
        state = self.state
        if state["pending_slot"] is not None and not state["healthy"]:
            if state.get("boot_attempted"):
                return self.rollback_if_unhealthy()
            self._save({**state, "boot_attempted": True})
        # Repair a pointer left behind if power failed between atomic replacements.
        self._point_to(state["active_slot"])
        return False
