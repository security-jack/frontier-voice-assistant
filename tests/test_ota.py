import asyncio
import base64
import hashlib
import io
import json
import os
import stat
import sys
import time
import zipfile
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from pydantic import ValidationError
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.protocol import State

from ha_voice import PROTOCOL_VERSION, __version__, cli, hub_server, ota, satellite_client
from ha_voice.config import Settings
from ha_voice.hub_server import VoiceHubServer, _Connection
from ha_voice.ota import (
    MAX_OTA_WHEEL_BYTES, OTA_RESTART_EXIT_CODE, OtaError, OtaManifest, OtaSlotManager,
    build_ota_release, init_ota_keys, load_hub_ota_release, verify_ota_bundle,
)
from ha_voice.satellite_client import SatelliteClient
from ha_voice.satellite_protocol import (
    MAX_AUDIO_FRAME, MAX_OTA_CHUNK, WIRE_LOGGER, SatelliteRegistry, decode_control,
    encode_control, init_hub_tls, make_client_ssl_context, make_server_ssl_context,
    pack_ota_chunk,
)


class _StopLink(Exception):
    pass


def _wheel_bytes(*, size: int | None = None, marker: bytes = b"__version__ = '0.2.0'\n") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("ha_voice/__init__.py", marker)
        if size is not None:
            pattern = bytes(range(256))
            archive.writestr("ha_voice/blob.bin", (pattern * (size // len(pattern) + 1))[:size])
    return buffer.getvalue()


def _zip_with_member(name: str, data: bytes = b"evil", *, mode: int | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
        if mode is not None:
            info.external_attr = mode << 16
        archive.writestr(info, data)
    return buffer.getvalue()


def _manifest(
    version: str, wheel: bytes, *, filename: str | None = None, min_protocol: int = PROTOCOL_VERSION,
) -> OtaManifest:
    return OtaManifest(
        version,
        filename or f"ha_voice-{version}-py3-none-any.whl",
        hashlib.sha256(wheel).hexdigest(),
        len(wheel),
        min_protocol,
        "2026-01-01T00:00:00+00:00",
    )


def _sign_manifest(private_key_path: Path, manifest: OtaManifest) -> tuple[bytes, str]:
    raw = json.dumps(asdict(manifest), sort_keys=True, separators=(",", ":")).encode("utf-8")
    key = serialization.load_pem_private_key(private_key_path.read_bytes(), password=None)
    assert isinstance(key, Ed25519PrivateKey)
    return raw, base64.b64encode(key.sign(raw)).decode("ascii")


def _current_slot(root: Path) -> str:
    current = root / "current"
    if current.is_symlink():
        return Path(os.readlink(current)).name
    return (root / "current.slot").read_text(encoding="ascii")


async def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Condition was not met before timeout.")
        await asyncio.sleep(0.005)


def _build_release(
    tmp_path: Path, *, ota_dir: Path, version: str = "0.2.0", wheel: bytes | None = None,
    min_protocol: int = PROTOCOL_VERSION,
) -> tuple[OtaManifest, Path]:
    wheel = _wheel_bytes() if wheel is None else wheel
    private_dir = tmp_path / "ota_keys"
    public_path = tmp_path / "ota_pub" / "ota_signing.pub"
    if not (private_dir / "ota_signing.key").exists():
        init_ota_keys(private_dir, public_path)
    wheels = tmp_path / "wheels"
    wheels.mkdir(parents=True, exist_ok=True)
    wheel_path = wheels / f"ha_voice-{version}-py3-none-any.whl"
    wheel_path.write_bytes(wheel)
    manifest = build_ota_release(
        wheel_path, private_dir / "ota_signing.key", ota_dir, version=version, min_protocol=min_protocol,
    )
    return manifest, public_path


# ---------------------------------------------------------------------------
# Ed25519 key generation, release signing, verification and hub loading
# ---------------------------------------------------------------------------


def test_init_ota_keys_generates_ed25519_keypair_and_refuses_replacement(tmp_path):
    private_dir = tmp_path / "keys"
    public_path = tmp_path / "published" / "ota_signing.pub"
    private_path, returned_public = init_ota_keys(private_dir, public_path)
    assert private_path == private_dir / "ota_signing.key"
    assert returned_public == public_path
    private_key = serialization.load_pem_private_key(private_path.read_bytes(), password=None)
    public_key = serialization.load_pem_public_key(public_path.read_bytes())
    assert isinstance(private_key, Ed25519PrivateKey)
    assert isinstance(public_key, Ed25519PublicKey)
    message = b"ota-signing-smoke-test"
    signature = private_key.sign(message)
    public_key.verify(signature, message)
    assert not list(tmp_path.rglob("*.ota.tmp"))
    with pytest.raises(OtaError, match="already exist"):
        init_ota_keys(private_dir, public_path)


@pytest.mark.parametrize("private_subdir", ["", "keys"])
def test_init_ota_keys_refuses_private_dir_inside_published_ota_dir(tmp_path, private_subdir):
    ota_dir = tmp_path / "ota"
    private_dir = ota_dir / private_subdir if private_subdir else ota_dir
    with pytest.raises(OtaError, match="outside the published OTA directory"):
        init_ota_keys(private_dir, ota_dir / "ota_signing.pub")
    assert not (private_dir / "ota_signing.key").exists()
    assert not (ota_dir / "ota_signing.pub").exists()


def test_build_ota_release_and_verify_bundle_happy_path(tmp_path):
    wheel = _wheel_bytes()
    ota_dir = tmp_path / "hub_ota"
    manifest, public_path = _build_release(tmp_path, ota_dir=ota_dir, version="0.2.0", wheel=wheel)
    raw = (ota_dir / "manifest.json").read_bytes()
    signature = (ota_dir / "manifest.sig").read_text(encoding="ascii")
    verified = verify_ota_bundle(raw, signature, wheel, public_path, current_version="0.1.0")
    assert verified == manifest
    assert verified.version == "0.2.0"
    assert verified.filename == "ha_voice-0.2.0-py3-none-any.whl"
    assert verified.sha256 == hashlib.sha256(wheel).hexdigest()
    assert verified.size == len(wheel)
    assert verified.min_protocol == PROTOCOL_VERSION
    assert (ota_dir / manifest.filename).read_bytes() == wheel
    assert len(base64.b64decode(signature.encode("ascii"), validate=True)) == 64


def test_verify_ota_bundle_rejects_modified_manifest_bytes(tmp_path):
    wheel = _wheel_bytes()
    ota_dir = tmp_path / "hub_ota"
    _, public_path = _build_release(tmp_path, ota_dir=ota_dir, version="0.2.0", wheel=wheel)
    raw = (ota_dir / "manifest.json").read_bytes()
    signature = (ota_dir / "manifest.sig").read_text(encoding="ascii")
    tampered = raw.replace(b"0.2.0", b"0.2.1")
    assert tampered != raw
    with pytest.raises(OtaError, match="signature verification failed"):
        verify_ota_bundle(tampered, signature, wheel, public_path, current_version="0.1.0")


def test_verify_ota_bundle_rejects_wrong_public_key(tmp_path):
    wheel = _wheel_bytes()
    ota_dir = tmp_path / "hub_ota"
    _, public_path = _build_release(tmp_path, ota_dir=ota_dir, version="0.2.0", wheel=wheel)
    other_keys = tmp_path / "other_keys"
    other_public = tmp_path / "other_pub" / "ota_signing.pub"
    init_ota_keys(other_keys, other_public)
    raw = (ota_dir / "manifest.json").read_bytes()
    signature = (ota_dir / "manifest.sig").read_text(encoding="ascii")
    assert public_path != other_public
    with pytest.raises(OtaError, match="signature verification failed"):
        verify_ota_bundle(raw, signature, wheel, other_public, current_version="0.1.0")


def test_verify_ota_bundle_rejects_modified_wheel(tmp_path):
    wheel = _wheel_bytes()
    ota_dir = tmp_path / "hub_ota"
    _, public_path = _build_release(tmp_path, ota_dir=ota_dir, version="0.2.0", wheel=wheel)
    raw = (ota_dir / "manifest.json").read_bytes()
    signature = (ota_dir / "manifest.sig").read_text(encoding="ascii")
    tampered = bytearray(wheel)
    tampered[len(tampered) // 2] ^= 0x01
    with pytest.raises(OtaError, match="size or digest does not match"):
        verify_ota_bundle(raw, signature, bytes(tampered), public_path, current_version="0.1.0")


@pytest.mark.parametrize(("release_version", "current_version"), [
    ("0.1.0", "0.1.0"),
    ("0.0.9", "0.1.0"),
    ("0.2.0", "0.2.0"),
])
def test_verify_ota_bundle_rejects_downgrade_and_reinstall(tmp_path, release_version, current_version):
    wheel = _wheel_bytes()
    ota_dir = tmp_path / "hub_ota"
    _, public_path = _build_release(tmp_path, ota_dir=ota_dir, version=release_version, wheel=wheel)
    raw = (ota_dir / "manifest.json").read_bytes()
    signature = (ota_dir / "manifest.sig").read_text(encoding="ascii")
    with pytest.raises(OtaError, match="downgrade or reinstall refused"):
        verify_ota_bundle(raw, signature, wheel, public_path, current_version=current_version)


def test_verify_ota_bundle_rejects_unsupported_min_protocol(tmp_path):
    wheel = _wheel_bytes()
    ota_dir = tmp_path / "hub_ota"
    manifest, public_path = _build_release(
        tmp_path, ota_dir=ota_dir, version="0.2.0", wheel=wheel, min_protocol=2,
    )
    raw = (ota_dir / "manifest.json").read_bytes()
    signature = (ota_dir / "manifest.sig").read_text(encoding="ascii")
    with pytest.raises(OtaError, match="newer satellite protocol"):
        verify_ota_bundle(
            raw, signature, wheel, public_path, current_version="0.1.0", protocol_version=1,
        )
    assert verify_ota_bundle(
        raw, signature, wheel, public_path, current_version="0.1.0", protocol_version=2,
    ) == manifest


def test_verify_ota_bundle_rejects_path_traversal_filename_and_oversized_manifest(tmp_path):
    private_dir = tmp_path / "ota_keys"
    public_path = tmp_path / "ota_pub" / "ota_signing.pub"
    init_ota_keys(private_dir, public_path)
    wheel = _wheel_bytes()
    digest = hashlib.sha256(wheel).hexdigest()
    common = {"version": "0.2.0", "sha256": digest, "min_protocol": 1,
              "created_at": "2026-01-01T00:00:00+00:00"}
    traversal = OtaManifest(filename="../evil.whl", size=len(wheel), **common)
    raw, signature = _sign_manifest(private_dir / "ota_signing.key", traversal)
    with pytest.raises(OtaError, match="Invalid OTA wheel filename"):
        verify_ota_bundle(raw, signature, wheel, public_path, current_version="0.1.0")

    oversized = OtaManifest(
        filename="ha_voice-0.2.0-py3-none-any.whl", size=MAX_OTA_WHEEL_BYTES + 1, **common,
    )
    raw, signature = _sign_manifest(private_dir / "ota_signing.key", oversized)
    with pytest.raises(OtaError, match="Invalid OTA wheel size"):
        verify_ota_bundle(raw, signature, wheel, public_path, current_version="0.1.0")


def test_build_ota_release_rejects_oversized_and_invalid_wheel_names(tmp_path, monkeypatch):
    private_dir = tmp_path / "ota_keys"
    public_path = tmp_path / "ota_pub" / "ota_signing.pub"
    init_ota_keys(private_dir, public_path)
    ota_dir = tmp_path / "hub_ota"
    monkeypatch.setattr(ota, "MAX_OTA_WHEEL_BYTES", 128)
    oversized = tmp_path / "oversized.whl"
    oversized.write_bytes(b"x" * 129)
    with pytest.raises(OtaError, match="Invalid OTA file size"):
        build_ota_release(oversized, private_dir / "ota_signing.key", ota_dir, version="0.2.0")
    invalid_name = tmp_path / "bad name.whl"
    invalid_name.write_bytes(b"x")
    with pytest.raises(OtaError, match="Invalid OTA wheel filename"):
        build_ota_release(invalid_name, private_dir / "ota_signing.key", ota_dir, version="0.2.0")


def test_build_ota_release_refuses_private_key_inside_output_dir(tmp_path):
    private_dir = tmp_path / "ota_keys"
    public_path = tmp_path / "ota_pub" / "ota_signing.pub"
    init_ota_keys(private_dir, public_path)
    wheel_path = tmp_path / "ha_voice-0.2.0-py3-none-any.whl"
    wheel_path.write_bytes(_wheel_bytes())
    with pytest.raises(OtaError, match="outside the published OTA directory"):
        build_ota_release(wheel_path, private_dir / "ota_signing.key", private_dir, version="0.2.0")


def test_load_hub_ota_release_returns_none_when_no_release_exists(tmp_path):
    assert load_hub_ota_release(tmp_path / "missing_ota") is None
    partial = tmp_path / "partial_ota"
    partial.mkdir()
    (partial / "manifest.json").write_bytes(b"{}")
    assert load_hub_ota_release(partial) is None


def test_load_hub_ota_release_refuses_private_signing_key_in_ota_dir(tmp_path):
    wheel = _wheel_bytes()
    ota_dir = tmp_path / "hub_ota"
    _build_release(tmp_path, ota_dir=ota_dir, version="0.2.0", wheel=wheel)
    (ota_dir / "ota_signing.key").write_text("must-not-be-published", encoding="ascii")
    with pytest.raises(OtaError, match="private signing key"):
        load_hub_ota_release(ota_dir)


def test_load_hub_ota_release_verifies_release(tmp_path):
    wheel = _wheel_bytes()
    ota_dir = tmp_path / "hub_ota"
    manifest, public_path = _build_release(tmp_path, ota_dir=ota_dir, version="0.2.0", wheel=wheel)
    release = load_hub_ota_release(ota_dir)
    assert release is not None
    loaded_manifest, raw, signature, wheel_path = release
    assert loaded_manifest == manifest
    assert raw == (ota_dir / "manifest.json").read_bytes()
    assert signature == (ota_dir / "manifest.sig").read_bytes()
    assert len(signature) == 88
    assert wheel_path == ota_dir / manifest.filename
    assert wheel_path.read_bytes() == wheel
    assert verify_ota_bundle(
        raw, signature.decode("ascii"), wheel, public_path, current_version="0.1.0",
    ) == manifest


@pytest.mark.parametrize(("mutation", "message"), [
    ("truncate", "size does not match"),
    ("append", "size does not match"),
    ("flip", "digest does not match"),
])
def test_load_hub_ota_release_rejects_tampered_wheel(tmp_path, mutation, message):
    wheel = _wheel_bytes()
    ota_dir = tmp_path / "hub_ota"
    manifest, _ = _build_release(tmp_path, ota_dir=ota_dir, version="0.2.0", wheel=wheel)
    wheel_path = ota_dir / manifest.filename
    data = wheel_path.read_bytes()
    if mutation == "truncate":
        wheel_path.write_bytes(data[:-1])
    elif mutation == "append":
        wheel_path.write_bytes(data + b"X")
    else:
        corrupted = bytearray(data)
        corrupted[len(corrupted) // 2] ^= 0x01
        wheel_path.write_bytes(bytes(corrupted))
    with pytest.raises(OtaError, match=message):
        load_hub_ota_release(ota_dir)


def test_load_hub_ota_release_rejects_invalid_signature_encoding(tmp_path):
    wheel = _wheel_bytes()
    ota_dir = tmp_path / "hub_ota"
    _build_release(tmp_path, ota_dir=ota_dir, version="0.2.0", wheel=wheel)
    (ota_dir / "manifest.sig").write_bytes(b"not-a-valid-signature")
    with pytest.raises(OtaError, match="Invalid OTA signature encoding"):
        load_hub_ota_release(ota_dir)


# ---------------------------------------------------------------------------
# Offline A/B slot manager, rollback and wheel extraction hardening
# ---------------------------------------------------------------------------


def test_slot_manager_initial_state_and_first_stage_confirm(tmp_path):
    root = tmp_path / "ota_slots"
    slots = OtaSlotManager(root)
    assert slots.state == {
        "active_slot": "a",
        "previous_slot": None,
        "pending_slot": None,
        "pending_version": None,
        "active_version": __version__,
        "healthy": True,
        "failed_versions": [],
        "boot_attempted": False,
    }
    wheel = _wheel_bytes()
    manifest = _manifest("0.2.0", wheel)
    slot = slots.stage_and_activate(manifest, wheel)
    assert slot == root / "slots" / "b"
    state = slots.state
    assert state["active_slot"] == "b"
    assert state["previous_slot"] == "a"
    assert state["pending_slot"] == "b"
    assert state["pending_version"] == "0.2.0"
    assert state["active_version"] == __version__
    assert state["healthy"] is False
    assert state["boot_attempted"] is False
    assert state["failed_versions"] == []
    assert (slot / "version.txt").read_text(encoding="ascii") == "0.2.0"
    assert (slot / "site-packages" / "ha_voice" / "__init__.py").read_bytes() == b"__version__ = '0.2.0'\n"
    assert _current_slot(root) == "b"

    slots.confirm_healthy("0.2.0")
    state = slots.state
    assert state["active_version"] == "0.2.0"
    assert state["pending_slot"] is None
    assert state["pending_version"] is None
    assert state["healthy"] is True
    assert state["active_slot"] == "b"
    assert state["previous_slot"] == "a"
    assert state["boot_attempted"] is False
    slots.confirm_healthy("0.2.0")
    assert slots.state == state


def test_slot_manager_confirm_rejects_mismatched_version(tmp_path):
    root = tmp_path / "ota_slots"
    slots = OtaSlotManager(root)
    wheel = _wheel_bytes()
    slots.stage_and_activate(_manifest("0.2.0", wheel), wheel)
    for version in ("0.1.0", "0.3.0"):
        with pytest.raises(OtaError, match="does not match the OTA slot"):
            slots.confirm_healthy(version)


def test_slot_manager_rejects_staging_while_pending_or_not_newer(tmp_path):
    root = tmp_path / "ota_slots"
    slots = OtaSlotManager(root)
    wheel = _wheel_bytes()
    slots.stage_and_activate(_manifest("0.2.0", wheel), wheel)
    newer_wheel = _wheel_bytes(marker=b"__version__ = '0.2.1'\n")
    with pytest.raises(OtaError, match="requires a newer version and no pending slot"):
        slots.stage_and_activate(_manifest("0.2.1", newer_wheel), newer_wheel)
    slots.confirm_healthy("0.2.0")
    for version in ("0.2.0", "0.1.9"):
        wheel = _wheel_bytes(marker=f"__version__ = '{version}'\n".encode())
        with pytest.raises(OtaError, match="requires a newer version and no pending slot"):
            slots.stage_and_activate(_manifest(version, wheel), wheel)


def test_slot_manager_stage_rejects_wheel_not_matching_manifest(tmp_path):
    slots = OtaSlotManager(tmp_path / "ota_slots")
    wheel = _wheel_bytes()
    different = _wheel_bytes(marker=b"__version__ = 'different'\n")
    with pytest.raises(OtaError, match="size or digest does not match"):
        slots.stage_and_activate(_manifest("0.2.0", wheel), different)
    assert slots.state["active_slot"] == "a"
    assert slots.state["pending_slot"] is None


def test_slot_manager_rolls_back_unhealthy_release_and_blocks_retry(tmp_path):
    root = tmp_path / "ota_slots"
    slots = OtaSlotManager(root)
    wheel2 = _wheel_bytes(marker=b"__version__ = '0.2.0'\n")
    slots.stage_and_activate(_manifest("0.2.0", wheel2), wheel2)
    slots.confirm_healthy("0.2.0")
    assert _current_slot(root) == "b"

    wheel3 = _wheel_bytes(marker=b"__version__ = '0.3.0'\n")
    slot_a = slots.stage_and_activate(_manifest("0.3.0", wheel3), wheel3)
    assert slot_a == root / "slots" / "a"
    state = slots.state
    assert state["active_slot"] == "a"
    assert state["previous_slot"] == "b"
    assert state["pending_slot"] == "a"
    assert state["pending_version"] == "0.3.0"
    assert state["healthy"] is False
    assert state["active_version"] == "0.2.0"
    assert _current_slot(root) == "a"

    # Simulate a crash/boot that never calls confirm_healthy("0.3.0").
    assert slots.rollback_if_unhealthy() is True
    state = slots.state
    assert state["active_slot"] == "b"
    assert state["previous_slot"] is None
    assert state["pending_slot"] is None
    assert state["pending_version"] is None
    assert state["healthy"] is True
    assert state["active_version"] == "0.2.0"
    assert state["failed_versions"] == ["0.3.0"]
    assert state["boot_attempted"] is False
    assert _current_slot(root) == "b"
    assert slots.rollback_if_unhealthy() is False

    retry_wheel = _wheel_bytes(marker=b"__version__ = '0.3.0-retry'\n")
    with pytest.raises(OtaError, match="previously failed health check"):
        slots.stage_and_activate(_manifest("0.3.0", retry_wheel), retry_wheel)
    assert _current_slot(root) == "b"
    assert slots.state["failed_versions"] == ["0.3.0"]


def test_slot_manager_prepare_boot_gives_one_attempt_then_rolls_back(tmp_path):
    root = tmp_path / "ota_slots"
    slots = OtaSlotManager(root)
    wheel = _wheel_bytes()
    slots.stage_and_activate(_manifest("0.2.0", wheel), wheel)
    assert slots.prepare_boot() is False
    state = slots.state
    assert state["boot_attempted"] is True
    assert state["pending_slot"] == "b"
    assert state["healthy"] is False
    assert _current_slot(root) == "b"
    assert slots.prepare_boot() is True
    state = slots.state
    assert state["active_slot"] == "a"
    assert state["pending_slot"] is None
    assert state["healthy"] is True
    assert state["failed_versions"] == ["0.2.0"]
    assert _current_slot(root) == "a"


@pytest.mark.parametrize(("member_name", "mode"), [
    ("../../evil.txt", None),
    ("../../../evil.txt", None),
    ("/evil_abs.txt", None),
    ("..\\evil_win.txt", None),
    ("C:/evil.txt", None),
    ("pkg/../evil.txt", None),
    ("evil_symlink", stat.S_IFLNK | 0o777),
])
def test_slot_manager_rejects_zip_slip_and_unsafe_members(tmp_path, member_name, mode):
    root = tmp_path / "ota_slots"
    slots = OtaSlotManager(root)
    wheel = _zip_with_member(member_name, data=b"evil", mode=mode)
    manifest = _manifest("0.2.0", wheel)
    with pytest.raises(OtaError, match="Unsafe path or member in OTA wheel"):
        slots.stage_and_activate(manifest, wheel)
    state = slots.state
    assert state["active_slot"] == "a"
    assert state["pending_slot"] is None
    assert not (tmp_path / "evil.txt").exists()
    assert not (root / "evil.txt").exists()
    assert not (root / "slots" / "evil.txt").exists()
    assert not any(p.name.startswith("evil") for p in root.rglob("*"))
    assert not any(p.name.startswith("evil") for p in tmp_path.rglob("*"))


# ---------------------------------------------------------------------------
# Loopback TLS Hub <-> Satellite OTA and runtime configuration
# ---------------------------------------------------------------------------


class _RecordingTelemetry:
    def __init__(self) -> None:
        self.enabled = False
        self.events: list[tuple[str, dict[str, object]]] = []
        self.started = asyncio.Event()

    def emit(self, event: str, **fields: object) -> None:
        self.events.append((event, fields))
        if event == "hub_ota_started":
            self.started.set()


async def _make_hub(
    tmp_path: Path, *, wake_threshold: float = 0.63, wake_chime_enabled: bool = False,
    telemetry: _RecordingTelemetry | None = None,
):
    ca_cert, cert, key = init_hub_tls(tmp_path / "tls")
    ota_dir = tmp_path / "hub_ota"
    settings = Settings(
        hub_bind_host="127.0.0.1",
        hub_port=8765,
        hub_tls_cert_path=cert,
        hub_tls_key_path=key,
        hub_ca_cert_path=ca_cert,
        satellite_ca_cert_path=ca_cert,
        satellites_path=tmp_path / "satellites.json",
        hub_arbitration_ms=0,
        wake_word_threshold=wake_threshold,
        wake_chime_enabled=wake_chime_enabled,
        ha_dry_run=True,
        alarm_guard_enabled=False,
        voice_id_enabled=False,
        debug_log_path=tmp_path / "debug.jsonl",
        google_client_secret_path=tmp_path / "google_secret.json",
        google_tokens_path=tmp_path / "google_tokens.json",
        usage_ledger_path=tmp_path / "usage.json",
        data_dir=tmp_path,
        ota_dir=ota_dir,
        ota_private_key_dir=tmp_path / "ota_keys",
        ota_public_key_path=tmp_path / "ota_pub" / "ota_signing.pub",
        ota_root=tmp_path / "hub_slots",
    )
    hub = VoiceHubServer(settings, telemetry=telemetry)
    hub.ha = SimpleNamespace()
    hub.google = SimpleNamespace()
    hub.voice_verifier = None
    await hub.alarm_guard._update("disarmed", connected=True)
    return hub, settings, ca_cert, cert, key


@asynccontextmanager
async def _serve_hub(hub, ca_cert, cert, key):
    await hub.registry.refresh_async()
    server = await serve(
        hub._handle, "127.0.0.1", 0,
        ssl=make_server_ssl_context(cert, key),
        process_request=hub._authenticate,
        create_connection=_Connection,
        compression=None,
        max_size=MAX_AUDIO_FRAME,
        max_queue=8,
        close_timeout=2,
        logger=WIRE_LOGGER,
    )
    port = server.sockets[0].getsockname()[1]
    refresh = asyncio.create_task(hub._refresh_registry())
    try:
        yield port, make_client_ssl_context(ca_cert)
    finally:
        server.close()
        await server.wait_closed()
        await hub._stop_registry_refresh(refresh)


async def _connect_ws(port: int, ssl_context, headers=None):
    return await connect(
        f"wss://127.0.0.1:{port}",
        ssl=ssl_context,
        proxy=None,
        additional_headers=headers,
        max_size=MAX_AUDIO_FRAME,
        compression=None,
        close_timeout=2,
        logger=WIRE_LOGGER,
    )


async def _recv_control(socket, timeout: float = 3.0):
    raw = await asyncio.wait_for(socket.recv(), timeout)
    assert isinstance(raw, str)
    return decode_control(raw)


def _provision(settings: Settings, *rooms: str) -> dict[str, str]:
    registry = SatelliteRegistry(settings.satellites_path)
    return {room: registry.provision(room) for room in rooms}


def _satellite_settings(
    tmp_path: Path, *, port: int, token: str, ca_cert: Path, public_key_path: Path,
    wake_threshold: float = 0.95, wake_chime_enabled: bool = True, ota_root: Path | None = None,
) -> Settings:
    return Settings(
        satellite_hub_url=f"wss://127.0.0.1:{port}",
        satellite_token=token,
        satellite_ca_cert_path=ca_cert,
        ota_enabled=True,
        ota_health_confirm_s=0.0,
        ota_root=ota_root or tmp_path / "satellite_slots",
        ota_public_key_path=public_key_path,
        ota_dir=tmp_path / "satellite_ota",
        ota_private_key_dir=tmp_path / "satellite_keys",
        wake_word_threshold=wake_threshold,
        wake_chime_enabled=wake_chime_enabled,
        wake_word_cooldown_s=0.0,
        debug_log_path=tmp_path / "satellite_debug.jsonl",
        google_client_secret_path=tmp_path / "satellite_google_secret.json",
        google_tokens_path=tmp_path / "satellite_google_tokens.json",
        satellites_path=tmp_path / "satellite_satellites.json",
        usage_ledger_path=tmp_path / "satellite_usage.json",
        data_dir=tmp_path,
    )


def _patch_satellite_runtime(monkeypatch):
    detectors: list[object] = []
    audios: list[object] = []

    class FakeDetector:
        def __init__(self, model_name: str = "alexa", *, probability_cutoff: float | None = None):
            self.phrase = model_name
            self._cutoff = 0.8 if probability_cutoff is None else float(probability_cutoff)
            self.cutoff_sets: list[float] = []
            self.reset_count = 0
            self.last_max_prob = 0.0
            detectors.append(self)

        @property
        def probability_cutoff(self) -> float:
            return self._cutoff

        @probability_cutoff.setter
        def probability_cutoff(self, value: float) -> None:
            self.cutoff_sets.append(float(value))
            self._cutoff = float(value)

        def process_pcm16(self, pcm: bytes) -> None:
            if pcm == b"STOP":
                raise _StopLink
            return None

        def reset(self) -> None:
            self.reset_count += 1

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> None:
            return None

    class FakeAudio:
        def __init__(self, *args, **kwargs):
            self.mic_queue: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=50)
            self.enqueued: list[bytes] = []
            self.clear_count = 0
            audios.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc) -> bool:
            return False

        def enqueue_output(self, pcm: bytes) -> None:
            self.enqueued.append(pcm)

        def clear_output(self) -> None:
            self.clear_count += 1

        def output_pending(self) -> bool:
            return False

        def last_speech_time(self) -> float:
            return time.monotonic()

    monkeypatch.setattr(satellite_client, "WakeWordDetector", FakeDetector)
    monkeypatch.setattr(satellite_client, "AudioEngine", FakeAudio)
    return detectors, audios


def _set_cli_paths(monkeypatch, tmp_path: Path) -> dict[str, Path]:
    ota_dir = tmp_path / "ota"
    paths = {
        "OTA_DIR": ota_dir,
        "OTA_PRIVATE_KEY_DIR": tmp_path / "ota_keys",
        "OTA_PUBLIC_KEY_PATH": ota_dir / "ota_signing.pub",
        "OTA_ROOT": tmp_path / "ota_slots",
        "DEBUG_LOG_PATH": tmp_path / "debug.jsonl",
        "GOOGLE_CLIENT_SECRET_PATH": tmp_path / "google_secret.json",
        "GOOGLE_TOKENS_PATH": tmp_path / "google_tokens.json",
        "SATELLITES_PATH": tmp_path / "satellites.json",
        "HUB_TLS_CERT_PATH": tmp_path / "tls" / "hub_server.crt",
        "HUB_TLS_KEY_PATH": tmp_path / "tls" / "hub_server.key",
        "HUB_CA_CERT_PATH": tmp_path / "tls" / "hub_ca.crt",
        "SATELLITE_CA_CERT_PATH": tmp_path / "tls" / "hub_ca.crt",
        "USAGE_LEDGER_PATH": tmp_path / "usage.json",
        "DATA_DIR": tmp_path,
    }
    for key, value in paths.items():
        monkeypatch.setenv(key, str(value))
    return paths


async def test_hub_run_refuses_private_signing_key_in_ota_dir(tmp_path):
    ota_dir = tmp_path / "hub_ota"
    ota_dir.mkdir()
    (ota_dir / "ota_signing.key").write_text("private-key-canary", encoding="ascii")
    settings = Settings(
        hub_tls_cert_path=tmp_path / "tls" / "hub_server.crt",
        hub_tls_key_path=tmp_path / "tls" / "hub_server.key",
        hub_ca_cert_path=tmp_path / "tls" / "hub_ca.crt",
        satellite_ca_cert_path=tmp_path / "tls" / "hub_ca.crt",
        satellites_path=tmp_path / "satellites.json",
        debug_log_path=tmp_path / "debug.jsonl",
        google_client_secret_path=tmp_path / "google_secret.json",
        google_tokens_path=tmp_path / "google_tokens.json",
        usage_ledger_path=tmp_path / "usage.json",
        data_dir=tmp_path,
        ota_dir=ota_dir,
        ota_private_key_dir=tmp_path / "ota_keys",
        ota_public_key_path=tmp_path / "ota_pub" / "ota_signing.pub",
        ota_root=tmp_path / "hub_slots",
    )
    hub = VoiceHubServer(settings)
    with pytest.raises(OtaError, match="private signing key"):
        await hub.run()


async def test_hub_offers_newer_release_and_denies_ota_request_when_alarm_armed(tmp_path):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path)
    manifest, _ = _build_release(tmp_path, ota_dir=settings.ota_dir, version="0.2.0")
    token = _provision(settings, "office")["office"]
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        socket = await _connect_ws(port, client_ssl, {"Authorization": f"Bearer {token}"})
        try:
            await socket.send(encode_control("hello", version="0.1.0", protocol=1))
            assert await _recv_control(socket) == {
                "type": "config", "wake_threshold": 0.63, "wake_chime_enabled": False,
            }
            offer = await _recv_control(socket)
            assert offer == {
                "type": "ota_available",
                "version": manifest.version,
                "sha256": manifest.sha256,
                "size": manifest.size,
                "filename": manifest.filename,
            }
            await hub.alarm_guard._update("armed_away", connected=True)
            assert await _recv_control(socket) == {"type": "clear_output"}
            await socket.send(encode_control("ota_request", version="0.2.0"))
            assert await _recv_control(socket) == {"type": "ota_denied", "reason": "alarm_locked"}
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(socket.recv(), 0.2)
        finally:
            await socket.close()


@pytest.mark.parametrize(("version", "min_protocol"), [
    ("0.1.0", PROTOCOL_VERSION),
    ("0.0.9", PROTOCOL_VERSION),
    ("0.2.0", PROTOCOL_VERSION + 1),
])
async def test_hub_does_not_offer_ineligible_release(tmp_path, version, min_protocol):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path)
    _build_release(
        tmp_path, ota_dir=settings.ota_dir, version=version, min_protocol=min_protocol,
    )
    token = _provision(settings, "office")["office"]
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        socket = await _connect_ws(port, client_ssl, {"Authorization": f"Bearer {token}"})
        try:
            await socket.send(encode_control("hello", version="0.1.0", protocol=PROTOCOL_VERSION))
            assert (await _recv_control(socket))["type"] == "config"
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(socket.recv(), 0.4)
        finally:
            await socket.close()


async def test_hub_with_public_key_refuses_to_offer_or_serve_invalid_signature(tmp_path):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path)
    manifest, public_path = _build_release(tmp_path, ota_dir=settings.ota_dir)
    assert settings.ota_public_key_path == public_path
    signature_path = settings.ota_dir / "manifest.sig"
    signature = bytearray(base64.b64decode(signature_path.read_bytes()))
    signature[0] ^= 1
    signature_path.write_bytes(base64.b64encode(signature))

    token = _provision(settings, "office")["office"]
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        socket = await _connect_ws(port, client_ssl, {"Authorization": f"Bearer {token}"})
        try:
            await socket.send(encode_control("hello", version=__version__, protocol=PROTOCOL_VERSION))
            assert (await _recv_control(socket))["type"] == "config"
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(socket.recv(), 0.2)
            await socket.send(encode_control("ota_request", version=manifest.version))
            assert (await _recv_control(socket))["type"] == "ota_denied"
        finally:
            await socket.close()


async def test_satellite_rejects_tampered_ota_begin_before_reading_chunks(tmp_path, monkeypatch):
    directory = tmp_path / "ota"
    manifest, key = _build_release(tmp_path, ota_dir=directory)
    slots = SimpleNamespace(state={"failed_versions": []}, stage_and_activate=Mock())
    client = SatelliteClient(Settings(ota_enabled=True, ota_public_key_path=key), ota_slot_manager=slots)
    offer = {k: getattr(manifest, k) for k in ("version", "size", "sha256", "filename")}
    raw = (directory / "manifest.json").read_bytes() + b" "  # Same parsed fields, different signed bytes.
    socket = SimpleNamespace(
        send=AsyncMock(),
        recv=AsyncMock(side_effect=[
            encode_control("ota_begin", size=manifest.size, manifest_b64=base64.b64encode(raw).decode("ascii"),
                           sig_b64=(directory / "manifest.sig").read_text(encoding="ascii")),
            AssertionError("Unauthenticated wheel chunks must not be read"),
        ]),
    )
    clock = [10.0]
    monkeypatch.setattr(satellite_client, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    assert not await client._receive_ota(socket, offer)
    socket.recv.assert_awaited_once()
    slots.stage_and_activate.assert_not_called()
    clock[0] = 309.9
    assert not client._can_update(offer)
    clock[0] = 310.0
    assert client._can_update(offer)


async def test_satellite_confirms_health_only_after_ack_and_connection_dwell():
    allow_ack, dwelling = asyncio.Event(), asyncio.Event()
    slots = SimpleNamespace(confirm_healthy=Mock())
    client = SatelliteClient(Settings(ota_health_confirm_s=0.05), ota_slot_manager=slots)
    detector = SimpleNamespace(probability_cutoff=0.8)

    async def receive():
        await allow_ack.wait()
        return encode_control("config", wake_threshold=0.65)

    async def wait_closed():
        dwelling.set()
        await asyncio.Future()

    socket = SimpleNamespace(recv=receive, wait_closed=wait_closed, state=State.OPEN)
    task = asyncio.create_task(client._confirm_link(socket, detector, slots))
    await asyncio.sleep(0)
    slots.confirm_healthy.assert_not_called()
    allow_ack.set()
    await asyncio.wait_for(dwelling.wait(), 1)
    assert detector.probability_cutoff == 0.65
    slots.confirm_healthy.assert_not_called()
    await asyncio.wait_for(task, 1)
    slots.confirm_healthy.assert_called_once_with(__version__)


@pytest.mark.parametrize("acknowledged", [False, True])
async def test_satellite_disconnect_before_health_confirmation_is_not_healthy(acknowledged):
    slots = SimpleNamespace(confirm_healthy=Mock())
    client = SatelliteClient(Settings(), ota_slot_manager=slots)
    receive = AsyncMock(
        return_value=encode_control("pong"), side_effect=None if acknowledged else OSError("Disconnected before ACK"),
    )
    socket = SimpleNamespace(recv=receive, wait_closed=AsyncMock(), state=State.CLOSED)
    with pytest.raises(OSError):
        await client._confirm_link(socket, SimpleNamespace(), slots)
    slots.confirm_healthy.assert_not_called()


async def test_loopback_ota_stages_verifies_and_activates_slot(tmp_path, monkeypatch):
    detectors, audios = _patch_satellite_runtime(monkeypatch)
    hub, settings, ca_cert, cert, key = await _make_hub(
        tmp_path, wake_threshold=0.63, wake_chime_enabled=False,
    )
    manifest, public_path = _build_release(tmp_path, ota_dir=settings.ota_dir, version="0.2.0")
    token = _provision(settings, "office")["office"]
    async with _serve_hub(hub, ca_cert, cert, key) as (port, _client_ssl):
        sat_settings = _satellite_settings(
            tmp_path, port=port, token=token, ca_cert=ca_cert, public_key_path=public_path,
            wake_threshold=0.95, wake_chime_enabled=True,
        )
        slots = OtaSlotManager(sat_settings.ota_root)
        restarts: list[bool] = []
        client = SatelliteClient(
            sat_settings, ota_slot_manager=slots, on_ota_restart=lambda: restarts.append(True),
        )
        result = await asyncio.wait_for(client.run(), 5)
        assert result == OTA_RESTART_EXIT_CODE == 42
        assert restarts == [True]
        assert detectors and audios
        detector = detectors[0]
        assert detector.probability_cutoff == 0.63
        assert detector.cutoff_sets == [0.63]
        assert client._wake_chime_enabled is False

        state = slots.state
        assert state["active_slot"] == "b"
        assert state["previous_slot"] == "a"
        assert state["pending_slot"] == "b"
        assert state["pending_version"] == manifest.version
        assert state["active_version"] == __version__
        assert state["healthy"] is False
        assert state["failed_versions"] == []
        slot_dir = sat_settings.ota_root / "slots" / "b"
        assert (slot_dir / "version.txt").read_text(encoding="ascii") == "0.2.0"
        assert (slot_dir / "site-packages" / "ha_voice" / "__init__.py").read_bytes() == (
            b"__version__ = '0.2.0'\n"
        )
        assert _current_slot(sat_settings.ota_root) == "b"
        slots.confirm_healthy("0.2.0")
        confirmed = slots.state
        assert confirmed["healthy"] is True
        assert confirmed["pending_slot"] is None
        assert confirmed["pending_version"] is None
        assert confirmed["active_version"] == "0.2.0"
        assert confirmed["active_slot"] == "b"


async def test_loopback_satellite_ignores_out_of_range_config_values(tmp_path, monkeypatch):
    detectors, audios = _patch_satellite_runtime(monkeypatch)
    hub, settings, ca_cert, cert, key = await _make_hub(
        tmp_path, wake_threshold=0.63, wake_chime_enabled=False,
    )
    hub.settings.wake_word_threshold = 1.5
    token = _provision(settings, "office")["office"]
    async with _serve_hub(hub, ca_cert, cert, key) as (port, _client_ssl):
        sat_settings = _satellite_settings(
            tmp_path, port=port, token=token, ca_cert=ca_cert,
            public_key_path=settings.ota_public_key_path,
            wake_threshold=0.95, wake_chime_enabled=True,
        )
        slots = OtaSlotManager(sat_settings.ota_root)
        client = SatelliteClient(sat_settings, ota_slot_manager=slots)
        task = asyncio.create_task(client.run())
        try:
            await _wait_until(lambda: bool(detectors) and bool(audios), timeout=3)
            detector = detectors[0]
            await _wait_until(
                lambda: "office" in hub._satellites
                and hub._satellites["office"].version == __version__,
                timeout=5,
            )
            # FIFO: this valid config is processed after the invalid hello config.
            hub._satellites["office"].control(
                "config", wake_threshold=0.5, wake_chime_enabled=False,
            )
            await _wait_until(lambda: detector.cutoff_sets == [0.5], timeout=3)
            assert detector.probability_cutoff == 0.5
            assert detector.cutoff_sets == [0.5]
            assert client._wake_chime_enabled is False
            audios[0].mic_queue.put_nowait((b"STOP", time.monotonic()))
            with pytest.raises(_StopLink):
                await asyncio.wait_for(task, 3)
            assert slots.state["pending_slot"] is None
            assert slots.state["active_slot"] == "a"
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


async def test_loopback_alarm_armed_mid_transfer_aborts_and_keeps_current_slot(tmp_path, monkeypatch):
    detectors, audios = _patch_satellite_runtime(monkeypatch)
    recording = _RecordingTelemetry()
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path, telemetry=recording)
    large_wheel = _wheel_bytes(size=MAX_OTA_CHUNK * 8 + 321)
    manifest, public_path = _build_release(
        tmp_path, ota_dir=settings.ota_dir, version="0.2.0", wheel=large_wheel,
    )
    assert manifest.size > MAX_OTA_CHUNK * 4
    token = _provision(settings, "office")["office"]
    async with _serve_hub(hub, ca_cert, cert, key) as (port, _client_ssl):
        sat_settings = _satellite_settings(
            tmp_path, port=port, token=token, ca_cert=ca_cert, public_key_path=public_path,
        )
        slots = OtaSlotManager(sat_settings.ota_root)
        restarts: list[bool] = []
        client = SatelliteClient(
            sat_settings, ota_slot_manager=slots, on_ota_restart=lambda: restarts.append(True),
        )
        task = asyncio.create_task(client.run())
        try:
            await asyncio.wait_for(recording.started.wait(), 5)
            await hub.alarm_guard._update("armed_away", connected=True)
            await _wait_until(lambda: detectors and detectors[0].reset_count >= 2, timeout=5)
            assert restarts == []
            state = slots.state
            assert state["active_slot"] == "a"
            assert state["pending_slot"] is None
            assert state["pending_version"] is None
            assert state["healthy"] is True
            assert state["failed_versions"] == []
            assert not (sat_settings.ota_root / "slots").exists()
            await _wait_until(
                lambda: any(event == "hub_ota_aborted" for event, _ in recording.events),
                timeout=2,
            )
            assert not any(event == "hub_ota_completed" for event, _ in recording.events)
            audios[0].mic_queue.put_nowait((b"STOP", time.monotonic()))
            with pytest.raises(_StopLink):
                await asyncio.wait_for(task, 3)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("tamper", ["signature", "wheel"])
async def test_loopback_tampered_release_is_rejected_and_slot_stays_untouched(
    tmp_path, monkeypatch, tamper,
):
    detectors, audios = _patch_satellite_runtime(monkeypatch)
    recording = _RecordingTelemetry()
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path, telemetry=recording)
    _build_release(tmp_path, ota_dir=settings.ota_dir, version="0.2.0")
    release = load_hub_ota_release(settings.ota_dir)
    assert release is not None
    manifest, raw, sig_bytes, wheel_path = release
    if tamper == "signature":
        decoded = bytearray(base64.b64decode(sig_bytes, validate=True))
        decoded[0] ^= 0x01
        bad_signature = base64.b64encode(bytes(decoded))
        assert len(bad_signature) == 88
        monkeypatch.setattr(
            hub_server, "load_hub_ota_release",
            lambda _dir, **kwargs: (manifest, raw, bad_signature, wheel_path),
        )
    else:
        corrupted = bytearray(wheel_path.read_bytes())
        corrupted[len(corrupted) // 2] ^= 0x01
        corrupt_path = tmp_path / "corrupted.whl"
        corrupt_path.write_bytes(bytes(corrupted))
        assert len(corrupted) == manifest.size
        monkeypatch.setattr(
            hub_server, "load_hub_ota_release",
            lambda _dir, **kwargs: (manifest, raw, sig_bytes, corrupt_path),
        )
    token = _provision(settings, "office")["office"]
    async with _serve_hub(hub, ca_cert, cert, key) as (port, _client_ssl):
        sat_settings = _satellite_settings(
            tmp_path, port=port, token=token, ca_cert=ca_cert,
            public_key_path=settings.ota_public_key_path,
        )
        slots = OtaSlotManager(sat_settings.ota_root)
        restarts: list[bool] = []
        client = SatelliteClient(
            sat_settings, ota_slot_manager=slots, on_ota_restart=lambda: restarts.append(True),
        )
        task = asyncio.create_task(client.run())
        try:
            await _wait_until(
                lambda: any(event == "hub_ota_completed" for event, _ in recording.events),
                timeout=5,
            )
            await _wait_until(lambda: detectors and detectors[0].reset_count >= 2, timeout=5)
            assert restarts == []
            state = slots.state
            assert state["active_slot"] == "a"
            assert state["pending_slot"] is None
            assert state["healthy"] is True
            assert state["failed_versions"] == []
            assert not (sat_settings.ota_root / "slots").exists()
            audios[0].mic_queue.put_nowait((b"STOP", time.monotonic()))
            with pytest.raises(_StopLink):
                await asyncio.wait_for(task, 3)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


class _StrictDetector:
    def __init__(self) -> None:
        self._cutoff = 0.8

    @property
    def probability_cutoff(self) -> float:
        return self._cutoff

    @probability_cutoff.setter
    def probability_cutoff(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("Wake probability cutoff must be between zero and one.")
        self._cutoff = float(value)


def test_satellite_apply_config_bounds_threshold_and_chime():
    client = SatelliteClient(Settings())
    detector = _StrictDetector()
    client._apply_config(detector, {"wake_threshold": 0.42, "wake_chime_enabled": False})
    assert detector.probability_cutoff == 0.42
    assert client._wake_chime_enabled is False
    for value in (0.0, 1.0, 0, 1):
        client._apply_config(detector, {"wake_threshold": value, "wake_chime_enabled": True})
        assert detector.probability_cutoff == float(value)
        assert client._wake_chime_enabled is True
    client._apply_config(detector, {"wake_threshold": 0.37, "wake_chime_enabled": False})
    bad_thresholds = (None, True, False, "0.5", 1.01, -0.01, float("nan"), float("inf"), float("-inf"))
    for bad in bad_thresholds:
        client._apply_config(detector, {"wake_threshold": bad, "wake_chime_enabled": "yes"})
        assert detector.probability_cutoff == 0.37
        assert client._wake_chime_enabled is False
    for bad_chime in ("yes", 1, 0, None, 1.0):
        client._apply_config(detector, {"wake_threshold": 0.77, "wake_chime_enabled": bad_chime})
        assert detector.probability_cutoff == 0.77
        assert client._wake_chime_enabled is False
    client._apply_config(detector, {})
    assert detector.probability_cutoff == 0.77
    assert client._wake_chime_enabled is False


class _ScriptedSocket:
    def __init__(self, incoming: list[str | bytes]):
        self.incoming: asyncio.Queue[str | bytes] = asyncio.Queue()
        for item in incoming:
            self.incoming.put_nowait(item)
        self.sent: list[str | bytes] = []

    async def send(self, frame: str | bytes) -> None:
        self.sent.append(frame)

    async def recv(self) -> str | bytes:
        return await self.incoming.get()


async def test_satellite_ota_denied_and_aborted_leave_slots_untouched(tmp_path):
    wheel = _wheel_bytes()
    slots = OtaSlotManager(tmp_path / "ota_slots")
    restarts: list[bool] = []
    client = SatelliteClient(
        Settings(), ota_slot_manager=slots, on_ota_restart=lambda: restarts.append(True),
    )
    offer = {
        "version": "0.2.0",
        "sha256": hashlib.sha256(wheel).hexdigest(),
        "size": len(wheel),
        "filename": "ha_voice-0.2.0-py3-none-any.whl",
    }
    denied_socket = _ScriptedSocket([encode_control("ota_denied", reason="alarm_locked")])
    assert await client._receive_ota(denied_socket, offer) is False
    assert decode_control(denied_socket.sent[0]) == {"type": "ota_request", "version": "0.2.0"}
    assert client.ota_busy is False
    assert restarts == []

    manifest = _manifest("0.2.0", wheel)
    raw = json.dumps(asdict(manifest), sort_keys=True, separators=(",", ":")).encode("utf-8")
    aborted_socket = _ScriptedSocket([
        encode_control(
            "ota_begin",
            manifest_b64=base64.b64encode(raw).decode("ascii"),
            sig_b64=base64.b64encode(b"\x00" * 64).decode("ascii"),
            size=manifest.size,
        ),
        pack_ota_chunk(wheel[:10]),
        encode_control("ota_abort", reason="interrupted"),
    ])
    assert await client._receive_ota(aborted_socket, offer) is False
    assert decode_control(aborted_socket.sent[0]) == {"type": "ota_request", "version": "0.2.0"}
    assert client.ota_busy is False
    assert restarts == []
    state = slots.state
    assert state["active_slot"] == "a"
    assert state["pending_slot"] is None
    assert state["healthy"] is True
    assert state["failed_versions"] == []
    assert not (tmp_path / "ota_slots" / "slots").exists()


# ---------------------------------------------------------------------------
# Config and CLI integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision", ["private_key", "public_key"])
def test_settings_rejects_debug_log_colliding_with_ota_signing_files(tmp_path, collision):
    ota_dir = tmp_path / "ota"
    private_dir = tmp_path / "ota_keys"
    public_path = ota_dir / "ota_signing.pub"
    debug_path = (
        private_dir / "ota_signing.key" if collision == "private_key" else public_path
    )
    base = dict(
        ota_dir=ota_dir,
        ota_private_key_dir=private_dir,
        ota_public_key_path=public_path,
        google_client_secret_path=tmp_path / "secret.json",
        google_tokens_path=tmp_path / "tokens.json",
        satellites_path=tmp_path / "satellites.json",
        hub_tls_cert_path=tmp_path / "tls" / "hub_server.crt",
        hub_tls_key_path=tmp_path / "tls" / "hub_server.key",
        hub_ca_cert_path=tmp_path / "tls" / "hub_ca.crt",
        satellite_ca_cert_path=tmp_path / "tls" / "hub_ca.crt",
        usage_ledger_path=tmp_path / "usage.json",
        data_dir=tmp_path,
    )
    with pytest.raises(ValidationError, match="cannot collide with OTA signing files"):
        Settings(debug_log_path=debug_path, **base)
    settings = Settings(debug_log_path=tmp_path / "debug.jsonl", **base)
    assert settings.debug_log_path == tmp_path / "debug.jsonl"


def test_cli_init_ota_keys_and_build_ota_release_end_to_end(tmp_path, monkeypatch, capsys):
    paths = _set_cli_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--init-ota-keys"])
    assert cli.main() == 0
    output = capsys.readouterr().out
    assert "OTA signing key generated. Distribute only the public key:" in output
    private_key_path = paths["OTA_PRIVATE_KEY_DIR"] / "ota_signing.key"
    public_key_path = paths["OTA_PUBLIC_KEY_PATH"]
    assert private_key_path.is_file()
    assert public_key_path.is_file()
    assert not (paths["OTA_DIR"] / "ota_signing.key").exists()
    private_key = serialization.load_pem_private_key(private_key_path.read_bytes(), password=None)
    public_key = serialization.load_pem_public_key(public_key_path.read_bytes())
    assert isinstance(private_key, Ed25519PrivateKey)
    assert isinstance(public_key, Ed25519PublicKey)

    wheel = _wheel_bytes()
    wheel_path = tmp_path / "wheels" / "ha_voice-0.2.0-py3-none-any.whl"
    wheel_path.parent.mkdir(parents=True, exist_ok=True)
    wheel_path.write_bytes(wheel)
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--build-ota-release", str(wheel_path)])
    assert cli.main() == 0
    output = capsys.readouterr().out
    assert "OTA release 0.2.0 ready: ha_voice-0.2.0-py3-none-any.whl" in output
    release = load_hub_ota_release(paths["OTA_DIR"])
    assert release is not None
    manifest, raw, signature, published_wheel = release
    assert manifest.version == "0.2.0"
    assert manifest.filename == wheel_path.name
    assert published_wheel.read_bytes() == wheel
    verified = verify_ota_bundle(
        raw, signature.decode("ascii"), wheel, public_key_path, current_version="0.1.0",
    )
    assert verified == manifest


def test_cli_init_ota_keys_refuses_private_dir_inside_ota_dir(tmp_path, monkeypatch, capsys):
    paths = _set_cli_paths(monkeypatch, tmp_path)
    inner = paths["OTA_DIR"] / "keys"
    monkeypatch.setenv("OTA_PRIVATE_KEY_DIR", str(inner))
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--init-ota-keys"])
    assert cli.main() == 1
    output = capsys.readouterr().out
    assert "Keep the OTA private key outside the hub OTA directory." in output
    assert not (inner / "ota_signing.key").exists()
    assert not paths["OTA_PUBLIC_KEY_PATH"].exists()


def test_cli_ota_check_rollback_end_to_end(tmp_path, monkeypatch, capsys):
    paths = _set_cli_paths(monkeypatch, tmp_path)
    root = paths["OTA_ROOT"]
    slots = OtaSlotManager(root)
    wheel = _wheel_bytes()
    slots.stage_and_activate(_manifest("0.2.0", wheel), wheel)
    assert slots.state["pending_slot"] == "b"
    assert slots.state["healthy"] is False

    monkeypatch.setattr(sys, "argv", ["ha-voice", "--ota-check-rollback"])
    assert cli.main() == 0
    assert "Rolled back an unhealthy OTA slot." in capsys.readouterr().out
    state = slots.state
    assert state["active_slot"] == "a"
    assert state["pending_slot"] is None
    assert state["healthy"] is True
    assert state["failed_versions"] == ["0.2.0"]
    assert _current_slot(root) == "a"

    monkeypatch.setattr(sys, "argv", ["ha-voice", "--ota-check-rollback"])
    assert cli.main() == 0
    assert "No OTA rollback needed." in capsys.readouterr().out
    assert slots.state["failed_versions"] == ["0.2.0"]


def test_cli_ota_check_rollback_boot_attempt_end_to_end(tmp_path, monkeypatch, capsys):
    paths = _set_cli_paths(monkeypatch, tmp_path)
    root = paths["OTA_ROOT"]
    slots = OtaSlotManager(root)
    wheel = _wheel_bytes()
    slots.stage_and_activate(_manifest("0.2.0", wheel), wheel)

    monkeypatch.setattr(sys, "argv", ["ha-voice", "--ota-check-rollback", "--ota-boot"])
    assert cli.main() == 0
    assert "No OTA rollback needed." in capsys.readouterr().out
    assert slots.state["boot_attempted"] is True
    assert slots.state["pending_slot"] == "b"

    monkeypatch.setattr(sys, "argv", ["ha-voice", "--ota-check-rollback", "--ota-boot"])
    assert cli.main() == 0
    assert "Rolled back an unhealthy OTA slot." in capsys.readouterr().out
    state = slots.state
    assert state["active_slot"] == "a"
    assert state["pending_slot"] is None
    assert state["failed_versions"] == ["0.2.0"]
