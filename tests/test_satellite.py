import asyncio
import hashlib
import json
import logging
import ssl
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID
from pydantic import ValidationError
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import InvalidStatus

from ha_voice import cli, hub_server
from ha_voice.audio import PLAY_RATE
from ha_voice.config import Settings
from ha_voice.hub_server import RemoteAudioBridge, VoiceHubServer, _Connection, _Satellite
from ha_voice.live_client import LiveClient
from ha_voice.policy import OFFICE_ONLY_TOOLS
from ha_voice.satellite_client import SatelliteClient
from ha_voice.satellite_protocol import (
    AUDIO_DOWN, AUDIO_UP, MAX_AUDIO_FRAME, MAX_AUDIO_PCM, MAX_CONTROL_FRAME, WIRE_LOGGER,
    SatelliteRegistry, decode_control, encode_control, init_hub_tls, make_client_ssl_context,
    make_server_ssl_context, pack_audio, unpack_audio,
)
from ha_voice.telemetry import pcm_stats
from ha_voice.wake_word import make_sleep_chime, make_wake_chime


async def _wait_until(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Condition was not met before timeout.")
        await asyncio.sleep(0.005)


@pytest.mark.parametrize("direction", [AUDIO_UP, AUDIO_DOWN])
def test_audio_frames_roundtrip(direction):
    pcm = b"\x01\x00\x02\x00"
    frame = pack_audio(direction, pcm)
    assert frame == bytes((direction,)) + pcm
    assert unpack_audio(frame) == (direction, pcm)


@pytest.mark.parametrize("direction", [0, 3, 0xFF, -1, True])
def test_pack_audio_rejects_unknown_direction(direction):
    with pytest.raises(ValueError, match="Unknown audio direction"):
        pack_audio(direction, b"\x00\x00")


def test_unpack_audio_rejects_unknown_direction_and_empty_frame():
    with pytest.raises(ValueError, match="Missing audio direction"):
        unpack_audio(b"")
    with pytest.raises(ValueError, match="Unknown audio direction"):
        unpack_audio(bytes((0x7F,)) + b"\x00\x00")


def test_audio_frames_reject_empty_odd_and_oversized_pcm():
    for pcm in (b"", b"\x00", b"\x00\x01\x02"):
        with pytest.raises(ValueError, match="Invalid PCM16 frame size"):
            pack_audio(AUDIO_UP, pcm)
    for frame in (bytes([AUDIO_UP]), bytes([AUDIO_UP, 0, 1, 2])):
        with pytest.raises(ValueError, match="Invalid PCM16 frame size"):
            unpack_audio(frame)

    assert MAX_AUDIO_FRAME == 64 * 1024
    assert MAX_AUDIO_PCM == (MAX_AUDIO_FRAME - 1) & ~1
    maximum = b"\x00" * MAX_AUDIO_PCM
    assert unpack_audio(pack_audio(AUDIO_UP, maximum)) == (AUDIO_UP, maximum)
    oversized = b"\x00" * (MAX_AUDIO_PCM + 2)
    with pytest.raises(ValueError, match="Invalid PCM16 frame size"):
        pack_audio(AUDIO_UP, oversized)
    with pytest.raises(ValueError, match="Invalid PCM16 frame size"):
        unpack_audio(bytes((AUDIO_UP,)) + oversized)
    with pytest.raises(ValueError, match="Invalid PCM16 frame size"):
        unpack_audio(bytes((AUDIO_UP,)) + b"\x00" * (MAX_AUDIO_FRAME))


def test_control_messages_roundtrip():
    raw = encode_control("wake", rms=123.5, prob=0.9)
    assert isinstance(raw, str)
    assert json.loads(raw) == {"type": "wake", "rms": 123.5, "prob": 0.9}
    assert decode_control(raw) == {"type": "wake", "rms": 123.5, "prob": 0.9}


def test_control_messages_reject_invalid_type_and_oversized_frames():
    assert MAX_CONTROL_FRAME == 4 * 1024
    with pytest.raises(ValueError, match="Invalid control message type"):
        encode_control("")
    with pytest.raises(ValueError, match="Invalid control message type"):
        encode_control("wake", **{"type": "spoof"})
    with pytest.raises(ValueError, match="Control message too large"):
        encode_control("wake", data="x" * 5000)
    with pytest.raises(ValueError, match="Invalid control message size"):
        decode_control("x" * (MAX_CONTROL_FRAME + 1))
    with pytest.raises(ValueError, match="Invalid control message size"):
        decode_control("é" * 2050)
    accepted = encode_control("wake", data="x" * 100)
    assert decode_control(accepted)["data"] == "x" * 100


@pytest.mark.parametrize("raw", [
    "", "{", '{"type":"wake","rms":NaN}', '{"type":"wake","rms":Infinity}', "not json",
])
def test_decode_control_rejects_invalid_json(raw):
    with pytest.raises(ValueError, match="Invalid control JSON"):
        decode_control(raw)


@pytest.mark.parametrize("raw", ["[]", '"text"', "null", "123", "true"])
def test_decode_control_rejects_non_object_payloads(raw):
    with pytest.raises(ValueError, match="Control message must be an object"):
        decode_control(raw)


def test_registry_provision_stores_only_digest_and_authenticates(tmp_path):
    path = tmp_path / "satellites.json"
    registry = SatelliteRegistry(path)
    token = registry.provision("office")
    raw = path.read_text(encoding="utf-8")
    assert token not in raw
    data = json.loads(raw)
    assert set(data) == {"office"}
    assert set(data["office"]) == {"token_sha256", "created_at"}
    assert data["office"]["token_sha256"] == hashlib.sha256(token.encode("utf-8")).hexdigest()
    assert registry.authenticate(token) == "office"
    assert registry.authenticate("wrong-token") is None
    assert registry.authenticate("") is None
    assert not list(tmp_path.glob("*.satellites.tmp"))
    with pytest.raises(ValueError, match="Unknown room"):
        registry.provision("attic")


def test_registry_provision_rotates_and_preserves_other_rooms(tmp_path):
    path = tmp_path / "satellites.json"
    registry = SatelliteRegistry(path)
    first = registry.provision("office")
    living = registry.provision("living_room")
    second = registry.provision("OFFICE")
    assert registry.authenticate(first) is None
    assert registry.authenticate(second) == "office"
    assert registry.authenticate(living) == "living_room"
    raw = path.read_text(encoding="utf-8")
    assert first not in raw
    assert second not in raw
    assert living not in raw
    assert set(json.loads(raw)) == {"office", "living_room"}


def test_registry_reuses_parsed_entries_until_external_rotation(tmp_path, monkeypatch):
    path = tmp_path / "satellites.json"
    rotating = SatelliteRegistry(path)
    token = rotating.provision("office")
    registry = SatelliteRegistry(path)
    reads = []
    read_text = Path.read_text

    def counted_read(file, *args, **kwargs):
        if file == path:
            reads.append(file)
        return read_text(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted_read)
    digest = hashlib.sha256(token.encode()).hexdigest()
    assert registry.authenticate(token) == "office"
    assert registry.is_digest_valid("office", digest)
    assert len(reads) == 1
    replacement = rotating.provision("office")
    assert not registry.is_digest_valid("office", digest)
    assert registry.authenticate(replacement) == "office"
    assert len(reads) == 3  # One read to merge the rotation, one for the reader's new snapshot.


def test_init_hub_tls_generates_ca_and_server_cert_with_sans(tmp_path):
    tls_dir = tmp_path / "tls"
    ca_cert_path, cert_path, key_path = init_hub_tls(tls_dir)
    assert ca_cert_path == tls_dir / "hub_ca.crt"
    assert cert_path == tls_dir / "hub_server.crt"
    assert key_path == tls_dir / "hub_server.key"
    for name in ("hub_ca.crt", "hub_server.crt", "hub_server.key"):
        assert (tls_dir / name).is_file()
    assert (tmp_path / "tls_ca" / "hub_ca.key").is_file()
    assert not list(tls_dir.rglob("hub_ca.key"))
    assert not list(tls_dir.glob("*.tls.tmp"))

    ca_cert = x509.load_pem_x509_certificate(ca_cert_path.read_bytes())
    server_cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    assert ca_cert.subject == ca_cert.issuer
    assert ca_cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is True
    assert server_cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is False
    assert server_cert.issuer == ca_cert.subject
    assert ExtendedKeyUsageOID.SERVER_AUTH in server_cert.extensions.get_extension_for_class(
        x509.ExtendedKeyUsage,
    ).value
    san = server_cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert {str(ip) for ip in san.get_values_for_type(x509.IPAddress)} == {"127.0.0.1"}
    assert san.get_values_for_type(x509.DNSName) == ["localhost"]

    ca_cert.verify_directly_issued_by(ca_cert)
    server_cert.verify_directly_issued_by(ca_cert)
    original = cert_path.read_bytes()
    with pytest.raises(FileExistsError):
        init_hub_tls(tls_dir)
    assert cert_path.read_bytes() == original


def test_init_hub_tls_requires_at_least_one_san(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        init_hub_tls(tmp_path / "empty", san_ips=(), san_dns=())


async def _start_tls_echo(tmp_path):
    ca_cert_path, cert_path, key_path = init_hub_tls(tmp_path / "tls")
    server_ssl = make_server_ssl_context(cert_path, key_path)

    async def handle(reader, writer):
        try:
            data = await reader.readline()
            writer.write(b"echo:" + data)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0, ssl=server_ssl)
    port = server.sockets[0].getsockname()[1]
    return server, port, ca_cert_path


async def test_loopback_tls_handshake_with_trusted_ca_and_sans(tmp_path):
    server, port, ca_cert_path = await _start_tls_echo(tmp_path)
    try:
        for hostname in ("127.0.0.1", "localhost"):
            reader, writer = await asyncio.wait_for(asyncio.open_connection(
                "127.0.0.1", port, ssl=make_client_ssl_context(ca_cert_path), server_hostname=hostname,
            ), 2)
            try:
                writer.write(b"ping\n")
                await writer.drain()
                assert await asyncio.wait_for(reader.readline(), 2) == b"echo:ping\n"
            finally:
                writer.close()
                await writer.wait_closed()
    finally:
        server.close()
        await server.wait_closed()


async def test_loopback_tls_rejects_untrusted_ca_and_hostname_mismatch(tmp_path):
    server, port, ca_cert_path = await _start_tls_echo(tmp_path / "hub")
    wrong_ca, _, _ = init_hub_tls(tmp_path / "other" / "tls")
    try:
        with pytest.raises(ssl.SSLCertVerificationError):
            await asyncio.wait_for(asyncio.open_connection(
                "127.0.0.1", port, ssl=make_client_ssl_context(wrong_ca), server_hostname="127.0.0.1",
            ), 2)
        with pytest.raises(ssl.SSLCertVerificationError):
            await asyncio.wait_for(asyncio.open_connection(
                "127.0.0.1", port, ssl=make_client_ssl_context(ca_cert_path),
                server_hostname="evil.example.test",
            ), 2)
    finally:
        server.close()
        await server.wait_closed()


def test_remote_audio_bridge_feed_mic_updates_speech_and_bounds_queue(monkeypatch):
    now = 100.0
    monkeypatch.setattr(hub_server, "time", SimpleNamespace(monotonic=lambda: now))
    bridge = RemoteAudioBridge()
    assert bridge.last_speech_time() == 100.0
    voiced = b"\x00\x04" * 800
    silence = b"\x00" * 1600
    bridge.feed_mic(silence, 150.0)
    assert bridge.last_speech_time() == 100.0
    bridge.feed_mic(voiced, 200.0)
    assert bridge.last_speech_time() == 200.0
    assert bridge.mic_queue.get_nowait() == (silence, 150.0)
    assert bridge.mic_queue.get_nowait() == (voiced, 200.0)

    for index in range(70):
        bridge.feed_mic(voiced, 300.0 + index)
    assert bridge.mic_queue.qsize() == 60
    remaining = []
    while not bridge.mic_queue.empty():
        remaining.append(bridge.mic_queue.get_nowait())
    assert [timestamp for _, timestamp in remaining] == [300.0 + index for index in range(10, 70)]
    assert bridge.last_speech_time() == 369.0


def test_remote_audio_bridge_enqueue_output_queues_down_frames_and_echo(monkeypatch):
    now = 100.0
    monkeypatch.setattr(hub_server, "time", SimpleNamespace(monotonic=lambda: now))
    queue = asyncio.Queue()
    bridge = RemoteAudioBridge(queue, vad_rms=90.0)
    assert not bridge.output_pending()
    assert not bridge.is_playback_echo(100.0)
    pcm24 = b"\x01\x00\x02\x00" * 400
    duration = len(pcm24) / (2 * PLAY_RATE)
    bridge.enqueue_output(pcm24)
    assert queue.qsize() == 1
    frame = queue.get_nowait()
    assert isinstance(frame, bytes)
    direction, pcm = unpack_audio(frame)
    assert direction == AUDIO_DOWN
    assert pcm == pcm24
    assert bridge.output_pending()
    assert bridge.is_playback_echo(100.0)
    assert bridge.is_playback_echo(100.0 + duration + 0.15)
    assert not bridge.is_playback_echo(100.0 + duration + 0.17)
    now = 100.0 + duration + 0.001
    assert not bridge.output_pending()
    assert bridge.is_playback_echo(now)

    bridge.enqueue_output(b"\x01\x00\x00")
    assert queue.empty()
    large = b"\x00\x01" * ((MAX_AUDIO_PCM // 2) + 2)
    bridge.enqueue_output(large)
    frames = []
    while not queue.empty():
        frames.append(unpack_audio(queue.get_nowait()))
    assert all(direction == AUDIO_DOWN for direction, _ in frames)
    assert b"".join(pcm for _, pcm in frames) == large
    assert len(frames) == 2


def test_remote_audio_bridge_clear_output_flushes_audio_and_enqueues_control(monkeypatch):
    now = 100.0
    monkeypatch.setattr(hub_server, "time", SimpleNamespace(monotonic=lambda: now))
    queue = asyncio.Queue(maxsize=10)
    bridge = RemoteAudioBridge(queue, vad_rms=90.0)
    queue.put_nowait(encode_control("session_start", play_chime=True))
    bridge.enqueue_output(b"\x01\x00" * 800)
    bridge.enqueue_output(b"\x02\x00" * 800)
    assert bridge.output_pending()
    bridge.clear_output()
    assert queue.qsize() == 1
    assert decode_control(queue.get_nowait()) == {"type": "clear_output"}
    assert bridge._playback_until == 0.0
    assert not bridge.output_pending()
    assert not bridge.is_playback_echo(100.0)


async def test_hub_writer_suppresses_session_start_when_alarm_is_locked(tmp_path):
    hub = VoiceHubServer(Settings(satellites_path=tmp_path / "satellites.json"))
    token = hub.registry.provision("office")
    sent = []
    ready = asyncio.Event()

    async def send(frame):
        sent.append(decode_control(frame))
        ready.set()

    satellite = _Satellite("office", SimpleNamespace(send=send), hashlib.sha256(token.encode()).hexdigest())
    satellite.control("session_start", play_chime=True)
    satellite.control("session_end", play_sleep_chime=False)
    assert not hub.alarm_allows()
    task = asyncio.create_task(hub._write(satellite))
    try:
        await asyncio.wait_for(ready.wait(), 1)
        assert sent == [{"type": "session_end", "play_sleep_chime": False}]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _make_hub(tmp_path, *, arbitration_ms=120, wake_chime_enabled=True):
    ca_cert, cert, key = init_hub_tls(tmp_path / "tls")
    settings = Settings(
        hub_bind_host="127.0.0.1",
        hub_port=8765,
        hub_tls_cert_path=cert,
        hub_tls_key_path=key,
        hub_ca_cert_path=ca_cert,
        satellite_ca_cert_path=ca_cert,
        satellites_path=tmp_path / "satellites.json",
        hub_arbitration_ms=arbitration_ms,
        wake_chime_enabled=wake_chime_enabled,
        ha_dry_run=True,
        alarm_guard_enabled=False,
        voice_id_enabled=True,
        debug_log_path=tmp_path / "debug.jsonl",
        google_client_secret_path=tmp_path / "google_secret.json",
        google_tokens_path=tmp_path / "google_tokens.json",
        usage_ledger_path=tmp_path / "usage.json",
        data_dir=tmp_path,
    )
    hub = VoiceHubServer(settings)
    hub.ha = SimpleNamespace()
    hub.google = SimpleNamespace()
    hub.voice_verifier = SimpleNamespace(clear_grace=Mock())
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


async def _connect_ws(port, ssl_context, headers=None):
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


async def _recv_control(socket, timeout=1.0):
    raw = await asyncio.wait_for(socket.recv(), timeout)
    assert isinstance(raw, str)
    return decode_control(raw)


def _provision(settings, *rooms):
    registry = SatelliteRegistry(settings.satellites_path)
    return {room: registry.provision(room) for room in rooms}


def _waiting_run_session(started_event, started_rooms):
    async def fake_run_session(self, *, audio=None, ignore_voice_before_ts=0.0):
        started_rooms.append(self.settings.default_room)
        started_event.set()
        await asyncio.Future()

    return fake_run_session


async def test_hub_rejects_missing_and_invalid_bearer_tokens_without_logging_them(tmp_path, caplog):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path)
    valid_token = _provision(settings, "office")["office"]
    invalid_token = "INVALID_TOKEN_CANARY_ABC123"
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        with caplog.at_level(logging.DEBUG):
            for headers in (
                None,
                {"Authorization": f"Bearer {invalid_token}"},
                {"Authorization": f"Basic {invalid_token}"},
            ):
                with pytest.raises(InvalidStatus) as exc:
                    socket = await _connect_ws(port, client_ssl, headers)
                    await socket.close()
                assert exc.value.response.status_code == 401
        assert invalid_token not in caplog.text
        assert valid_token not in caplog.text
        assert hub._satellites == {}


async def test_hub_token_rotation_revokes_connected_satellite_on_ping(tmp_path, monkeypatch):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path, arbitration_ms=0)
    token = _provision(settings, "office")["office"]
    started = asyncio.Event()
    monkeypatch.setattr(LiveClient, "run_session", _waiting_run_session(started, []))
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        socket = await _connect_ws(port, client_ssl, {"Authorization": f"Bearer {token}"})
        try:
            await socket.send(encode_control("wake", rms=180.0, prob=0.9))
            assert (await _recv_control(socket))["type"] == "session_start"
            await asyncio.wait_for(started.wait(), 1)
            await socket.send(encode_control("ping"))
            assert await _recv_control(socket) == {"type": "pong"}
            hub.voice_verifier.clear_grace.reset_mock()
            fresh_token = _provision(settings, "office")["office"]
            await socket.send(encode_control("ping"))
            await asyncio.wait_for(socket.wait_closed(), 2)
            assert socket.close_code == 4401
            await _wait_until(lambda: "office" not in hub._satellites and hub._session_task is None)
            hub.voice_verifier.clear_grace.assert_called_once()
            assert not hub.registry.is_digest_valid("office", hashlib.sha256(token.encode()).hexdigest())
            assert hub.registry.authenticate(fresh_token) == "office"
        finally:
            await socket.close()


async def test_hub_uses_authenticated_room_and_ignores_spoofed_wake_fields(tmp_path, monkeypatch):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path, arbitration_ms=0)
    token = _provision(settings, "living_room")["living_room"]
    captured = {}
    captured_event = asyncio.Event()

    async def fake_run_session(self, *, audio=None, ignore_voice_before_ts=0.0):
        captured["room"] = self.settings.default_room
        config = self._config()
        captured["tools"] = {tool.name for tool in config.tools[0].function_declarations}
        captured["instruction"] = config.system_instruction
        captured_event.set()
        await asyncio.Future()

    monkeypatch.setattr(LiveClient, "run_session", fake_run_session)
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        socket = await _connect_ws(port, client_ssl, {"Authorization": f"Bearer {token}"})
        try:
            await _wait_until(lambda: "living_room" in hub._satellites)
            await socket.send(encode_control(
                "wake", rms=180.0, prob=0.9,
                room="office", target_room="office", default_room="office",
            ))
            assert await _recv_control(socket) == {"type": "session_start", "play_chime": True}
            await asyncio.wait_for(captured_event.wait(), 1)
            assert captured["room"] == "living_room"
            assert captured["tools"].isdisjoint(OFFICE_ONLY_TOOLS)
            assert "Office Gmail and Google Calendar tools" not in captured["instruction"]
        finally:
            await socket.close()


@pytest.mark.parametrize(("state", "connected"), [("armed_away", True), (None, False)])
async def test_hub_wake_is_denied_alarm_locked_without_starting_live_session(
    tmp_path, monkeypatch, state, connected,
):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path)
    token = _provision(settings, "living_room")["living_room"]
    started = []

    async def fake_run_session(self, *, audio=None, ignore_voice_before_ts=0.0):
        started.append(self.settings.default_room)
        return True

    monkeypatch.setattr(LiveClient, "run_session", fake_run_session)
    await hub.alarm_guard._update(state, connected=connected)
    assert not hub.alarm_allows()
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        socket = await _connect_ws(port, client_ssl, {"Authorization": f"Bearer {token}"})
        try:
            await _wait_until(lambda: "living_room" in hub._satellites)
            await socket.send(encode_control("wake", rms=200.0, prob=0.9))
            assert await _recv_control(socket) == {"type": "session_denied", "reason": "alarm_locked"}
            await asyncio.sleep(0.02)
            assert started == []
            assert hub._session_task is None
            assert hub._active is None
        finally:
            await socket.close()


async def test_hub_multi_room_arbitration_picks_higher_rms_satellite(tmp_path, monkeypatch):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path, arbitration_ms=150)
    tokens = _provision(settings, "office", "living_room")
    started_rooms = []
    started_event = asyncio.Event()
    monkeypatch.setattr(
        LiveClient, "run_session", _waiting_run_session(started_event, started_rooms),
    )
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        office = await _connect_ws(port, client_ssl, {"Authorization": f"Bearer {tokens['office']}"})
        living = await _connect_ws(
            port, client_ssl, {"Authorization": f"Bearer {tokens['living_room']}"},
        )
        try:
            await _wait_until(lambda: {"office", "living_room"} <= set(hub._satellites))
            await office.send(encode_control("wake", rms=120.0, prob=0.9))
            await _wait_until(lambda: len(hub._candidates) == 1)
            await living.send(encode_control("wake", rms=240.0, prob=0.9))
            assert await _recv_control(office) == {
                "type": "session_denied", "reason": "lost_arbitration",
            }
            assert await _recv_control(living) == {"type": "session_start", "play_chime": True}
            await asyncio.wait_for(started_event.wait(), 1)
            assert started_rooms == ["living_room"]
        finally:
            await office.close()
            await living.close()


async def test_hub_single_satellite_wake_starts_without_arbitration_delay(tmp_path, monkeypatch):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path, arbitration_ms=500)
    token = _provision(settings, "living_room")["living_room"]
    started_rooms = []
    started_event = asyncio.Event()
    monkeypatch.setattr(
        LiveClient, "run_session", _waiting_run_session(started_event, started_rooms),
    )
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        socket = await _connect_ws(port, client_ssl, {"Authorization": f"Bearer {token}"})
        try:
            await _wait_until(lambda: "living_room" in hub._satellites)
            sent_at = time.monotonic()
            await socket.send(encode_control("wake", rms=180.0, prob=0.9))
            response = await asyncio.wait_for(_recv_control(socket), 0.3)
            elapsed = time.monotonic() - sent_at
            assert response == {"type": "session_start", "play_chime": True}
            assert elapsed < 0.3
            assert hub._arbitration_task is None
            await asyncio.wait_for(started_event.wait(), 1)
        finally:
            await socket.close()


async def test_hub_alarm_arming_mid_session_ends_session_clears_audio_and_grace(tmp_path, monkeypatch):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path)
    token = _provision(settings, "office")["office"]
    started_rooms = []
    started_event = asyncio.Event()
    monkeypatch.setattr(
        LiveClient, "run_session", _waiting_run_session(started_event, started_rooms),
    )
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        socket = await _connect_ws(port, client_ssl, {"Authorization": f"Bearer {token}"})
        try:
            await _wait_until(lambda: "office" in hub._satellites)
            await socket.send(encode_control("wake", rms=200.0, prob=0.9))
            assert await _recv_control(socket) == {"type": "session_start", "play_chime": True}
            await asyncio.wait_for(started_event.wait(), 1)
            assert hub._active is not None and hub._active.bridge is not None
            hub.voice_verifier.clear_grace.reset_mock()

            await hub.alarm_guard._update("armed_away", connected=True)
            received = []
            for _ in range(5):
                message = await _recv_control(socket)
                received.append(message)
                if message["type"] == "session_end":
                    break
            assert received == [
                {"type": "clear_output"},
                {"type": "session_end", "play_sleep_chime": False},
            ]
            hub.voice_verifier.clear_grace.assert_called_once()
            await _wait_until(lambda: hub._active is None and hub._session_task is None)
            assert started_rooms == ["office"]
        finally:
            await socket.close()


async def test_hub_audio_framing_roundtrip_and_clean_session_end(tmp_path, monkeypatch):
    hub, settings, ca_cert, cert, key = await _make_hub(tmp_path)
    token = _provision(settings, "living_room")["living_room"]
    pcm_up = b"\x00\x04" * 800
    pcm_down = b"\x10\x00\x20\x00" * 400
    mic_received = {}
    mic_got = asyncio.Event()
    finish = asyncio.Event()
    captured_room = {}

    async def fake_run_session(self, *, audio=None, ignore_voice_before_ts=0.0):
        captured_room["room"] = self.settings.default_room
        pcm, _timestamp = await asyncio.wait_for(audio.mic_queue.get(), 1)
        mic_received["pcm"] = pcm
        mic_got.set()
        audio.enqueue_output(pcm_down)
        await asyncio.wait_for(finish.wait(), 1)
        return True

    monkeypatch.setattr(LiveClient, "run_session", fake_run_session)
    async with _serve_hub(hub, ca_cert, cert, key) as (port, client_ssl):
        socket = await _connect_ws(port, client_ssl, {"Authorization": f"Bearer {token}"})
        try:
            await _wait_until(lambda: "living_room" in hub._satellites)
            await socket.send(encode_control("wake", rms=200.0, prob=0.9))
            assert await _recv_control(socket) == {"type": "session_start", "play_chime": True}
            await socket.send(pack_audio(AUDIO_UP, pcm_up))
            await asyncio.wait_for(mic_got.wait(), 1)
            assert mic_received["pcm"] == pcm_up
            frame = await asyncio.wait_for(socket.recv(), 1)
            assert isinstance(frame, bytes)
            direction, pcm = unpack_audio(frame)
            assert direction == AUDIO_DOWN
            assert pcm == pcm_down
            finish.set()
            assert await _recv_control(socket) == {
                "type": "session_end", "play_sleep_chime": True,
            }
            assert captured_room["room"] == "living_room"
        finally:
            await socket.close()


class _StopLink(Exception):
    pass


class _FakeAudio:
    def __init__(self):
        self.mic_queue = asyncio.Queue(maxsize=50)
        self.enqueued = []
        self.clear_count = 0

    def enqueue_output(self, pcm):
        self.enqueued.append(pcm)

    def clear_output(self):
        self.clear_count += 1

    def output_pending(self):
        return False

    def last_speech_time(self):
        return time.monotonic()


class _FakeDetector:
    def __init__(self, wake_pcm):
        self.wake_pcm = wake_pcm
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def process_pcm16(self, pcm):
        if pcm == b"STOP":
            raise _StopLink
        if pcm == self.wake_pcm:
            return 0.9
        return None


class _FakeSatelliteSocket:
    def __init__(self, incoming, *, expected_uploads=0):
        self.incoming = asyncio.Queue()
        for item in incoming:
            self.incoming.put_nowait(item)
        self.sent = []
        self.expected_uploads = expected_uploads
        self.uploaded = 0
        self.upload_ready = asyncio.Event()
        self.decision_served = False
        self.wake_sent = asyncio.Event()

    async def send(self, data):
        self.sent.append(data)
        await asyncio.sleep(0)
        if isinstance(data, bytes):
            direction, _ = unpack_audio(data)
            if direction == AUDIO_UP:
                self.uploaded += 1
                if self.uploaded >= self.expected_uploads:
                    self.upload_ready.set()
        else:
            message = decode_control(data)
            if message.get("type") == "wake":
                self.wake_sent.set()

    async def recv(self):
        if not self.decision_served:
            await self.wake_sent.wait()
            self.decision_served = True
            return await self.incoming.get()
        await self.upload_ready.wait()
        return await self.incoming.get()


async def _stop_run_link(task, detector, audio):
    try:
        await _wait_until(lambda: detector.reset_count >= 2)
        audio.mic_queue.put_nowait((b"STOP", time.monotonic()))
        with pytest.raises(_StopLink):
            await asyncio.wait_for(task, 1)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_satellite_client_session_denied_drops_audio_without_chime():
    wake_pcm = b"\x00\x04" * 800
    post_one = b"\x01\x04" * 800
    post_two = b"\x02\x04" * 800
    audio = _FakeAudio()
    for chunk, timestamp in ((wake_pcm, 1.0), (post_one, 1.01), (post_two, 1.02)):
        audio.mic_queue.put_nowait((chunk, timestamp))
    detector = _FakeDetector(wake_pcm)
    socket = _FakeSatelliteSocket([encode_control("session_denied", reason="lost_arbitration")])
    client = SatelliteClient(Settings(wake_word_cooldown_s=0.0))
    task = asyncio.create_task(client._run_link(socket, audio, detector))
    await _stop_run_link(task, detector, audio)

    assert audio.enqueued == []
    assert audio.clear_count == 0
    assert audio.mic_queue.empty()
    assert len(socket.sent) == 1
    wake = decode_control(socket.sent[0])
    assert wake == {
        "type": "wake", "rms": pytest.approx(pcm_stats(wake_pcm)[0]), "prob": 0.9,
    }
    assert detector.reset_count >= 2


async def test_satellite_client_session_start_chimes_uploads_and_plays_downlink():
    wake_pcm = b"\x00\x04" * 800
    post_one = b"\x01\x04" * 800
    post_two = b"\x02\x04" * 800
    down_pcm = b"\x10\x00\x20\x00"
    audio = _FakeAudio()
    for chunk, timestamp in ((wake_pcm, 1.0), (post_one, 1.01), (post_two, 1.02)):
        audio.mic_queue.put_nowait((chunk, timestamp))
    detector = _FakeDetector(wake_pcm)
    socket = _FakeSatelliteSocket(
        [
            encode_control("session_start", play_chime=True),
            pack_audio(AUDIO_DOWN, down_pcm),
            encode_control("clear_output"),
            encode_control("session_end", play_sleep_chime=True),
        ],
        expected_uploads=2,
    )
    client = SatelliteClient(Settings(wake_word_cooldown_s=0.0))
    task = asyncio.create_task(client._run_link(socket, audio, detector))
    await _stop_run_link(task, detector, audio)

    wake = decode_control(socket.sent[0])
    assert wake == {
        "type": "wake", "rms": pytest.approx(pcm_stats(wake_pcm)[0]), "prob": 0.9,
    }
    uploads = [unpack_audio(frame) for frame in socket.sent[1:]]
    assert uploads == [(AUDIO_UP, post_one), (AUDIO_UP, post_two)]
    assert audio.enqueued == [make_wake_chime(), down_pcm, make_sleep_chime()]
    assert audio.clear_count == 1
    assert audio.mic_queue.empty()


@pytest.mark.parametrize("field", ["satellites_path", "hub_tls_key_path"])
def test_settings_rejects_debug_log_colliding_with_satellite_protection(tmp_path, field):
    protected = tmp_path / "protected"
    with pytest.raises(ValidationError, match="cannot collide with the satellite registry or TLS files"):
        Settings(debug_log_path=protected, **{field: protected})


def test_settings_rejects_debug_log_rotation_colliding_with_satellites_path(tmp_path):
    with pytest.raises(ValidationError, match="cannot collide"):
        Settings(
            debug_log_path=tmp_path / "trace.jsonl",
            satellites_path=tmp_path / "trace.jsonl.1",
        )


def test_settings_accepts_distinct_debug_and_satellite_paths(tmp_path):
    settings = Settings(
        debug_log_path=tmp_path / "debug.jsonl",
        satellites_path=tmp_path / "satellites.json",
        hub_tls_key_path=tmp_path / "tls" / "hub_server.key",
        hub_tls_cert_path=tmp_path / "tls" / "hub_server.crt",
        hub_ca_cert_path=tmp_path / "tls" / "hub_ca.crt",
        satellite_ca_cert_path=tmp_path / "tls" / "hub_ca.crt",
        google_client_secret_path=tmp_path / "secret.json",
        google_tokens_path=tmp_path / "tokens.json",
        usage_ledger_path=tmp_path / "usage.json",
    )
    assert settings.debug_log_path == tmp_path / "debug.jsonl"
    assert settings.satellite_hub_url == "wss://voice-hub.local:8765"


@pytest.mark.parametrize("url", [
    "http://192.0.2.10:8765",
    "ws://192.0.2.10:8765",
    "https://192.0.2.10:8765",
    "wss://user:pass@192.0.2.10:8765",
    "wss://192.0.2.10:8765?x=1",
    "wss://192.0.2.10:8765#frag",
    "wss://:0",
    "wss:///path",
    "wss://192.0.2.10:0",
])
async def test_satellite_client_rejects_non_wss_or_unsafe_hub_urls(url):
    settings = Settings(satellite_token="valid-token-value", satellite_hub_url=url)
    with pytest.raises(ValueError, match="Use a wss:// hub URL"):
        await SatelliteClient(settings).run()


def test_cli_provision_satellite_normalizes_room_and_prints_token_once(monkeypatch, capsys):
    calls = {}

    class FakeRegistry:
        def __init__(self, path, *, known_rooms):
            calls["path"] = path

        def provision(self, room):
            calls["room"] = room
            return "TOKEN_PRINTED_ONCE_CANARY"

    monkeypatch.setattr(cli, "SatelliteRegistry", FakeRegistry)
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--provision-satellite", "OFFICE", "--allow-non-tty-token"])
    assert cli.main() == 0
    assert calls["room"] == "office"
    assert calls["path"].name == "satellites.json"
    output = capsys.readouterr().out
    assert "Satellite token for office" in output
    assert "TOKEN_PRINTED_ONCE_CANARY" in output


def test_cli_provision_satellite_rejects_unknown_room(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "SatelliteRegistry", Mock(side_effect=AssertionError("must not provision unknown room")),
    )
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--provision-satellite", "attic"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--provision-satellite requires a known room" in capsys.readouterr().err


def test_cli_main_dispatches_init_hub_tls(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--init-hub-tls"])
    captured = {}

    async def run(args, settings):
        captured["init_hub_tls"] = args.init_hub_tls
        return 0

    monkeypatch.setattr(cli, "_run", run)
    assert cli.main() == 0
    assert captured == {"init_hub_tls": True}


async def test_cli_run_init_hub_tls_generates_standard_tls_files(tmp_path, capsys):
    tls_dir = tmp_path / "tls"
    settings = Settings(
        hub_tls_cert_path=tls_dir / "hub_server.crt",
        hub_tls_key_path=tls_dir / "hub_server.key",
        hub_ca_cert_path=tls_dir / "hub_ca.crt",
        satellite_ca_cert_path=tls_dir / "hub_ca.crt",
        hub_tls_san_ips=("192.0.2.10",),
        hub_tls_san_dns=("voice-hub.local",),
        satellites_path=tmp_path / "satellites.json",
        debug_log_path=tmp_path / "debug.jsonl",
        google_client_secret_path=tmp_path / "secret.json",
        google_tokens_path=tmp_path / "tokens.json",
        usage_ledger_path=tmp_path / "usage.json",
        data_dir=tmp_path,
    )
    assert await cli._run(SimpleNamespace(init_hub_tls=True), settings) == 0
    for name in ("hub_ca.crt", "hub_server.crt", "hub_server.key"):
        assert (tls_dir / name).is_file()
    assert (tmp_path / "tls_ca" / "hub_ca.key").is_file()
    assert not (tls_dir / "hub_ca.key").exists()
    cert = x509.load_pem_x509_certificate(settings.hub_tls_cert_path.read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert [str(ip) for ip in san.get_values_for_type(x509.IPAddress)] == ["192.0.2.10"]
    assert san.get_values_for_type(x509.DNSName) == ["voice-hub.local"]
    output = capsys.readouterr().out
    assert "Hub TLS ready. Copy only the CA certificate to your satellites:" in output
    assert str(tls_dir / "hub_ca.crt") in output


async def test_cli_run_init_hub_tls_rejects_nonstandard_filenames(tmp_path):
    tls_dir = tmp_path / "tls"
    settings = Settings(
        hub_tls_cert_path=tls_dir / "hub_server.crt",
        hub_tls_key_path=tls_dir / "other.key",
        hub_ca_cert_path=tls_dir / "hub_ca.crt",
        satellite_ca_cert_path=tls_dir / "hub_ca.crt",
        satellites_path=tmp_path / "satellites.json",
        debug_log_path=tmp_path / "debug.jsonl",
        google_client_secret_path=tmp_path / "secret.json",
        google_tokens_path=tmp_path / "tokens.json",
        usage_ledger_path=tmp_path / "usage.json",
        data_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="standard TLS filenames"):
        await cli._run(SimpleNamespace(init_hub_tls=True), settings)
    assert not tls_dir.exists()


def test_cli_hub_url_requires_satellite(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "ha-voice", "--run", "--hub-url", "wss://127.0.0.1:8765",
    ])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--hub-url requires --satellite" in capsys.readouterr().err


def test_cli_satellite_rejects_non_wss_hub_url(monkeypatch, capsys):
    monkeypatch.setenv("SATELLITE_TOKEN", "valid-token-value")
    monkeypatch.setattr(sys, "argv", [
        "ha-voice", "--satellite", "--hub-url", "http://192.0.2.10:8765",
    ])
    assert cli.main() == 1
    captured = capsys.readouterr()
    assert "Operation failed (ValueError)" in captured.out


def test_cli_satellite_requires_token(monkeypatch, capsys):
    monkeypatch.delenv("SATELLITE_TOKEN", raising=False)
    monkeypatch.setattr(sys, "argv", ["ha-voice", "--satellite"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--satellite requires SATELLITE_TOKEN" in capsys.readouterr().err
