"""Onboarding nodes that already run on the network's CA: certificate durations capped at
the CA's expiry, device config for nodes whose key never reached the server, the
register_existing_node command, and the optional DNS catch-all."""
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import pytest_asyncio
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from jose import jwk, jwt
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.api import certificates as certificates_api
from backend.api import device as device_api
from backend.api import dns as dns_api
from backend.api import nodes as nodes_api
from backend.auth import oidc
from backend.config import settings
from backend.database import get_session
from backend.main import ca_expiring_handler, signing_disabled_handler
from backend.models import (
    AllocatedIP,
    Base,
    Certificate,
    Network,
    NetworkPermission,
    Node,
    User,
)
from backend.scripts import register_existing_node as reg
from backend.services.cert_manager import (
    CA_EXPIRY_MARGIN,
    CAExpiringError,
    CertManager,
    SigningDisabledError,
)
from backend.services.cert_store import host_cert_path, host_key_path, write_cert_store_file
from backend.utils.nebula_cert import cert_info

pytestmark = pytest.mark.skipif(shutil.which("nebula-cert") is None, reason="needs nebula-cert on PATH")

DOMAIN = "example.org"
ADMIN = f"admin@{DOMAIN}"
SUBNET = "10.100.0.0/16"

_PRIVATE = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PRIVATE_PEM = _PRIVATE.private_bytes(
    serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
).decode()
_PUBLIC_JWK = {
    **jwk.construct(
        _PRIVATE.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        ).decode(),
        "RS256",
    ).to_dict(),
    "kid": "test-kid",
}


def admin_token() -> str:
    now = int(time.time())
    claims = {
        "iss": "https://idp.test",
        "aud": "nc-test-client",
        "sub": "google-sub-admin",
        "email": ADMIN,
        "email_verified": True,
        "hd": DOMAIN,
        "iat": now,
        "exp": now + 600,
    }
    return jwt.encode(claims, _PRIVATE_PEM, algorithm="RS256", headers={"kid": "test-kid"})


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _seed_ca(tmp_path: Path, hours: int) -> tuple[Path, Path]:
    """A v2 CURVE25519 CA expiring in `hours`, encrypted into network 1's store like seed_ca.sh."""
    raw = tmp_path / "raw-ca"
    raw.mkdir(exist_ok=True)
    crt, key = raw / "ca.crt", raw / "ca.key"
    for f in (crt, key):
        f.unlink(missing_ok=True)
    subprocess.run(
        ["nebula-cert", "ca", "-name", "Test CA", "-version", "2", "-duration", f"{hours}h",
         "-out-crt", str(crt), "-out-key", str(key)],
        check=True,
    )
    # A CA whose notBefore is "now" can't sign until the clock has passed it: nebula-cert
    # says "ca certificate is expired" otherwise. Some VMs (WSL) step their clock back by
    # a second or two, so leave a margin.
    time.sleep(3)
    store = tmp_path / "certs" / "1"
    store.mkdir(parents=True, exist_ok=True)
    write_cert_store_file(store / "ca.crt", crt.read_text())
    write_cert_store_file(store / "ca.key", key.read_text())
    return store / "ca.crt", store / "ca.key"


@pytest_asyncio.fixture
async def api(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cert_store_path", str(tmp_path / "certs"))
    monkeypatch.setattr(settings, "oidc_issuer_url", "https://idp.test")
    monkeypatch.setattr(settings, "oidc_client_id", "nc-test-client")
    monkeypatch.setattr(settings, "oidc_admin_role_claim", None)
    monkeypatch.setattr(settings, "oidc_allowed_domains", [DOMAIN])
    monkeypatch.setattr(settings, "oidc_admin_emails", [ADMIN])
    monkeypatch.setattr(settings, "require_mfa", False)
    monkeypatch.setattr(settings, "signing_enabled", True)
    monkeypatch.setattr(settings, "dns_catchall_enabled", True)
    monkeypatch.setattr(
        oidc,
        "_get_signing_key_from_jwks",
        lambda token, issuer: _PUBLIC_JWK if jwt.get_unverified_header(token).get("kid") == "test-kid" else None,
    )

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with sessions() as s:
        s.add(Network(name="net", subnet_cidr=SUBNET))
        owner = User(oidc_sub="google-sub-admin", email=ADMIN, system_role="user")
        s.add(owner)
        await s.flush()
        s.add(NetworkPermission(user_id=owner.id, network_id=1, role="owner", can_manage_nodes=True))
        await s.commit()

    async def _session():
        async with sessions() as s:
            try:
                yield s
                await s.commit()
            except Exception:
                await s.rollback()
                raise

    app = FastAPI()
    for router in (certificates_api.router, device_api.router, nodes_api.router):
        app.include_router(router)
    app.add_exception_handler(SigningDisabledError, signing_disabled_handler)
    app.add_exception_handler(CAExpiringError, ca_expiring_handler)
    app.dependency_overrides[get_session] = _session

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        client.sessions = sessions
        client.tmp_path = tmp_path
        client.monkeypatch = monkeypatch
        yield client
    await engine.dispose()


def _keypair(tmp_path: Path, name: str) -> tuple[str, Path]:
    key, pub = tmp_path / f"{name}.key", tmp_path / f"{name}.pub"
    subprocess.run(["nebula-cert", "keygen", "-out-key", str(key), "-out-pub", str(pub)], check=True)
    return pub.read_text(), key


def _cert_public_key(cert_pem: str, tmp_path: Path) -> str:
    import json

    path = tmp_path / "check.crt"
    path.write_text(cert_pem)
    out = subprocess.run(
        ["nebula-cert", "print", "-json", "-path", str(path)], check=True, capture_output=True, text=True
    ).stdout
    data = json.loads(out)
    data = data[0] if isinstance(data, list) else data
    return data.get("publicKey") or data["details"]["publicKey"]


def _pub_key_hex(pub_pem: str, tmp_path: Path) -> str:
    """The raw public key in the hex form nebula-cert print shows, by signing a throwaway cert."""
    import json

    ca_dir = tmp_path / "pubhex"
    ca_dir.mkdir(exist_ok=True)
    for f in ca_dir.iterdir():
        f.unlink()
    subprocess.run(
        ["nebula-cert", "ca", "-name", "x", "-out-crt", str(ca_dir / "ca.crt"), "-out-key", str(ca_dir / "ca.key")],
        check=True,
    )
    (ca_dir / "h.pub").write_text(pub_pem)
    subprocess.run(
        ["nebula-cert", "sign", "-ca-crt", str(ca_dir / "ca.crt"), "-ca-key", str(ca_dir / "ca.key"),
         "-name", "h", "-ip", "10.0.0.1/24", "-in-pub", str(ca_dir / "h.pub"), "-out-crt", str(ca_dir / "h.crt")],
        check=True,
    )
    return _cert_public_key((ca_dir / "h.crt").read_text(), tmp_path)


async def _counts(api) -> tuple[int, int, int]:
    async with api.sessions() as s:
        return (
            await s.scalar(select(func.count()).select_from(AllocatedIP)),
            await s.scalar(select(func.count()).select_from(Node)),
            await s.scalar(select(func.count()).select_from(Certificate)),
        )


async def _set_ca_paths(api, crt: Path, key: Path) -> None:
    async with api.sessions() as s:
        net = await s.get(Network, 1)
        net.ca_cert_path, net.ca_key_path = str(crt), str(key)
        await s.commit()


# --- Duration capped at the CA's expiry ---------------------------------------------


@pytest.mark.asyncio
async def test_sign_is_capped_at_ca_expiry(api):
    await _seed(api, hours=48)
    pub, _ = _keypair(api.tmp_path, "relay")
    r = await api.post(
        "/api/certificates/sign",
        json={"network_id": 1, "name": "relay", "public_key": pub, "suggested_ip": "10.100.1.1", "duration_days": 365},
        headers=bearer(admin_token()),
    )
    assert r.status_code == 200, r.text
    _, ca_not_after = cert_info(_plain_ca(api))
    _, not_after = cert_info(r.json()["certificate"])
    assert not_after <= ca_not_after - CA_EXPIRY_MARGIN
    assert not_after > datetime.utcnow() + timedelta(hours=40)
    async with api.sessions() as s:
        recorded = await s.scalar(select(Certificate.expires_at))
    # The recorded expiry is the certificate's, not now + 365 days.
    assert abs((recorded - not_after).total_seconds()) < 2


@pytest.mark.asyncio
async def test_short_request_is_not_extended(api):
    await _seed(api, hours=24 * 30)
    pub, _ = _keypair(api.tmp_path, "laptop")
    r = await api.post(
        "/api/certificates/sign",
        json={"network_id": 1, "name": "laptop", "public_key": pub, "duration_days": 1},
        headers=bearer(admin_token()),
    )
    assert r.status_code == 200, r.text
    _, not_after = cert_info(r.json()["certificate"])
    assert timedelta(hours=23) < not_after - datetime.utcnow() <= timedelta(hours=24)


@pytest.mark.asyncio
async def test_ca_expiring_too_soon_is_409_with_no_side_effects(api):
    await _seed(api, hours=1)  # less than CA_EXPIRY_MARGIN + 1h left
    pub, _ = _keypair(api.tmp_path, "laptop")
    r = await api.post(
        "/api/certificates/sign",
        json={"network_id": 1, "name": "laptop", "public_key": pub, "duration_days": 1},
        headers=bearer(admin_token()),
    )
    assert r.status_code == 409, r.text
    assert "Rotate the CA" in r.json()["detail"]
    assert await _counts(api) == (0, 0, 0)
    assert not host_cert_path(1, "laptop").exists()


@pytest.mark.asyncio
async def test_resign_is_capped_too(api):
    await _seed(api, hours=48)
    pub, _ = _keypair(api.tmp_path, "srv")
    r = await api.post(
        "/api/certificates/sign",
        json={"network_id": 1, "name": "srv", "public_key": pub, "duration_days": 1},
        headers=bearer(admin_token()),
    )
    assert r.status_code == 200, r.text
    async with api.sessions() as s:
        node = await s.scalar(select(Node).where(Node.hostname == "srv"))
        net = await s.get(Network, 1)
        # Default duration is 365 days: before the cap this failed in nebula-cert (500).
        cert_pem = await CertManager(s).resign_host_certificate(node, net)
        await s.commit()
    _, not_after = cert_info(cert_pem)
    assert not_after <= cert_info(_plain_ca(api))[1] - CA_EXPIRY_MARGIN


@pytest.mark.asyncio
async def test_reenroll_refused_by_ca_keeps_the_current_certificate(api):
    await _seed(api, hours=24 * 30)
    r = await api.post(
        "/api/certificates/create",
        json={"network_id": 1, "name": "lh", "suggested_ip": "10.100.0.1", "duration_days": 1,
              "is_lighthouse": True, "public_endpoint": "203.0.113.1:4242"},
        headers=bearer(admin_token()),
    )
    assert r.status_code == 200, r.text
    async with api.sessions() as s:
        node = await s.scalar(select(Node).where(Node.hostname == "lh"))
        node_id = node.id
    crt, key = host_cert_path(1, "lh"), host_key_path(1, "lh")
    before = (crt.read_bytes(), key.read_bytes())
    await _seed(api, hours=1)  # same paths, a CA that expires too soon to sign
    r = await api.post(f"/api/nodes/{node_id}/re-enroll", headers=bearer(admin_token()))
    assert r.status_code == 409, r.text
    assert (crt.read_bytes(), key.read_bytes()) == before
    async with api.sessions() as s:
        node = await s.get(Node, node_id)
        assert node.ip_address == "10.100.0.1"
        assert node.status == "active"


@pytest.mark.asyncio
async def test_main_app_maps_ca_expiring_to_409():
    from backend import main

    assert main.app.exception_handlers.get(CAExpiringError) is main.ca_expiring_handler


async def _seed(api, hours: int) -> tuple[Path, Path]:
    crt, key = _seed_ca(api.tmp_path, hours)
    await _set_ca_paths(api, crt, key)
    return crt, key


def _plain_ca(api) -> str:
    return (api.tmp_path / "raw-ca" / "ca.crt").read_text()


# --- Device config for a node whose key stayed on the device ------------------------


async def _enroll(api, code: str) -> str:
    r = await api.post("/api/device/enroll", json={"code": code})
    assert r.status_code == 200, r.text
    return r.json()["device_token"]


async def _register(api, **kw) -> dict:
    async with api.sessions() as s:
        result = await reg.register_existing_node(s, network_id=1, **kw)
        await s.commit()
    return result


@pytest.mark.asyncio
async def test_keyless_node_gets_inline_ca_and_cert_with_key_path(api):
    await _seed(api, hours=24 * 30)
    pub, _ = _keypair(api.tmp_path, "relay-a")
    out = await _register(
        api, hostname="relay-a", public_key_pem=pub, ip="10.100.1.1",
        is_relay=True, public_endpoint="203.0.113.7:4242", listen_port=4242,
    )
    token = await _enroll(api, out["enrollment_code"])
    r = await api.get("/api/device/config", headers=bearer(token))
    assert r.status_code == 200, r.text
    cfg = yaml.safe_load(r.text)
    assert cfg["pki"]["key"] == "/etc/nebula/host.key"
    assert "BEGIN NEBULA CERTIFICATE" in cfg["pki"]["ca"]
    assert "BEGIN NEBULA CERTIFICATE" in cfg["pki"]["cert"]
    assert "PRIVATE" not in r.text
    assert cfg["relay"]["am_relay"] is True
    assert cfg["listen"]["port"] == 4242
    etag = r.headers["ETag"]
    r2 = await api.get("/api/device/config", headers={**bearer(token), "If-None-Match": etag})
    assert r2.status_code == 304


@pytest.mark.asyncio
async def test_keyless_config_etag_changes_with_the_certificate(api):
    await _seed(api, hours=24 * 30)
    pub, _ = _keypair(api.tmp_path, "relay-b")
    out = await _register(api, hostname="relay-b", public_key_pem=pub, ip="10.100.1.2",
                          is_relay=True, public_endpoint="203.0.113.8:4242", listen_port=4242)
    token = await _enroll(api, out["enrollment_code"])
    etag = (await api.get("/api/device/config", headers=bearer(token))).headers["ETag"]
    async with api.sessions() as s:
        node = await s.get(Node, out["node_id"])
        await CertManager(s).resign_host_certificate(node, await s.get(Network, 1), duration_days=2)
        await s.commit()
    r = await api.get("/api/device/config", headers={**bearer(token), "If-None-Match": etag})
    assert r.status_code == 200
    assert r.headers["ETag"] != etag


@pytest.mark.asyncio
async def test_node_with_stored_key_still_gets_inline_key(api):
    await _seed(api, hours=24 * 30)
    r = await api.post(
        "/api/certificates/create",
        json={"network_id": 1, "name": "lh", "suggested_ip": "10.100.0.1", "duration_days": 1,
              "is_lighthouse": True, "public_endpoint": "203.0.113.1:4242"},
        headers=bearer(admin_token()),
    )
    assert r.status_code == 200, r.text
    async with api.sessions() as s:
        node = await s.scalar(select(Node).where(Node.hostname == "lh"))
        token = oidc.create_device_token(node.id, node.device_token_version or 1)
    r = await api.get("/api/device/config", headers=bearer(token))
    assert r.status_code == 200, r.text
    assert "PRIVATE KEY" in yaml.safe_load(r.text)["pki"]["key"]


# --- register_existing_node ----------------------------------------------------------


@pytest.mark.asyncio
async def test_register_keeps_key_and_ip_and_sets_flags(api):
    await _seed(api, hours=24 * 30)
    pub, _ = _keypair(api.tmp_path, "lighthouse")
    out = await _register(
        api, hostname="lighthouse", public_key_pem=pub, ip="10.100.0.1", group="infra",
        is_lighthouse=True, public_endpoint="203.0.113.1:4242", listen_port=4242,
    )
    assert out["ip"] == "10.100.0.1"
    assert len(out["enrollment_code"]) == 16
    cert = host_cert_path(1, "lighthouse")
    from backend.services.cert_store import read_cert_store_file

    cert_pem = read_cert_store_file(cert)
    assert _cert_public_key(cert_pem, api.tmp_path) == _pub_key_hex(pub, api.tmp_path)
    assert cert_info(cert_pem)[0] == out["fingerprint"]
    async with api.sessions() as s:
        node = await s.get(Node, out["node_id"])
        assert (node.is_lighthouse, node.is_relay, node.public_endpoint, node.listen_port, node.groups) == (
            True, False, "203.0.113.1:4242", 4242, ["infra"]
        )
        alloc = await s.scalar(select(AllocatedIP).where(AllocatedIP.ip_address == "10.100.0.1"))
        assert alloc.node_id == node.id


@pytest.mark.parametrize(
    "kw,message",
    [
        ({"ip": "10.200.0.1"}, "is not a host address"),
        ({"ip": "10.100.0.0"}, "is not a host address"),
        ({"ip": "not-an-ip"}, "Not an IP address"),
        ({"ip": "10.100.1.9", "is_relay": True, "public_endpoint": None}, "needs --public-endpoint"),
        ({"ip": "10.100.1.9", "is_relay": True, "listen_port": 0}, "fixed listen port"),
    ],
)
@pytest.mark.asyncio
async def test_register_rejects_bad_input_without_side_effects(api, kw, message):
    await _seed(api, hours=24 * 30)
    pub, _ = _keypair(api.tmp_path, "x")
    args = {"hostname": "x", "public_key_pem": pub, "public_endpoint": "203.0.113.9:4242", **kw}
    async with api.sessions() as s:
        with pytest.raises(reg.RegistrationError, match=message):
            await reg.register_existing_node(s, network_id=1, **args)
        await s.rollback()
    assert await _counts(api) == (0, 0, 0)
    assert not host_cert_path(1, "x").exists()


@pytest.mark.asyncio
async def test_register_refuses_a_taken_ip_instead_of_reassigning(api):
    await _seed(api, hours=24 * 30)
    pub_a, _ = _keypair(api.tmp_path, "a")
    pub_b, _ = _keypair(api.tmp_path, "b")
    await _register(api, hostname="a", public_key_pem=pub_a, ip="10.100.1.1")
    before = await _counts(api)
    async with api.sessions() as s:
        with pytest.raises(reg.RegistrationError, match="already allocated"):
            await reg.register_existing_node(s, network_id=1, hostname="b", public_key_pem=pub_b, ip="10.100.1.1")
        await s.rollback()
    assert await _counts(api) == before
    assert not host_cert_path(1, "b").exists()


@pytest.mark.asyncio
async def test_register_refuses_a_duplicate_hostname(api):
    await _seed(api, hours=24 * 30)
    pub_a, _ = _keypair(api.tmp_path, "a")
    pub_b, _ = _keypair(api.tmp_path, "b")
    await _register(api, hostname="dup", public_key_pem=pub_a, ip="10.100.1.1")
    async with api.sessions() as s:
        with pytest.raises(reg.RegistrationError, match="already exists"):
            await reg.register_existing_node(s, network_id=1, hostname="dup", public_key_pem=pub_b, ip="10.100.1.2")
        await s.rollback()


@pytest.mark.asyncio
async def test_register_never_creates_a_ca(api):
    # No CA seeded: sign_host would generate a brand-new CA the existing peers don't trust.
    pub, _ = _keypair(api.tmp_path, "relay-d")
    async with api.sessions() as s:
        with pytest.raises(reg.RegistrationError, match="no CA on this server"):
            await reg.register_existing_node(s, network_id=1, hostname="relay-d", public_key_pem=pub, ip="10.100.1.4")
        await s.rollback()
    assert not (api.tmp_path / "certs" / "1" / "ca.crt").exists()
    assert await _counts(api) == (0, 0, 0)


@pytest.mark.asyncio
async def test_register_adopts_a_ca_seeded_by_seed_ca_sh(api):
    # seed_ca.sh only writes the encrypted files; the network's CA paths stay NULL.
    crt, key = _seed_ca(api.tmp_path, hours=24 * 30)
    before = crt.read_bytes()
    pub, _ = _keypair(api.tmp_path, "relay-s")
    result = await _register(api, hostname="relay-s", public_key_pem=pub, ip="10.100.1.9",
                             is_relay=True, public_endpoint="203.0.113.9:4242", listen_port=4242)
    assert result["ip"] == "10.100.1.9"
    assert crt.read_bytes() == before  # the seeded CA, not a new one
    async with api.sessions() as s:
        net = (await s.execute(select(Network).where(Network.id == 1))).scalar_one()
        assert (net.ca_cert_path, net.ca_key_path) == (str(crt), str(key))


@pytest.mark.asyncio
async def test_cli_failed_commit_leaves_no_orphan_certificate(api, capsys):
    await _seed(api, hours=24 * 30)
    _keypair(api.tmp_path, "relay-e")
    import backend.database as database

    def failing_sessions():
        s = api.sessions()

        async def boom():
            raise RuntimeError("commit failed")

        s.commit = boom
        return s

    argv = ["--network-id", "1", "--hostname", "relay-e", "--ip", "10.100.1.5",
            "--public-key", str(api.tmp_path / "relay-e.pub")]
    api.monkeypatch.setattr(database, "AsyncSessionLocal", failing_sessions)
    with pytest.raises(RuntimeError, match="commit failed"):
        await reg.main(argv)
    assert not host_cert_path(1, "relay-e").exists()
    assert await _counts(api) == (0, 0, 0)
    api.monkeypatch.setattr(database, "AsyncSessionLocal", api.sessions)
    assert await reg.main(argv) == 0
    assert host_cert_path(1, "relay-e").exists()


@pytest.mark.asyncio
async def test_failure_inside_sign_host_after_writing_leaves_no_certificate(api):
    await _seed(api, hours=24 * 30)
    pub, _ = _keypair(api.tmp_path, "relay-f")
    from backend.services import cert_manager as cm

    async def boom(*args, **kwargs):
        raise RuntimeError("db step failed")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cm, "unblock_issued_cert", boom)  # runs after the .crt is written
        async with api.sessions() as s:
            with pytest.raises(RuntimeError, match="db step failed"):
                await reg.register_existing_node(
                    s, network_id=1, hostname="relay-f", public_key_pem=pub, ip="10.100.1.6"
                )
            await s.rollback()
    assert not host_cert_path(1, "relay-f").exists()
    out = await _register(api, hostname="relay-f", public_key_pem=pub, ip="10.100.1.6")
    assert out["ip"] == "10.100.1.6"


@pytest.mark.asyncio
async def test_cli_registers_and_commits_under_the_registration_lock(api, capsys):
    await _seed(api, hours=24 * 30)
    _keypair(api.tmp_path, "relay-g")
    import contextlib

    import backend.database as database

    api.monkeypatch.setattr(database, "AsyncSessionLocal", api.sessions)
    held = {"now": False, "seen": []}

    @contextlib.contextmanager
    def recording_lock():
        with real_lock():
            held["now"] = True
            try:
                yield
            finally:
                held["now"] = False

    real_lock = reg._registration_lock
    real_register = reg.register_existing_node

    async def checked_register(session, **kw):
        held["seen"].append(held["now"])
        real_commit = session.commit

        async def commit():
            held["seen"].append(held["now"])
            await real_commit()

        session.commit = commit
        return await real_register(session, **kw)

    api.monkeypatch.setattr(reg, "_registration_lock", recording_lock)
    api.monkeypatch.setattr(reg, "register_existing_node", checked_register)
    argv = ["--network-id", "1", "--hostname", "relay-g", "--ip", "10.100.1.7",
            "--public-key", str(api.tmp_path / "relay-g.pub")]
    assert await reg.main(argv) == 0
    assert held["seen"] == [True, True]  # checks and commit both inside the lock
    assert (api.tmp_path / "certs" / ".register_existing_node.lock").exists()


@pytest.mark.asyncio
async def test_cli_needs_override_while_signing_is_disabled(api, capsys):
    await _seed(api, hours=24 * 30)
    pub, _ = _keypair(api.tmp_path, "relay-c")
    pub_file = api.tmp_path / "relay-c.pub"
    api.monkeypatch.setattr(settings, "signing_enabled", False)
    import backend.database as database

    api.monkeypatch.setattr(database, "AsyncSessionLocal", api.sessions)
    argv = ["--network-id", "1", "--hostname", "relay-c", "--ip", "10.100.1.3", "--public-key", str(pub_file),
            "--relay", "--public-endpoint", "203.0.113.3:4242", "--listen-port", "4242"]
    assert await reg.main(argv) == 2
    assert await _counts(api) == (0, 0, 0)
    assert await reg.main(argv + ["--override-signing-disabled"]) == 0
    assert '"enrollment_code"' in capsys.readouterr().out
    assert (await _counts(api))[1] == 1


@pytest.mark.asyncio
async def test_cli_rejects_a_private_key(api, capsys):
    _, key = _keypair(api.tmp_path, "oops")
    argv = ["--network-id", "1", "--hostname", "oops", "--ip", "10.100.1.4", "--public-key", str(key)]
    assert await reg.main(argv) == 2
    assert "public key" in capsys.readouterr().err


# --- DNS catch-all -------------------------------------------------------------------


def _dnsmasq(nodes) -> str:
    return dns_api._build_dnsmasq_config("gl.test", nodes, [], upstream_servers=["1.1.1.1"], listen_ip="10.100.0.1")


def test_dns_catchall_on_by_default():
    from backend.config import Settings

    assert Settings.model_fields["dns_catchall_enabled"].default is True


def test_dns_catchall_toggle(monkeypatch):
    nodes = [Node(id=1, hostname="lighthouse", ip_address="10.100.0.1"), Node(id=2, hostname="srv", ip_address="10.100.10.1")]
    monkeypatch.setattr(settings, "dns_catchall_enabled", True)
    on = _dnsmasq(nodes)
    assert "address=/gl.test/10.100.0.1" in on
    monkeypatch.setattr(settings, "dns_catchall_enabled", False)
    off = _dnsmasq(nodes)
    assert "address=/gl.test/" not in off
    assert "host-record=gl.test," not in off
    assert "local=/gl.test/" in off
    assert "host-record=srv.gl.test,10.100.10.1" in off
    assert "server=1.1.1.1" in off
