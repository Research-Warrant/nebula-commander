"""Server requests: a host asks to be registered, a system admin approves it, and only then
is anything signed (backend/api/server_requests.py)."""
import hashlib
import base64
import shutil
from datetime import datetime, timedelta

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.api import certificates as certificates_api
from backend.api import device as device_api
from backend.api import server_requests as sr_api
from backend.auth import oidc
from backend.config import settings
from backend.database import get_session
from backend.main import ca_expiring_handler, signing_disabled_handler
from backend.middleware.rate_limit import RateLimitMiddleware
from backend.models import (
    AllocatedIP,
    AuditLog,
    Base,
    Certificate,
    EnrollmentCode,
    Network,
    NetworkPermission,
    Node,
    ServerRequest,
    User,
)
from backend.services.cert_manager import CAExpiringError, SigningDisabledError
from backend.services.cert_store import host_cert_path
from backend.tests.test_infra_onboarding import (
    ADMIN,
    DOMAIN,
    _PUBLIC_JWK,
    _keypair,
    _seed_ca,
    admin_token,
    bearer,
)
from jose import jwt

pytestmark = pytest.mark.skipif(shutil.which("nebula-cert") is None, reason="needs nebula-cert on PATH")

SUBNET = "10.100.0.0/16"
SERVER_CIDR = "10.100.10.0/24"


@pytest_asyncio.fixture
async def api(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cert_store_path", str(tmp_path / "certs"))
    monkeypatch.setattr(settings, "oidc_issuer_url", "https://idp.test")
    monkeypatch.setattr(settings, "oidc_client_id", "nc-test-client")
    monkeypatch.setattr(settings, "oidc_admin_role_claim", None)
    monkeypatch.setattr(settings, "oidc_allowed_domains", [DOMAIN])
    monkeypatch.setattr(settings, "oidc_admin_emails", [ADMIN])
    monkeypatch.setattr(settings, "oidc_allowed_emails", ["*"])
    monkeypatch.setattr(settings, "oidc_default_system_role", "user")
    monkeypatch.setattr(settings, "require_mfa", False)
    monkeypatch.setattr(settings, "signing_enabled", False)  # as in prod until the cutover
    monkeypatch.setattr(settings, "public_url", "https://nc.example.org")
    monkeypatch.setattr(settings, "server_requests_enabled", True)
    monkeypatch.setattr(settings, "server_requests_network_id", 1)
    monkeypatch.setattr(settings, "server_requests_cidr", SERVER_CIDR)
    monkeypatch.setattr(settings, "server_requests_max_pending", 20)
    monkeypatch.setattr(
        oidc,
        "_get_signing_key_from_jwks",
        lambda token, issuer: _PUBLIC_JWK if jwt.get_unverified_header(token).get("kid") == "test-kid" else None,
    )

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    crt, key = _seed_ca(tmp_path, 24 * 30)
    async with sessions() as s:
        s.add(Network(name="net", subnet_cidr=SUBNET, ca_cert_path=str(crt), ca_key_path=str(key)))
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
    for router in (certificates_api.router, device_api.router, sr_api.router):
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


def user_token(email: str = f"someone@{DOMAIN}") -> str:
    import time

    from backend.tests.test_infra_onboarding import _PRIVATE_PEM

    now = int(time.time())
    claims = {
        "iss": "https://idp.test", "aud": "nc-test-client", "sub": "google-sub-user", "email": email,
        "email_verified": True, "hd": DOMAIN, "iat": now, "exp": now + 600,
    }
    return jwt.encode(claims, _PRIVATE_PEM, algorithm="RS256", headers={"kid": "test-kid"})


def _admin() -> dict:
    return bearer(admin_token())


async def _request(api, name="srv-1", ip="10.100.10.20", port=41000, pub=None) -> tuple[int, dict]:
    if pub is None:
        pub, _ = _keypair(api.tmp_path, name)
    r = await api.post(
        "/api/server-requests/register",
        json={"hostname": name, "ip": ip, "listen_port": port, "public_key": pub},
    )
    return r.status_code, r.json()


async def _status(api, req_id: int, secret: str) -> dict:
    r = await api.post(f"/api/server-requests/status/{req_id}", json={"secret": secret})
    assert r.status_code == 200, r.text
    return r.json()


async def _counts(api) -> tuple[int, int, int]:
    async with api.sessions() as s:
        return (
            await s.scalar(select(func.count()).select_from(AllocatedIP)),
            await s.scalar(select(func.count()).select_from(Node)),
            await s.scalar(select(func.count()).select_from(Certificate)),
        )


async def _actions(api) -> list[str]:
    async with api.sessions() as s:
        return list((await s.scalars(select(AuditLog.action).order_by(AuditLog.id))).all())


def _raw_fingerprint(pub_pem: str) -> str:
    body = "".join(l for l in pub_pem.splitlines() if l and not l.startswith("-----"))
    return hashlib.sha256(base64.b64decode(body)).hexdigest()


# --- Create ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_signs_nothing_and_returns_link_secret_and_fingerprint(api):
    pub, _ = _keypair(api.tmp_path, "srv-a")
    code, out = await _request(api, name="srv-a", pub=pub)
    assert code == 201, out
    assert out["approval_url"] == f"https://nc.example.org/server-requests/{out['id']}"
    assert out["fingerprint"] == _raw_fingerprint(pub)
    assert len(out["secret"]) >= 40
    assert await _counts(api) == (0, 0, 0)
    assert not host_cert_path(1, "srv-a").exists()
    st = await _status(api, out["id"], out["secret"])
    assert st["status"] == "pending" and st["enrollment_code"] is None
    async with api.sessions() as s:
        row = await s.get(ServerRequest, out["id"])
        assert row.secret_hash != out["secret"]  # only the hash is stored
    assert await _actions(api) == ["server_request_created"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kw, status, message",
    [
        ({"name": "TIKTOK:0003"}, 400, "Node name must be"),
        ({"ip": "10.100.11.5"}, 400, "not a host address in 10.100.10.0/24"),
        ({"ip": "10.100.10.0"}, 400, "not a host address"),
        ({"ip": "10.100.10.255"}, 400, "not a host address"),
        ({"ip": ""}, 400, "Not an IP address"),
        ({"port": 0}, 400, "listen_port must be 1-65535"),
        ({"pub": "not a key"}, 400, "Nebula X25519 public key PEM"),
        ({"pub": "-----BEGIN NEBULA X25519 PRIVATE KEY-----\nAAAA\n-----END NEBULA X25519 PRIVATE KEY-----\n"},
         400, "never the private one"),
        ({"pub": "-----BEGIN NEBULA X25519 PUBLIC KEY-----\nAAAA\n-----END NEBULA X25519 PUBLIC KEY-----\n"},
         400, "32-byte"),
        # Labels that don't match, text around the block, or two blocks.
        ({"pub": lambda p: p.replace("END NEBULA X25519", "END NEBULA")}, 400, "public key PEM"),
        ({"pub": lambda p: "junk\n" + p}, 400, "public key PEM"),
        ({"pub": lambda p: p + p}, 400, "public key PEM"),
    ],
)
async def test_request_validation(api, kw, status, message):
    if "pub" in kw and callable(kw["pub"]):
        kw = {**kw, "pub": kw["pub"](_keypair(api.tmp_path, "v")[0])}
    code, out = await _request(api, **kw)
    assert code == status, out
    assert message in out["detail"]
    async with api.sessions() as s:
        assert await s.scalar(select(func.count()).select_from(ServerRequest)) == 0


@pytest.mark.asyncio
async def test_request_refuses_a_taken_ip_or_name_and_a_second_pending_request(api):
    async with api.sessions() as s:
        s.add(AllocatedIP(network_id=1, ip_address="10.100.10.2"))
        s.add(Node(network_id=1, hostname="tiktok-0002", ip_address="10.100.10.3"))
        await s.commit()
    code, out = await _request(api, ip="10.100.10.2")
    assert code == 409 and "already taken" in out["detail"]
    code, out = await _request(api, name="tiktok-0002", ip="10.100.10.4")
    assert code == 409 and "already exists" in out["detail"]
    code, first = await _request(api, name="srv-b", ip="10.100.10.5")
    assert code == 201
    code, out = await _request(api, name="srv-b", ip="10.100.10.6")
    assert code == 409 and f"Request {first['id']}" in out["detail"]
    code, out = await _request(api, name="srv-c", ip="10.100.10.5")
    assert code == 409


@pytest.mark.asyncio
async def test_request_cap_on_pending(api):
    api.monkeypatch.setattr(settings, "server_requests_max_pending", 2)
    pub, _ = _keypair(api.tmp_path, "k")
    for i in range(2):
        code, _out = await _request(api, name=f"cap-{i}", ip=f"10.100.10.{30 + i}", pub=pub)
        assert code == 201
    code, out = await _request(api, name="cap-2", ip="10.100.10.32", pub=pub)
    assert code == 429


@pytest.mark.asyncio
async def test_disabled_feature_is_404(api):
    api.monkeypatch.setattr(settings, "server_requests_enabled", False)
    code, _ = await _request(api)
    assert code == 404
    r = await api.get("/api/server-requests", headers=_admin())
    assert r.status_code == 404


# --- Status ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_needs_the_secret(api):
    _, out = await _request(api)
    for rid, secret in ((out["id"], "wrong"), (out["id"], ""), (999, out["secret"])):
        r = await api.post(f"/api/server-requests/status/{rid}", json={"secret": secret})
        assert r.status_code == 404


# --- Approve / reject -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_approve_registers_with_signing_off_and_hands_out_the_code_once(api):
    pub, _ = _keypair(api.tmp_path, "srv-d")
    _, req = await _request(api, name="srv-d", ip="10.100.10.21", port=38862, pub=pub)

    r = await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "approved" and body["decided_by"] == ADMIN and body["node_id"]

    async with api.sessions() as s:
        node = await s.get(Node, body["node_id"])
        assert (node.hostname, node.ip_address, node.listen_port) == ("srv-d", "10.100.10.21", 38862)
        assert node.groups == ["bunker-server"]
        assert not node.is_lighthouse and not node.is_relay
    assert host_cert_path(1, "srv-d").exists()
    # The app's own signing path is still off.
    r = await api.post(
        "/api/certificates/sign",
        json={"network_id": 1, "name": "x", "public_key": pub},
        headers=_admin(),
    )
    assert r.status_code == 503
    assert settings.signing_enabled is False

    st = await _status(api, req["id"], req["secret"])
    assert st["status"] == "approved" and len(st["enrollment_code"]) == 16
    r = await api.post("/api/device/enroll", json={"code": st["enrollment_code"]})
    assert r.status_code == 200, r.text
    async with api.sessions() as s:  # the host fetched its config (nc-sync's dry-run does)
        (await s.get(Node, body["node_id"])).first_polled_at = datetime.utcnow()
        await s.commit()
    st = await _status(api, req["id"], req["secret"])
    assert st["status"] == "approved" and st["enrollment_code"] is None  # used: not shown again

    r = await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())
    assert r.status_code == 409
    assert await _actions(api) == [
        "server_request_created",
        "node_registered_existing",
        "server_request_approved",
        "device_enroll_success",
    ]
    async with api.sessions() as s:
        reg = await s.scalar(select(AuditLog).where(AuditLog.action == "node_registered_existing"))
        assert reg.actor_identifier == ADMIN


@pytest.mark.asyncio
async def test_reject_and_expired_requests_are_unusable(api):
    _, a = await _request(api, name="srv-e", ip="10.100.10.22")
    r = await api.post(f"/api/server-requests/{a['id']}/reject", headers=_admin())
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    assert (await _status(api, a["id"], a["secret"]))["status"] == "rejected"
    for action in ("approve", "reject"):
        r = await api.post(f"/api/server-requests/{a['id']}/{action}", headers=_admin())
        assert r.status_code == 409
    # The name and IP are free again for a new request.
    code, b = await _request(api, name="srv-e", ip="10.100.10.22")
    assert code == 201

    async with api.sessions() as s:
        row = await s.get(ServerRequest, b["id"])
        row.expires_at = datetime.utcnow() - timedelta(seconds=1)
        await s.commit()
    assert (await _status(api, b["id"], b["secret"]))["status"] == "expired"
    r = await api.post(f"/api/server-requests/{b['id']}/approve", headers=_admin())
    assert r.status_code == 409 and "expired" in r.json()["detail"]
    assert await _counts(api) == (0, 0, 0)
    actions = await _actions(api)
    assert actions.count("server_request_rejected") == 1
    assert "server_request_approved" not in actions


@pytest.mark.asyncio
async def test_approve_rechecks_an_ip_taken_since_the_request(api):
    _, req = await _request(api, name="srv-f", ip="10.100.10.23")
    async with api.sessions() as s:
        s.add(AllocatedIP(network_id=1, ip_address="10.100.10.23"))
        await s.commit()
    r = await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())
    assert r.status_code == 409
    async with api.sessions() as s:
        assert (await s.get(ServerRequest, req["id"])).status == "pending"
        assert await s.scalar(select(func.count()).select_from(Node)) == 0
    assert not host_cert_path(1, "srv-f").exists()


@pytest.mark.asyncio
async def test_failed_commit_on_approve_leaves_no_certificate(api):
    _, req = await _request(api, name="srv-g", ip="10.100.10.24")
    real_log = sr_api.log_audit

    async def boom(session, action, **kw):
        if action == "server_request_approved":
            raise RuntimeError("db step failed")
        return await real_log(session, action, **kw)

    api.monkeypatch.setattr(sr_api, "log_audit", boom)
    with pytest.raises(RuntimeError, match="db step failed"):
        await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())
    assert not host_cert_path(1, "srv-g").exists()
    assert await _counts(api) == (0, 0, 0)
    api.monkeypatch.setattr(sr_api, "log_audit", real_log)
    r = await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())
    assert r.status_code == 200, r.text


@pytest.mark.asyncio
async def test_admin_routes_need_a_system_admin(api):
    _, req = await _request(api, name="srv-h", ip="10.100.10.25")
    for method, path in (
        ("get", "/api/server-requests"),
        ("get", f"/api/server-requests/{req['id']}"),
        ("post", f"/api/server-requests/{req['id']}/approve"),
        ("post", f"/api/server-requests/{req['id']}/reject"),
    ):
        r = await getattr(api, method)(path)
        assert r.status_code == 401, path
        r = await getattr(api, method)(path, headers=bearer(user_token()))
        assert r.status_code == 403, path
    r = await api.get("/api/server-requests", headers=_admin())
    assert r.status_code == 200
    assert [x["hostname"] for x in r.json()] == ["srv-h"]
    assert r.json()[0]["fingerprint"] == req["fingerprint"]
    assert r.json()[0]["group"] == settings.server_requests_group == "bunker-server"


# --- Rate limits ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rate_limits_per_source_ip():
    app = FastAPI()

    @app.post("/api/server-requests/register")
    async def _register():
        return {}

    @app.post("/api/server-requests/status/{rid}")
    async def _status_route(rid: int):
        return {}

    app.add_middleware(RateLimitMiddleware)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        codes = [(await c.post("/api/server-requests/register")).status_code for _ in range(21)]
        assert codes[:20] == [200] * 20 and codes[20] == 429
        # Polling every 10 s for an hour (360) fits, whatever ids are asked for.
        for i in range(400):
            assert (await c.post(f"/api/server-requests/status/{i % 3}")).status_code == 200


# --- Codes, concurrency, network deletion -----------------------------------------------


@pytest.mark.asyncio
async def test_poll_secret_reads_only_the_approval_code(api):
    _, req = await _request(api, name="srv-i", ip="10.100.10.26")
    r = await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())
    node_id = r.json()["node_id"]
    first = (await _status(api, req["id"], req["secret"]))["enrollment_code"]
    r = await api.post("/api/device/enroll", json={"code": first})
    assert r.status_code == 200
    # The host polled its config: the node is in use, so no code is re-issued...
    async with api.sessions() as s:
        (await s.get(Node, node_id)).first_polled_at = datetime.utcnow()
        await s.commit()
    assert (await _status(api, req["id"], req["secret"]))["enrollment_code"] is None
    # ...and a code an operator creates for the node later is not readable with the secret.
    r = await api.post("/api/device/enrollment-codes", json={"node_id": node_id}, headers=_admin())
    assert r.status_code == 200, r.text
    assert (await _status(api, req["id"], req["secret"]))["enrollment_code"] is None


@pytest.mark.asyncio
async def test_code_is_reissued_while_the_node_never_used_its_token(api):
    _, req = await _request(api, name="srv-j", ip="10.100.10.27")
    await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())
    first = (await _status(api, req["id"], req["secret"]))["enrollment_code"]
    lost = (await api.post("/api/device/enroll", json={"code": first})).json()["device_token"]
    # The answer never reached the host: the next poll gets a new code, once.
    second = (await _status(api, req["id"], req["secret"]))["enrollment_code"]
    assert second and second != first
    assert (await _status(api, req["id"], req["secret"]))["enrollment_code"] == second
    r = await api.post("/api/device/enroll", json={"code": second})
    assert r.status_code == 200
    # Re-enrolling invalidated the token whose answer was lost.
    assert (await api.get("/api/device/config", headers=bearer(lost))).status_code == 401
    assert "server_request_code_reissued" in await _actions(api)


@pytest.mark.asyncio
async def test_concurrent_requests_for_one_ip_yield_one(api):
    import asyncio

    pub, _ = _keypair(api.tmp_path, "race")
    results = await asyncio.gather(*[
        _request(api, name=f"race-{i}", ip="10.100.10.28", pub=pub) for i in range(4)
    ])
    assert sorted(code for code, _ in results) == [201, 409, 409, 409]


@pytest.mark.asyncio
async def test_deleting_the_network_removes_its_requests(api):
    _, req = await _request(api, name="srv-k", ip="10.100.10.29")
    await api.post(f"/api/server-requests/{req['id']}/reject", headers=_admin())
    async with api.sessions() as s:
        await s.delete(await s.get(Network, 1))
        await s.commit()
    async with api.sessions() as s:
        assert await s.scalar(select(func.count()).select_from(ServerRequest)) == 0


@pytest.mark.asyncio
async def test_stored_key_is_the_fingerprinted_one(api):
    pub, _ = _keypair(api.tmp_path, "crlf")
    code, req = await _request(api, name="srv-l", ip="10.100.10.30", pub=pub.replace("\n", "\r\n"))
    assert code == 201, req
    async with api.sessions() as s:
        assert (await s.get(ServerRequest, req["id"])).public_key == pub.strip() + "\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revoked", "cert_retired", "operator_code"])
async def test_no_reissue_once_an_admin_touched_the_node(api, change):
    _, req = await _request(api, name=f"srv-{change[:3]}", ip=f"10.100.10.{31 + len(change)}")
    node_id = (await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())).json()["node_id"]
    first = (await _status(api, req["id"], req["secret"]))["enrollment_code"]
    assert (await api.post("/api/device/enroll", json={"code": first})).status_code == 200
    async with api.sessions() as s:
        if change == "revoked":
            (await s.get(Node, node_id)).status = "revoked"
        elif change == "cert_retired":
            await s.execute(update(Certificate).where(Certificate.node_id == node_id).values(revoked_at=datetime.utcnow()))
        await s.commit()
    if change == "operator_code":
        r = await api.post("/api/device/enrollment-codes", json={"node_id": node_id}, headers=_admin())
        assert r.status_code == 200, r.text
    assert (await _status(api, req["id"], req["secret"]))["enrollment_code"] is None


@pytest.mark.asyncio
async def test_concurrent_polls_reissue_one_code(api):
    import asyncio

    _, req = await _request(api, name="srv-m", ip="10.100.10.45")
    await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())
    first = (await _status(api, req["id"], req["secret"]))["enrollment_code"]
    assert (await api.post("/api/device/enroll", json={"code": first})).status_code == 200
    outs = await asyncio.gather(*[_status(api, req["id"], req["secret"]) for _ in range(4)])
    assert len({o["enrollment_code"] for o in outs}) == 1
    async with api.sessions() as s:
        live = await s.scalar(select(func.count(EnrollmentCode.id)).where(EnrollmentCode.used_at.is_(None)))
    assert live == 1


@pytest.mark.asyncio
async def test_revoking_before_enroll_kills_the_handed_out_code(api):
    from backend.api import nodes as nodes_api

    _, req = await _request(api, name="srv-n", ip="10.100.10.46")
    node_id = (await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())).json()["node_id"]
    handed_out = (await _status(api, req["id"], req["secret"]))["enrollment_code"]
    assert handed_out
    # The admin revokes the node before the installer used the code (revoke's own steps).
    async with api.sessions() as s:
        node = await s.get(Node, node_id)
        await nodes_api._retire_node_certificate(s, node, "revoked", reclaimable_by_node=True)
        node.status = "revoked"
        await s.commit()
    assert (await _status(api, req["id"], req["secret"]))["enrollment_code"] is None
    r = await api.post("/api/device/enroll", json={"code": handed_out})
    assert r.status_code == 400 and "expired" in r.text


@pytest.mark.asyncio
async def test_enroll_claims_the_code_atomically(api, monkeypatch):
    # The code dies between enroll's checks and its claim (a revoke committing in between):
    # the conditional claim matches nothing and no token is issued.
    _, req = await _request(api, name="srv-o", ip="10.100.10.47")
    await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())
    handed_out = (await _status(api, req["id"], req["secret"]))["enrollment_code"]
    calls = []

    class _Clock(datetime):
        @classmethod
        def utcnow(cls):
            calls.append(1)
            return datetime.utcnow() + (timedelta(hours=48) if len(calls) > 1 else timedelta(0))

    monkeypatch.setattr(device_api, "datetime", _Clock)
    r = await api.post("/api/device/enroll", json={"code": handed_out})
    assert r.status_code == 400 and "expired" in r.text
    monkeypatch.undo()
    async with api.sessions() as s:
        assert (await s.scalar(select(EnrollmentCode).where(EnrollmentCode.code == handed_out))).used_at is None


@pytest.mark.asyncio
async def test_reissue_rechecks_against_the_previous_binding(api, monkeypatch):
    # An operator's code lands between the first check and the re-issue insert: the
    # re-check (after the insert) must still see it and withhold the new code.
    _, req = await _request(api, name="srv-p", ip="10.100.10.48")
    node_id = (await api.post(f"/api/server-requests/{req['id']}/approve", headers=_admin())).json()["node_id"]
    first = (await _status(api, req["id"], req["secret"]))["enrollment_code"]
    assert (await api.post("/api/device/enroll", json={"code": first})).status_code == 200
    real = sr_api._untouched_since_approval
    calls = []

    async def first_check_then_operator(session, r, **kw):
        ok = await real(session, r, **kw)
        calls.append(kw)
        if len(calls) == 2:  # the check inside the lock, right before the insert
            async with api.sessions() as s:
                s.add(EnrollmentCode(node_id=node_id, code="OPERATORCODE0001",
                                     expires_at=datetime.utcnow() + timedelta(hours=1)))
                await s.commit()
        return ok

    monkeypatch.setattr(sr_api, "_untouched_since_approval", first_check_then_operator)
    assert (await _status(api, req["id"], req["secret"]))["enrollment_code"] is None
    assert len(calls) == 3 and calls[2].get("ignore_id")  # the post-insert re-check decided
    async with api.sessions() as s:
        assert await s.scalar(select(func.count(EnrollmentCode.id)).where(EnrollmentCode.node_id == node_id)) == 2
