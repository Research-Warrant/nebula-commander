"""Service principals and /api/service/*: allowed with allowlist and 2FA on, 401 across the user/service boundary, bad tokens rejected."""
import shutil
import subprocess
import time

import pytest
import pytest_asyncio
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from jose import jwk, jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.api import certificates as certificates_api
from backend.api import nodes as nodes_api
from backend.api import service as service_api
from backend.auth import oidc
from backend.config import settings
from backend.database import get_session
from backend.models import AllocatedIP, Base, BlockedCertificate, Network, NetworkPermission, Node, User
from backend.models.db import AuditLog

pytestmark = pytest.mark.skipif(shutil.which("nebula-cert") is None, reason="needs nebula-cert on PATH")

SERVICE = "svc-broker"
ISSUER = "nebula-commander-service"
DOMAIN = "example.org"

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


def service_token(headers=None, **overrides) -> str:
    now = int(time.time())
    claims = {"sub": SERVICE, "iss": ISSUER, "system_role": "system-admin", "iat": now, "exp": now + 60}
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, settings.jwt_secret_key, algorithm="HS256", headers=headers)


def person_token(**overrides) -> str:
    """A Workspace user's raw ID token (JWKS path), allowed by the domain allowlist."""
    now = int(time.time())
    claims = {
        "iss": "https://idp.test",
        "aud": "nc-test-client",
        "sub": "google-sub-1",
        "email": f"alice@{DOMAIN}",
        "email_verified": True,
        "hd": DOMAIN,
        "iat": now,
        "exp": now + 600,
    }
    claims.update(overrides)
    return jwt.encode(claims, _PRIVATE_PEM, algorithm="RS256", headers={"kid": "test-kid"})


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest_asyncio.fixture
async def api(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cert_store_path", str(tmp_path / "certs"))
    monkeypatch.setattr(settings, "oidc_issuer_url", "https://idp.test")
    monkeypatch.setattr(settings, "oidc_client_id", "nc-test-client")
    monkeypatch.setattr(settings, "oidc_admin_role_claim", None)
    monkeypatch.setattr(settings, "oidc_allowed_domains", [DOMAIN])
    monkeypatch.setattr(settings, "oidc_admin_emails", [])
    monkeypatch.setattr(settings, "require_mfa", True)
    monkeypatch.setattr(settings, "service_subjects", [SERVICE])
    monkeypatch.setattr(settings, "service_token_issuer", ISSUER)
    monkeypatch.setattr(settings, "service_token_max_ttl_seconds", 300)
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
        # Nobody is a member of this network: the service gets in as a service principal only.
        s.add(Network(name="net", subnet_cidr="10.100.0.0/24"))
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
    for router in (certificates_api.router, nodes_api.router, service_api.router):
        app.include_router(router)
    app.dependency_overrides[get_session] = _session

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        client.sessions = sessions
        client.tmp_path = tmp_path
        yield client
    await engine.dispose()


def _public_key(tmp_path, name: str) -> str:
    key, pub = tmp_path / f"{name}.key", tmp_path / f"{name}.pub"
    subprocess.run(["nebula-cert", "keygen", "-out-key", str(key), "-out-pub", str(pub)], check=True)
    return pub.read_text()


async def _sign(api, name: str, token: str, path: str = "/api/service/certificates/sign"):
    body = {
        "network_id": 1,
        "name": name,
        "public_key": _public_key(api.tmp_path, name),
        "suggested_ip": "10.100.0.34",
        "duration_days": 1,
    }
    return await api.post(path, json=body, headers=bearer(token))


async def _signed_node(api) -> int:
    r = await _sign(api, "laptop-10-100-0-34", service_token())
    assert r.status_code == 200, r.text
    return r.json()["node_id"]


@pytest.mark.asyncio
async def test_service_signs_reads_config_and_deletes_without_reauth(api):
    r = await _sign(api, "laptop-10-100-0-34", service_token())
    assert r.status_code == 200, r.text
    signed = r.json()
    assert signed["ip_address"] == "10.100.0.34"
    node_id = signed["node_id"]

    config = await api.get(f"/api/service/nodes/{node_id}/config", headers=bearer(service_token()))
    assert config.status_code == 200, config.text
    assert config.headers["etag"]

    r = await api.request(
        "DELETE", f"/api/service/nodes/{node_id}", json={"confirmation": "laptop-10-100-0-34"}, headers=bearer(service_token())
    )
    assert r.status_code == 204, r.text

    async with api.sessions() as s:
        assert await s.scalar(select(Node).where(Node.id == node_id)) is None
        blocked = (await s.execute(select(BlockedCertificate))).scalars().all()
        assert [b.reason for b in blocked] == ["deleted"]
        held = await s.scalar(select(AllocatedIP).where(AllocatedIP.ip_address == "10.100.0.34"))
        assert held is not None and held.quarantined_until is not None
        audit = await s.scalar(select(AuditLog).where(AuditLog.action == "node_deleted"))
        assert audit.actor_identifier == SERVICE


@pytest.mark.asyncio
async def test_service_delete_still_needs_the_hostname(api):
    node_id = await _signed_node(api)
    r = await api.request(
        "DELETE", f"/api/service/nodes/{node_id}", json={"confirmation": "wrong"}, headers=bearer(service_token())
    )
    assert r.status_code == 400


@pytest.mark.parametrize(
    "headers,overrides,reason",
    [
        (None, {"exp": None}, "no exp"),
        (None, {"iat": None}, "no iat"),
        (None, {"exp": int(time.time()) + 3600}, "lifetime over the cap"),
        (None, {"iss": "someone-else"}, "wrong issuer"),
        (None, {"iss": None}, "no issuer"),
        (None, {"system_role": "user"}, "not system-admin"),
        (None, {"iat": int(time.time()) + 600, "exp": int(time.time()) + 660}, "issued in the future"),
        ({"kid": "test-kid"}, {}, "has a kid"),
    ],
)
@pytest.mark.asyncio
async def test_bad_service_tokens_are_rejected(api, headers, overrides, reason):
    r = await _sign(api, "node-a", service_token(headers=headers, **overrides))
    assert r.status_code == 401, reason


@pytest.mark.asyncio
async def test_service_tokens_must_be_hs256(api, monkeypatch):
    # Even when the instance signs its own tokens with another HMAC algorithm.
    monkeypatch.setattr(settings, "jwt_algorithm", "HS512")
    now = int(time.time())
    claims = {"sub": SERVICE, "iss": ISSUER, "system_role": "system-admin", "iat": now, "exp": now + 60}
    token = jwt.encode(claims, settings.jwt_secret_key, algorithm="HS512")
    assert (await _sign(api, "node-a", token)).status_code == 401


@pytest.mark.asyncio
async def test_expired_service_token_is_rejected(api):
    now = int(time.time())
    r = await _sign(api, "node-a", service_token(iat=now - 120, exp=now - 60))
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_unlisted_subject_is_not_a_service(api):
    r = await _sign(api, "node-a", service_token(sub="someone-else", mfa="ok"))
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_service_token_is_rejected_on_the_user_api(api):
    node_id = await _signed_node(api)
    token = service_token()
    assert (await _sign(api, "node-b", token, path="/api/certificates/sign")).status_code == 401
    assert (await api.get(f"/api/nodes/{node_id}/config", headers=bearer(token))).status_code == 401
    r = await api.request("DELETE", f"/api/nodes/{node_id}", json={"reauth_token": "x", "confirmation": "x"}, headers=bearer(token))
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_user_token_is_rejected_on_the_service_api(api):
    node_id = await _signed_node(api)
    # An allowed Workspace admin with 2FA, and an HS256 token with a valid shape but an unlisted sub.
    for token in (person_token(system_role="system-admin", mfa="ok"), service_token(sub="someone-else")):
        assert (await _sign(api, "node-b", token)).status_code == 401
        assert (await api.get(f"/api/service/nodes/{node_id}/config", headers=bearer(token))).status_code == 401
        r = await api.request("DELETE", f"/api/service/nodes/{node_id}", json={"confirmation": "laptop-10-100-0-34"}, headers=bearer(token))
        assert r.status_code == 401


@pytest.mark.asyncio
async def test_service_config_has_etag(api):
    node_id = await _signed_node(api)
    first = await api.get(f"/api/service/nodes/{node_id}/config", headers=bearer(service_token()))
    again = await api.get(
        f"/api/service/nodes/{node_id}/config", headers={**bearer(service_token()), "If-None-Match": first.headers["etag"]}
    )
    assert again.status_code == 304


@pytest.mark.asyncio
async def test_service_finds_nodes_by_hostname(api):
    node_id = await _signed_node(api)
    url = "/api/service/nodes?network_id=1&hostname="
    found = await api.get(url + "laptop-10-100-0-34", headers=bearer(service_token()))
    assert found.status_code == 200
    public_key = (api.tmp_path / "laptop-10-100-0-34.pub").read_text()
    assert found.json() == [
        {"id": node_id, "hostname": "laptop-10-100-0-34", "ip_address": "10.100.0.34", "public_key": public_key}
    ]
    assert (await api.get(url + "nope", headers=bearer(service_token()))).json() == []
    person = person_token(system_role="system-admin", mfa="ok")
    assert (await api.get(url + "laptop-10-100-0-34", headers=bearer(person))).status_code == 401


@pytest.mark.asyncio
async def test_unknown_node_is_404(api):
    assert (await api.get("/api/service/nodes/999/config", headers=bearer(service_token()))).status_code == 404


@pytest.mark.asyncio
async def test_no_service_subjects_disables_service_tokens(api, monkeypatch):
    monkeypatch.setattr(settings, "service_subjects", [])
    r = await _sign(api, "node-a", service_token())
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_people_still_need_reauth_to_delete(api):
    node_id = await _signed_node(api)
    async with api.sessions() as s:
        owner = User(oidc_sub="google-sub-1", email=f"alice@{DOMAIN}", system_role="user")
        s.add(owner)
        await s.flush()
        s.add(NetworkPermission(user_id=owner.id, network_id=1, role="owner", can_manage_nodes=True))
        await s.commit()
    # The network's owner, from an allowed Workspace domain, who passed 2FA.
    token = person_token(mfa="ok")
    assert (await api.get(f"/api/nodes/{node_id}/config", headers=bearer(token))).status_code == 200
    r = await api.request("DELETE", f"/api/nodes/{node_id}", json={"reauth_token": "forged", "confirmation": "laptop-10-100-0-34"}, headers=bearer(token))
    assert r.status_code == 403
