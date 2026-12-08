"""signing_enabled=false: every path that issues a host certificate returns 503 before
allocating an IP, generating a CA or touching the cert store; existing nodes are left as they were."""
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
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.api import certificates as certificates_api
from backend.api import nodes as nodes_api
from backend.api import service as service_api
from backend.auth import oidc
from backend.config import settings
from backend.database import get_session
from backend.main import signing_disabled_handler
from backend.models import AllocatedIP, Base, BlockedCertificate, Network, NetworkPermission, Node, User
from backend.services.cert_manager import SigningDisabledError
from backend.services.cert_store import host_cert_path

pytestmark = pytest.mark.skipif(shutil.which("nebula-cert") is None, reason="needs nebula-cert on PATH")

SERVICE = "svc-broker"
ISSUER = "nebula-commander-service"
DOMAIN = "example.org"
ADMIN = f"admin@{DOMAIN}"
DISABLED = "Certificate signing is disabled on this server."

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


def service_token() -> str:
    now = int(time.time())
    claims = {"sub": SERVICE, "iss": ISSUER, "system_role": "system-admin", "iat": now, "exp": now + 60}
    return jwt.encode(claims, settings.jwt_secret_key, algorithm="HS256")


def admin_token() -> str:
    """A Workspace admin's raw ID token (JWKS path); admin through oidc_admin_emails."""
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


@pytest_asyncio.fixture
async def api(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cert_store_path", str(tmp_path / "certs"))
    monkeypatch.setattr(settings, "oidc_issuer_url", "https://idp.test")
    monkeypatch.setattr(settings, "oidc_client_id", "nc-test-client")
    monkeypatch.setattr(settings, "oidc_admin_role_claim", None)
    monkeypatch.setattr(settings, "oidc_allowed_domains", [DOMAIN])
    monkeypatch.setattr(settings, "oidc_admin_emails", [ADMIN])
    monkeypatch.setattr(settings, "require_mfa", False)
    monkeypatch.setattr(settings, "service_subjects", [SERVICE])
    monkeypatch.setattr(settings, "service_token_issuer", ISSUER)
    monkeypatch.setattr(settings, "service_token_max_ttl_seconds", 300)
    monkeypatch.setattr(settings, "signing_enabled", True)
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
        s.add(Network(name="net", subnet_cidr="10.100.0.0/24"))
        # Node routes need network membership even for a system-admin (upstream design).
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
    for router in (certificates_api.router, nodes_api.router, service_api.router):
        app.include_router(router)
    app.add_exception_handler(SigningDisabledError, signing_disabled_handler)
    app.dependency_overrides[get_session] = _session

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        client.sessions = sessions
        client.tmp_path = tmp_path
        client.monkeypatch = monkeypatch
        yield client
    await engine.dispose()


def _public_key(tmp_path, name: str) -> str:
    key, pub = tmp_path / f"{name}.key", tmp_path / f"{name}.pub"
    subprocess.run(["nebula-cert", "keygen", "-out-key", str(key), "-out-pub", str(pub)], check=True)
    return pub.read_text()


def _sign_body(api, name: str, ip: str) -> dict:
    return {
        "network_id": 1,
        "name": name,
        "public_key": _public_key(api.tmp_path, name),
        "suggested_ip": ip,
        "duration_days": 1,
    }


def _disable(api) -> None:
    api.monkeypatch.setattr(settings, "signing_enabled", False)


async def _counts(api) -> tuple[int, int, int]:
    async with api.sessions() as s:
        return (
            await s.scalar(select(func.count()).select_from(AllocatedIP)),
            await s.scalar(select(func.count()).select_from(Node)),
            await s.scalar(select(func.count()).select_from(BlockedCertificate)),
        )


def _assert_disabled(r) -> None:
    assert r.status_code == 503, r.text
    assert r.json() == {"detail": DISABLED}


@pytest.mark.asyncio
async def test_enabled_by_default_signs():
    from backend.config import Settings

    assert Settings.model_fields["signing_enabled"].default is True


@pytest.mark.asyncio
async def test_main_app_maps_signing_disabled_to_503():
    from backend import main  # other tests reload main: read the handler from the live module

    assert main.app.exception_handlers.get(SigningDisabledError) is main.signing_disabled_handler


@pytest.mark.parametrize(
    "path,token",
    [
        ("/api/certificates/sign", admin_token),
        ("/api/service/certificates/sign", service_token),
    ],
)
@pytest.mark.asyncio
async def test_sign_is_refused_with_no_side_effects(api, path, token):
    _disable(api)
    r = await api.post(path, json=_sign_body(api, "laptop", "10.100.0.34"), headers=bearer(token()))
    _assert_disabled(r)
    assert await _counts(api) == (0, 0, 0)
    # No CA generated, no cert written: the network's store directory was never created.
    assert not (api.tmp_path / "certs" / "1").exists()


@pytest.mark.asyncio
async def test_create_node_is_refused_with_no_side_effects(api):
    _disable(api)
    body = {"network_id": 1, "name": "lighthouse", "suggested_ip": "10.100.0.1", "duration_days": 1}
    r = await api.post("/api/certificates/create", json=body, headers=bearer(admin_token()))
    _assert_disabled(r)
    assert await _counts(api) == (0, 0, 0)
    assert not (api.tmp_path / "certs" / "1").exists()


async def _signed_node(api) -> int:
    r = await api.post(
        "/api/service/certificates/sign",
        json=_sign_body(api, "laptop", "10.100.0.34"),
        headers=bearer(service_token()),
    )
    assert r.status_code == 200, r.text
    return r.json()["node_id"]


@pytest.mark.asyncio
async def test_reenroll_is_refused_and_keeps_the_current_certificate(api):
    node_id = await _signed_node(api)
    crt = host_cert_path(1, "laptop")
    assert crt.exists()
    before = await _counts(api)

    _disable(api)
    r = await api.post(f"/api/nodes/{node_id}/re-enroll", headers=bearer(admin_token()))
    _assert_disabled(r)

    # Not retired: same IP, cert file still there, nothing blocklisted or quarantined.
    assert crt.exists()
    assert await _counts(api) == before
    async with api.sessions() as s:
        node = await s.scalar(select(Node).where(Node.id == node_id))
        assert node.ip_address == "10.100.0.34" and node.status == "active"
        held = await s.scalar(select(AllocatedIP).where(AllocatedIP.ip_address == "10.100.0.34"))
        assert held.quarantined_until is None


@pytest.mark.asyncio
async def test_group_change_that_needs_a_resign_is_refused_and_rolled_back(api):
    node_id = await _signed_node(api)
    crt = host_cert_path(1, "laptop")
    cert_before = crt.read_bytes()

    _disable(api)
    r = await api.patch(f"/api/nodes/{node_id}", json={"group": "servers"}, headers=bearer(admin_token()))
    _assert_disabled(r)

    assert crt.read_bytes() == cert_before
    async with api.sessions() as s:
        node = await s.scalar(select(Node).where(Node.id == node_id))
        assert (node.groups or []) == []


@pytest.mark.asyncio
async def test_non_signing_routes_still_work(api):
    node_id = await _signed_node(api)
    _disable(api)
    config = await api.get(f"/api/service/nodes/{node_id}/config", headers=bearer(service_token()))
    assert config.status_code == 200, config.text
    r = await api.request(
        "DELETE", f"/api/service/nodes/{node_id}", json={"confirmation": "laptop"}, headers=bearer(service_token())
    )
    assert r.status_code == 204, r.text


@pytest.mark.asyncio
async def test_refusals_are_not_masked_for_unauthorised_callers(api):
    """Auth and permission checks still come first: no 503 hint to an anonymous caller."""
    _disable(api)
    r = await api.post("/api/certificates/sign", json=_sign_body(api, "laptop", "10.100.0.34"))
    assert r.status_code == 401
