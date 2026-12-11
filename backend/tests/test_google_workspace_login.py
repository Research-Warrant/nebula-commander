"""Google Workspace-only login: domain allowlist (callback and raw IdP Bearer tokens)
and system-admin from oidc_admin_emails or the DB role, re-resolved per request."""
import time
from urllib.parse import parse_qs, urlparse

import pytest
import pytest_asyncio
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from jose import jwk, jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.api import auth as auth_api
from backend.api import users as users_api
from backend.auth import mfa, oidc
from backend.config import settings
from backend.database import get_session
from backend.models import Base, User
from backend.models.db import AuditLog

CLIENT_ID = "nc-test-client"
DOMAIN = "example.org"
ADMIN = f"admin@{DOMAIN}"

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


def idp_claims(**overrides) -> dict:
    claims = {
        "iss": "https://idp.test",
        "aud": CLIENT_ID,
        "sub": "google-sub-1",
        "email": f"alice@{DOMAIN}",
        "email_verified": True,
        "hd": DOMAIN,
        "iat": int(time.time()),
        "exp": int(time.time()) + 600,
    }
    claims.update(overrides)
    return {k: v for k, v in claims.items() if v is not None}


def idp_token(**overrides) -> str:
    """A raw ID token signed like the provider's, accepted via the JWKS path."""
    return jwt.encode(idp_claims(**overrides), _PRIVATE_PEM, algorithm="RS256", headers={"kid": "test-kid"})


class FakeOAuthClient:
    def __init__(self):
        self.userinfo_claims: dict = {}
        self.authorize_kwargs: dict = {}

    async def authorize_access_token(self, request):
        return {"userinfo": dict(self.userinfo_claims)}

    async def authorize_redirect(self, request, redirect_uri, **kwargs):
        from fastapi.responses import RedirectResponse

        self.authorize_kwargs = kwargs
        return RedirectResponse(url="https://idp.test/authorize")


@pytest_asyncio.fixture
async def api(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async def _session():
        async with sessions() as s:
            yield s
            await s.commit()

    fake = FakeOAuthClient()
    monkeypatch.setattr(settings, "oidc_issuer_url", "https://idp.test")
    monkeypatch.setattr(settings, "oidc_client_id", CLIENT_ID)
    monkeypatch.setattr(settings, "oidc_redirect_uri", "http://test/api/auth/callback")
    monkeypatch.setattr(settings, "oidc_admin_role_claim", None)
    monkeypatch.setattr(settings, "oidc_allowed_domains", [DOMAIN])
    monkeypatch.setattr(settings, "oidc_admin_emails", [ADMIN])
    # Any account from the domain signs in, as user by default. The email allowlist and
    # default role are covered in test_email_allowlist.py.
    monkeypatch.setattr(settings, "oidc_allowed_emails", ["*"])
    monkeypatch.setattr(settings, "oidc_default_system_role", None)
    monkeypatch.setattr(settings, "oidc_admin_from_db", True)
    monkeypatch.setattr(settings, "require_mfa", False)
    monkeypatch.setattr(auth_api, "get_oauth_client", lambda: fake)
    # Like the real lookup: only tokens whose kid is in the provider's JWKS.
    monkeypatch.setattr(
        oidc,
        "_get_signing_key_from_jwks",
        lambda token, issuer: _PUBLIC_JWK if jwt.get_unverified_header(token).get("kid") == "test-kid" else None,
    )

    app = FastAPI()
    app.include_router(auth_api.router)
    app.include_router(users_api.router)
    app.dependency_overrides[get_session] = _session
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        client.sessions = sessions
        client.fake = fake
        yield client
    await engine.dispose()


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def login(api, **overrides):
    """Run /api/auth/callback with these provider claims; return (redirect, token or None)."""
    api.fake.userinfo_claims = idp_claims(**overrides)
    r = await api.get("/api/auth/callback")
    assert r.status_code in (302, 307), r.text
    location = r.headers["location"]
    code = parse_qs(urlparse(location).query).get("code")
    if not code:
        return location, None
    ex = await api.post("/api/auth/exchange", json={"code": code[0]})
    assert ex.status_code == 200, ex.text
    return location, ex.json()["token"]


async def users(api) -> list[User]:
    async with api.sessions() as s:
        return (await s.execute(select(User))).scalars().all()


async def audit_rows(api, action: str) -> list[AuditLog]:
    async with api.sessions() as s:
        return (await s.execute(select(AuditLog).where(AuditLog.action == action))).scalars().all()


async def me(api, token: str) -> dict:
    return (await api.get("/api/auth/me", headers=bearer(token))).json()


# --- 1. Domain allowlist at the callback ---------------------------------------------

@pytest.mark.asyncio
async def test_workspace_account_logs_in_as_user(api):
    _, token = await login(api)
    assert token
    body = await me(api, token)
    assert body["authenticated"] is True
    assert body["system_role"] == "user"
    assert [u.email for u in await users(api)] == [f"alice@{DOMAIN}"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"hd": "other.org", "email": "bob@other.org"}, "domain_not_allowed"),
        ({"hd": None, "email": "someone@gmail.com"}, "missing_hd"),
        ({"email_verified": False}, "email_unverified"),
        ({"email_verified": None}, "email_unverified"),
        # The email suffix alone is never trusted.
        ({"hd": None, "email": f"mallory@{DOMAIN}"}, "missing_hd"),
    ],
)
async def test_callback_rejects_outside_allowlist(api, overrides, reason):
    location, token = await login(api, **overrides)
    assert token is None
    assert location.endswith("/login?error=domain_not_allowed")
    assert await users(api) == []
    rows = await audit_rows(api, "auth_login_rejected")
    assert len(rows) == 1 and rows[0].result == "failure" and reason in rows[0].details


@pytest.mark.asyncio
async def test_email_verified_as_string_is_accepted(api):
    _, token = await login(api, email_verified="true")
    assert token


@pytest.mark.asyncio
async def test_no_allowlist_keeps_upstream_behavior(api, monkeypatch):
    monkeypatch.setattr(settings, "oidc_allowed_domains", [])
    _, token = await login(api, hd=None, email="someone@gmail.com")
    assert token


@pytest.mark.asyncio
async def test_login_sends_hd_hint_for_a_single_domain(api, monkeypatch):
    await api.get("/api/auth/login")
    assert api.fake.authorize_kwargs == {"hd": DOMAIN}
    monkeypatch.setattr(settings, "oidc_allowed_domains", [DOMAIN, "other.org"])
    await api.get("/api/auth/login")
    assert api.fake.authorize_kwargs == {}


# --- 1b. Same check for raw IdP tokens sent as Bearer ---------------------------------

@pytest.mark.asyncio
async def test_raw_idp_token_from_allowed_domain_works(api):
    body = await me(api, idp_token())
    assert body["authenticated"] is True and body["email"] == f"alice@{DOMAIN}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"hd": "other.org", "email": "bob@other.org"},
        {"hd": None, "email": "someone@gmail.com"},
        {"email_verified": False},
    ],
)
async def test_raw_idp_token_outside_allowlist_is_rejected(api, overrides):
    body = await me(api, idp_token(**overrides))
    assert body["authenticated"] is False


@pytest.mark.asyncio
async def test_session_minted_before_allowlist_is_rejected(api):
    """A session from before the allowlist was turned on carries no hd."""
    old = mfa.mint_session_token(
        {"sub": "gmail-sub", "email": "someone@gmail.com", "system_role": "user", "role": "user"}, "none"
    )
    assert (await me(api, old))["authenticated"] is False


# --- 2. system-admin from oidc_admin_emails or the DB role ----------------------------

@pytest.mark.asyncio
async def test_listed_email_is_admin_but_db_row_stays_user(api):
    _, token = await login(api, sub="admin-sub", email=ADMIN)
    assert (await me(api, token))["system_role"] == "system-admin"
    assert [u.system_role for u in await users(api)] == ["user"]


@pytest.mark.asyncio
async def test_listed_email_needs_verified_email(api, monkeypatch):
    monkeypatch.setattr(settings, "oidc_allowed_domains", [])
    _, token = await login(api, sub="admin-sub", email=ADMIN, email_verified=False)
    assert (await me(api, token))["system_role"] == "user"


@pytest.mark.asyncio
async def test_removed_from_list_is_demoted_on_next_request(api, monkeypatch):
    _, token = await login(api, sub="admin-sub", email=ADMIN)
    assert (await me(api, token))["system_role"] == "system-admin"
    monkeypatch.setattr(settings, "oidc_admin_emails", [])
    assert (await me(api, token))["system_role"] == "user"


@pytest.mark.asyncio
async def test_promotion_and_demotion_from_users_page_apply_per_request(api):
    _, token = await login(api)
    assert (await me(api, token))["system_role"] == "user"

    async def set_db_role(role):
        async with api.sessions() as s:
            (await s.execute(select(User))).scalar_one().system_role = role
            await s.commit()

    await set_db_role("system-admin")
    assert (await me(api, token))["system_role"] == "system-admin"
    # A fresh login keeps the promotion.
    _, token2 = await login(api)
    assert (await me(api, token2))["system_role"] == "system-admin"
    await set_db_role("user")
    assert (await me(api, token))["system_role"] == "user"


@pytest.mark.asyncio
async def test_db_role_is_ignored_unless_enabled(api, monkeypatch):
    """Upstream default: rows stored as system-admin by older versions grant nothing."""
    monkeypatch.setattr(settings, "oidc_admin_from_db", False)
    async with api.sessions() as s:
        s.add(User(oidc_sub="google-sub-1", email=f"alice@{DOMAIN}", system_role="system-admin"))
        await s.commit()
    _, token = await login(api)
    assert (await me(api, token))["system_role"] == "user"


@pytest.mark.asyncio
async def test_provider_role_claim_still_grants_admin(api, monkeypatch):
    monkeypatch.setattr(settings, "oidc_admin_role_claim", "roles")
    _, token = await login(api, roles=["system-admin"])
    assert (await me(api, token))["system_role"] == "system-admin"
    # The DB role is only for promotions from the Users page: once the provider
    # drops the claim, the next login is a plain user.
    assert [u.system_role for u in await users(api)] == ["user"]
    _, token = await login(api, roles=[])
    assert (await me(api, token))["system_role"] == "user"


@pytest.mark.asyncio
async def test_raw_idp_token_for_listed_email_is_admin(api):
    body = await me(api, idp_token(sub="admin-sub", email=ADMIN))
    assert body["system_role"] == "system-admin"


@pytest.mark.asyncio
async def test_listed_admin_without_a_row_is_not_persisted_as_admin(api, monkeypatch):
    """Endpoints that create the caller's row store "user", never the effective role."""
    token = idp_token(sub="admin-sub", email=ADMIN)
    r = await api.put("/api/users/me/theme", json={"theme": {}}, headers=bearer(token))
    assert r.status_code == 200, r.text
    assert [u.system_role for u in await users(api)] == ["user"]
    monkeypatch.setattr(settings, "oidc_admin_emails", [])
    assert (await me(api, token))["system_role"] == "user"


@pytest.mark.asyncio
async def test_session_token_minted_with_mfa_still_resolves_role(api):
    token = mfa.mint_session_token(
        {"sub": "admin-sub", "email": ADMIN, "email_verified": True, "hd": DOMAIN, "system_role": "user", "idp_role": "user"},
        "none",
    )
    assert (await me(api, token))["system_role"] == "system-admin"


# --- 3. Step-up reauth compatible with Google -----------------------------------------

ACCESS_TOKEN = "provider-access-token"


def _at_hash(access_token: str) -> str:
    import base64
    import hashlib

    digest = hashlib.sha256(access_token.encode()).digest()
    return base64.urlsafe_b64encode(digest[:16]).rstrip(b"=").decode()


class FakeTokenEndpoint:
    """Stands in for httpx.AsyncClient in backend.api.auth: answers the code exchange."""

    response: dict = {}

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, data=None, headers=None):
        import httpx

        return httpx.Response(200, json=FakeTokenEndpoint.response, request=httpx.Request("POST", url))


@pytest_asyncio.fixture
async def google_reauth(api, monkeypatch):
    from types import SimpleNamespace

    async def metadata():
        return {"authorization_endpoint": "https://idp.test/authorize", "token_endpoint": "https://idp.test/token"}

    monkeypatch.setattr(auth_api, "_get_discovery_metadata", metadata)
    monkeypatch.setattr(auth_api, "httpx", SimpleNamespace(AsyncClient=FakeTokenEndpoint))
    monkeypatch.setattr(settings, "oidc_reauth_prompt", "select_account")
    monkeypatch.setattr(settings, "oidc_reauth_max_age", 0)
    monkeypatch.setattr(settings, "oidc_reauth_request_auth_time_claim", True)
    monkeypatch.setattr(settings, "oidc_reauth_max_auth_age_seconds", 600)
    return api


async def start_reauth(api) -> tuple[str, str]:
    """Log alice in, open a reauth challenge; return (session token, reauth URL)."""
    _, token = await login(api)
    r = await api.post("/api/auth/reauth/challenge", headers=bearer(token))
    assert r.status_code == 200, r.text
    return token, r.json()["reauth_url"]


async def finish_reauth(api, reauth_url: str, **id_overrides) -> str:
    state = parse_qs(urlparse(reauth_url).query)["state"][0]
    FakeTokenEndpoint.response = {
        "access_token": ACCESS_TOKEN,
        "id_token": idp_token(at_hash=_at_hash(ACCESS_TOKEN), **id_overrides),
    }
    r = await api.get("/api/auth/reauth/callback", params={"state": state, "code": "provider-code"})
    assert r.status_code in (302, 307), r.text
    return r.headers["location"]


@pytest.mark.asyncio
async def test_reauth_url_uses_configured_prompt_max_age_and_claims(google_reauth):
    _, url = await start_reauth(google_reauth)
    q = parse_qs(urlparse(url).query)
    assert q["prompt"] == ["select_account"]
    assert q["max_age"] == ["0"]
    assert q["claims"] == ['{"id_token":{"auth_time":{"essential":true}}}']
    assert q["hd"] == [DOMAIN]


@pytest.mark.asyncio
async def test_reauth_url_defaults_to_prompt_login(api, monkeypatch):
    async def metadata():
        return {"authorization_endpoint": "https://idp.test/authorize"}

    monkeypatch.setattr(auth_api, "_get_discovery_metadata", metadata)
    monkeypatch.setattr(settings, "oidc_allowed_domains", [])
    _, url = await start_reauth(api)
    q = parse_qs(urlparse(url).query)
    assert q["prompt"] == ["login"]
    assert "max_age" not in q and "claims" not in q and "hd" not in q


@pytest.mark.asyncio
async def test_reauth_with_recent_auth_time_succeeds(google_reauth):
    _, url = await start_reauth(google_reauth)
    location = await finish_reauth(google_reauth, url, auth_time=int(time.time()) - 60)
    assert "/reauth/complete?code=" in location


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_age", [None, 3600])
async def test_reauth_with_missing_or_old_auth_time_is_rejected(google_reauth, auth_age):
    _, url = await start_reauth(google_reauth)
    auth_time = None if auth_age is None else int(time.time()) - auth_age
    location = await finish_reauth(google_reauth, url, auth_time=auth_time)
    assert location.endswith("/reauth/complete?error=reauth_stale")
    rows = await audit_rows(google_reauth, "auth_reauth_rejected")
    assert len(rows) == 1 and rows[0].result == "failure"


@pytest.mark.asyncio
async def test_reauth_rejects_id_token_not_signed_by_provider(google_reauth):
    _, url = await start_reauth(google_reauth)
    state = parse_qs(urlparse(url).query)["state"][0]
    forged = jwt.encode(idp_claims(auth_time=int(time.time())), "not-the-provider-key", algorithm="HS256")
    FakeTokenEndpoint.response = {"access_token": ACCESS_TOKEN, "id_token": forged}
    r = await google_reauth.get("/api/auth/reauth/callback", params={"state": state, "code": "provider-code"})
    assert r.headers["location"].endswith("/reauth/complete?error=reauth_failed")


@pytest.mark.asyncio
async def test_reauth_without_auth_time_settings_keeps_old_behavior(google_reauth, monkeypatch):
    monkeypatch.setattr(settings, "oidc_reauth_max_age", None)
    monkeypatch.setattr(settings, "oidc_reauth_request_auth_time_claim", False)
    _, url = await start_reauth(google_reauth)
    location = await finish_reauth(google_reauth, url)
    assert "/reauth/complete?code=" in location
