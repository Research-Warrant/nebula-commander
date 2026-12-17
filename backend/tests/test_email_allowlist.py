"""Sign-in email allowlist, invitations, and default system role.

Only OIDC_ADMIN_EMAILS is set, so it doubles as the sign-in allowlist and everyone
who gets in is system-admin by default. An org account (OIDC_ALLOWED_DOMAINS) off the
list gets in with a pending invitation or a network membership."""
import time
from datetime import datetime, timedelta

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.api import auth as auth_api
from backend.api import invitations as invitations_api
from backend.api import users as users_api
from backend.auth import mfa, oidc
from backend.config import Settings, settings
from backend.database import get_session
from backend.models import Base, Invitation, Network, NetworkPermission, User

from .test_google_workspace_login import (
    ADMIN,
    CLIENT_ID,
    DOMAIN,
    FakeOAuthClient,
    _PUBLIC_JWK,
    audit_rows,
    bearer,
    finish_reauth,
    idp_token,
    login,
    me,
    users,
)
from . import test_google_workspace_login as gwl

ALICE = f"alice@{DOMAIN}"  # the default identity in gwl.idp_claims
CAROL = f"carol@{DOMAIN}"  # same Workspace domain, not on the list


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
    monkeypatch.setattr(settings, "oidc_admin_emails", [ADMIN, ALICE])
    monkeypatch.setattr(settings, "oidc_allowed_emails", [])
    monkeypatch.setattr(settings, "oidc_default_system_role", None)
    monkeypatch.setattr(settings, "oidc_admin_from_db", True)
    monkeypatch.setattr(settings, "require_mfa", False)
    monkeypatch.setattr(settings, "smtp_enabled", False)
    monkeypatch.setattr(auth_api, "get_oauth_client", lambda: fake)
    monkeypatch.setattr(
        oidc,
        "_get_signing_key_from_jwks",
        lambda token, issuer: _PUBLIC_JWK if gwl.jwt.get_unverified_header(token).get("kid") == "test-kid" else None,
    )

    app = FastAPI()
    app.include_router(auth_api.router)
    app.include_router(users_api.router)
    app.include_router(invitations_api.router)
    app.dependency_overrides[get_session] = _session
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        client.sessions = sessions
        client.fake = fake
        yield client
    await engine.dispose()


# --- Settings ---------------------------------------------------------------------------

def test_admin_list_is_the_allowlist_and_default_is_admin():
    s = Settings(oidc_issuer_url="https://idp.test", oidc_admin_emails="A@x.org, b@x.org")
    assert s.effective_allowed_emails() == ["a@x.org", "b@x.org"]
    assert s.effective_default_system_role() == "system-admin"


def test_explicit_allowlist_overrides_the_admin_list():
    s = Settings(oidc_issuer_url="https://idp.test", oidc_admin_emails="a@x.org", oidc_allowed_emails="a@x.org,c@x.org")
    assert s.effective_allowed_emails() == ["a@x.org", "c@x.org"]


def test_star_turns_the_email_check_off_and_default_back_to_user():
    s = Settings(oidc_issuer_url="https://idp.test", oidc_admin_emails="a@x.org", oidc_allowed_emails="*")
    assert s.effective_allowed_emails() == []
    assert s.effective_default_system_role() == "user"


def test_no_lists_keep_upstream_behavior():
    s = Settings(oidc_issuer_url="https://idp.test")
    assert s.effective_allowed_emails() == []
    assert s.effective_default_system_role() == "user"


def test_admin_default_without_an_email_list_is_refused():
    with pytest.raises(ValidationError, match="needs an email list"):
        Settings(oidc_issuer_url="https://idp.test", oidc_default_system_role="system-admin")
    with pytest.raises(ValidationError, match="needs an email list"):
        Settings(
            oidc_issuer_url="https://idp.test",
            oidc_admin_emails="a@x.org",
            oidc_allowed_emails="*",
            oidc_default_system_role="system-admin",
        )


def test_star_mixed_with_emails_is_refused():
    with pytest.raises(ValidationError):
        Settings(oidc_issuer_url="https://idp.test", oidc_allowed_emails="*,a@x.org")


# --- Sign-in ----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_listed_email_signs_in_without_invitation_as_admin(api):
    _, token = await login(api)
    assert token
    assert (await me(api, token))["system_role"] == "system-admin"
    # The default role is computed, never stored.
    assert [(u.email, u.system_role) for u in await users(api)] == [(ALICE, "user")]


@pytest.mark.asyncio
async def test_same_domain_email_not_listed_is_rejected_at_callback(api):
    location, token = await login(api, sub="carol-sub", email=CAROL)
    assert token is None
    assert location.endswith("/login?error=email_not_allowed")
    assert await users(api) == []
    rows = await audit_rows(api, "auth_login_rejected")
    assert len(rows) == 1 and "email_not_allowed" in rows[0].details


@pytest.mark.asyncio
async def test_domain_check_still_comes_first(api):
    location, token = await login(api, hd="other.org", email=f"alice@other.org")
    assert token is None
    assert location.endswith("/login?error=domain_not_allowed")


@pytest.mark.asyncio
async def test_listed_email_must_be_verified(api, monkeypatch):
    monkeypatch.setattr(settings, "oidc_allowed_domains", [])
    location, token = await login(api, email_verified=False)
    assert token is None
    assert "email_unverified" in (await audit_rows(api, "auth_login_rejected"))[0].details


@pytest.mark.asyncio
async def test_email_list_applies_without_a_domain_list(api, monkeypatch):
    monkeypatch.setattr(settings, "oidc_allowed_domains", [])
    _, token = await login(api, hd=None)
    assert token
    _, token = await login(api, sub="carol-sub", email=CAROL, hd=None)
    assert token is None


@pytest.mark.asyncio
async def test_raw_idp_token_not_listed_is_rejected(api):
    assert (await me(api, idp_token()))["authenticated"] is True
    assert (await me(api, idp_token(sub="carol-sub", email=CAROL)))["authenticated"] is False


@pytest.mark.asyncio
async def test_removed_from_the_list_loses_access_on_next_request(api, monkeypatch):
    _, token = await login(api)
    assert (await me(api, token))["authenticated"] is True
    monkeypatch.setattr(settings, "oidc_admin_emails", [ADMIN])
    assert (await me(api, token))["authenticated"] is False


@pytest.mark.asyncio
async def test_explicit_allowlist_lets_non_admins_in_with_the_default_role(api, monkeypatch):
    monkeypatch.setattr(settings, "oidc_allowed_emails", [ADMIN, ALICE, CAROL])
    monkeypatch.setattr(settings, "oidc_admin_emails", [ADMIN])
    _, token = await login(api, sub="carol-sub", email=CAROL)
    assert (await me(api, token))["system_role"] == "system-admin"


@pytest.mark.asyncio
async def test_default_user_restores_rbac(api, monkeypatch):
    """With the default set back to user, only admins by list/DB/claim are admin."""
    monkeypatch.setattr(settings, "oidc_allowed_emails", [ADMIN, ALICE])
    monkeypatch.setattr(settings, "oidc_admin_emails", [ADMIN])
    monkeypatch.setattr(settings, "oidc_default_system_role", "user")
    _, alice = await login(api)
    assert (await me(api, alice))["system_role"] == "user"
    _, admin = await login(api, sub="admin-sub", email=ADMIN)
    assert (await me(api, admin))["system_role"] == "system-admin"
    # A promotion from the Users page counts again.
    r = await api.patch(f"/api/users/{(await users(api))[0].id}", json={"system_role": "system-admin"}, headers=bearer(admin))
    assert r.status_code == 200, r.text
    assert (await me(api, alice))["system_role"] == "system-admin"


@pytest.mark.asyncio
async def test_me_reports_the_default_role(api):
    _, token = await login(api)
    assert (await me(api, token))["default_system_role"] == "system-admin"


# --- Step-up reauth ---------------------------------------------------------------------

@pytest_asyncio.fixture
async def reauth_api(api, monkeypatch):
    from types import SimpleNamespace

    async def metadata():
        return {"authorization_endpoint": "https://idp.test/authorize", "token_endpoint": "https://idp.test/token"}

    monkeypatch.setattr(auth_api, "_get_discovery_metadata", metadata)
    monkeypatch.setattr(auth_api, "httpx", SimpleNamespace(AsyncClient=gwl.FakeTokenEndpoint))
    monkeypatch.setattr(settings, "oidc_reauth_request_auth_time_claim", True)
    monkeypatch.setattr(settings, "oidc_reauth_max_auth_age_seconds", 600)
    return api


@pytest.mark.asyncio
async def test_reauth_for_listed_email_succeeds(reauth_api):
    _, url = await gwl.start_reauth(reauth_api)
    location = await finish_reauth(reauth_api, url, auth_time=int(time.time()) - 30)
    assert "/reauth/complete?code=" in location


@pytest.mark.asyncio
async def test_reauth_after_removal_from_the_list_is_rejected(reauth_api, monkeypatch):
    _, url = await gwl.start_reauth(reauth_api)
    monkeypatch.setattr(settings, "oidc_admin_emails", [ADMIN])
    location = await finish_reauth(reauth_api, url, auth_time=int(time.time()) - 30)
    assert location.endswith("/reauth/complete?error=reauth_failed")
    rows = await audit_rows(reauth_api, "auth_reauth_rejected")
    assert len(rows) == 1 and "email_not_allowed" in rows[0].details


# --- Users page -------------------------------------------------------------------------

async def _row(api, email: str) -> User:
    async with api.sessions() as s:
        return (await s.execute(select(User).where(User.email == email))).scalar_one()


@pytest.mark.asyncio
async def test_nobody_changes_their_own_role(api):
    _, token = await login(api)
    alice = await _row(api, ALICE)
    for role in ("system-admin", "user"):
        r = await api.patch(f"/api/users/{alice.id}", json={"system_role": role}, headers=bearer(token))
        assert r.status_code == 403
    assert (await _row(api, ALICE)).system_role == "user"


@pytest.mark.asyncio
async def test_an_admin_changes_someone_elses_stored_role(api):
    _, alice_token = await login(api)
    await login(api, sub="admin-sub", email=ADMIN)
    admin = await _row(api, ADMIN)
    r = await api.patch(f"/api/users/{admin.id}", json={"system_role": "system-admin"}, headers=bearer(alice_token))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["system_role"] == "system-admin" and body["effective_role"] == "system-admin"
    assert body["two_factor_enabled"] is False


@pytest.mark.asyncio
async def test_renamed_account_keeps_its_row_with_the_new_email(api, monkeypatch):
    """Same sub, new verified address on the list: the Users page judges the new one."""
    await login(api, sub="carol-sub", email=ALICE)
    monkeypatch.setattr(settings, "oidc_admin_emails", [ADMIN, CAROL])
    _, token = await login(api, sub="carol-sub", email=CAROL)
    assert [u.email for u in await users(api)] == [CAROL]
    body = (await api.get("/api/users", headers=bearer(token))).json()
    assert [(u["email"], u["effective_role"]) for u in body] == [(CAROL, "system-admin")]


@pytest.mark.asyncio
async def test_unverified_email_never_overwrites_the_stored_one(api, monkeypatch):
    monkeypatch.setattr(settings, "oidc_allowed_domains", [])
    monkeypatch.setattr(settings, "oidc_admin_emails", [])  # no lists: unverified may sign in
    await login(api, sub="s1", email=ALICE)
    await login(api, sub="s1", email=CAROL, email_verified=False)
    assert [u.email for u in await users(api)] == [ALICE]


@pytest.mark.asyncio
async def test_users_list_shows_effective_roles(api, monkeypatch):
    _, token = await login(api)
    async with api.sessions() as s:
        # Signed in before the list existed: kept out now.
        s.add(User(oidc_sub="carol-sub", email=CAROL, system_role="user"))
        await s.commit()
    body = {u["email"]: u for u in (await api.get("/api/users", headers=bearer(token))).json()}
    assert body[ALICE]["system_role"] == "user"
    assert body[ALICE]["effective_role"] == "system-admin"
    assert body[CAROL]["effective_role"] == "no-access"

    monkeypatch.setattr(settings, "oidc_allowed_emails", [ADMIN, ALICE, CAROL])
    monkeypatch.setattr(settings, "oidc_admin_emails", [ALICE])
    monkeypatch.setattr(settings, "oidc_default_system_role", "user")
    body = {u["email"]: u for u in (await api.get("/api/users", headers=bearer(token))).json()}
    assert body[ALICE]["effective_role"] == "system-admin"
    assert body[CAROL]["effective_role"] == "user"
    detail = (await api.get(f"/api/users/{body[CAROL]['id']}", headers=bearer(token))).json()
    assert detail["effective_role"] == "user"


# --- Invitations ------------------------------------------------------------------------

async def _network(api) -> int:
    async with api.sessions() as s:
        net = Network(name="net", subnet_cidr="10.99.0.0/16")
        s.add(net)
        await s.commit()
        return net.id


@pytest.mark.asyncio
async def test_invitation_outside_the_org_is_refused(api):
    _, token = await login(api)
    network_id = await _network(api)
    r = await api.post("/api/invitations", json={"email": "bob@other.org", "network_id": network_id}, headers=bearer(token))
    assert r.status_code == 400
    assert "outside your organization" in r.json()["detail"]
    r = await api.post("/api/invitations", json={"email": CAROL, "network_id": network_id}, headers=bearer(token))
    assert r.status_code == 200, r.text


@pytest.mark.asyncio
async def test_invitation_without_a_domain_list_still_follows_the_email_list(api, monkeypatch):
    monkeypatch.setattr(settings, "oidc_allowed_domains", [])
    _, token = await login(api, hd=None)
    network_id = await _network(api)
    r = await api.post("/api/invitations", json={"email": CAROL, "network_id": network_id}, headers=bearer(token))
    assert r.status_code == 400
    assert "not allowed to sign in" in r.json()["detail"]


@pytest.mark.asyncio
async def test_resend_to_an_email_outside_the_org_is_refused(api, monkeypatch):
    _, token = await login(api)
    network_id = await _network(api)
    monkeypatch.setattr(settings, "oidc_allowed_domains", [DOMAIN, "other.org"])
    r = await api.post("/api/invitations", json={"email": "bob@other.org", "network_id": network_id}, headers=bearer(token))
    invitation_id = r.json()["id"]
    monkeypatch.setattr(settings, "oidc_allowed_domains", [DOMAIN])
    r = await api.post(f"/api/invitations/{invitation_id}/resend", headers=bearer(token))
    assert r.status_code == 400


# --- Sign-in by invitation --------------------------------------------------------------

async def _invite(api, admin_token: str, email: str = CAROL) -> dict:
    r = await api.post("/api/invitations", json={"email": email, "network_id": await _network(api)}, headers=bearer(admin_token))
    assert r.status_code == 200, r.text
    return r.json()


async def _insert_invitation(api, email: str, **overrides) -> None:
    """For invitations the API won't create (outside the org, already expired)."""
    async with api.sessions() as s:
        inviter = (await s.execute(select(User).where(User.email == ALICE))).scalar_one()
        net = Network(name=f"net-{email}", subnet_cidr="10.98.0.0/16")
        s.add(net)
        await s.flush()
        s.add(Invitation(**{
            "email": email, "network_id": net.id, "invited_by_user_id": inviter.id, "token": f"tok-{email}",
            "role": "member", "status": "pending", "expires_at": datetime.utcnow() + timedelta(days=7), **overrides,
        }))
        await s.commit()


@pytest.mark.asyncio
async def test_invited_org_account_signs_in_as_admin_before_and_after_accepting(api):
    _, alice = await login(api)
    invitation = await _invite(api, alice, email=CAROL.upper())  # matched case-insensitively
    _, carol = await login(api, sub="carol-sub", email=CAROL)
    assert carol
    assert (await me(api, carol))["system_role"] == "system-admin"

    r = await api.post(f"/api/invitations/{invitation['token']}/accept", headers=bearer(carol))
    assert r.status_code == 200, r.text
    _, carol = await login(api, sub="carol-sub", email=CAROL)
    assert carol
    assert (await me(api, carol))["system_role"] == "system-admin"
    body = {u["email"]: u for u in (await api.get("/api/users", headers=bearer(alice))).json()}
    assert body[CAROL]["effective_role"] == "system-admin"


@pytest.mark.asyncio
async def test_invited_account_outside_the_org_is_rejected(api):
    await login(api)
    await _insert_invitation(api, "bob@other.org")
    location, token = await login(api, sub="bob-sub", email="bob@other.org", hd="other.org")
    assert token is None
    assert location.endswith("/login?error=domain_not_allowed")
    # A personal account (no `hd`) with an invitation for its address doesn't pass either.
    await _insert_invitation(api, f"dave@{DOMAIN}")
    location, token = await login(api, sub="dave-sub", email=f"dave@{DOMAIN}", hd=None)
    assert token is None


@pytest.mark.asyncio
async def test_invitation_does_not_admit_without_a_domain_list(api, monkeypatch):
    await login(api)
    await _insert_invitation(api, CAROL)
    monkeypatch.setattr(settings, "oidc_allowed_domains", [])
    location, token = await login(api, sub="carol-sub", email=CAROL, hd=None)
    assert token is None
    assert location.endswith("/login?error=email_not_allowed")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [{"expires_at": datetime.utcnow() - timedelta(minutes=1)}, {"status": "revoked"}, {"status": "expired"}],
)
async def test_expired_or_revoked_invitation_does_not_admit(api, overrides):
    await login(api)
    await _insert_invitation(api, CAROL, **overrides)
    location, token = await login(api, sub="carol-sub", email=CAROL)
    assert token is None
    assert location.endswith("/login?error=email_not_allowed")


@pytest.mark.asyncio
async def test_revoking_the_invitation_blocks_the_next_request(api):
    _, alice = await login(api)
    invitation = await _invite(api, alice)
    _, carol = await login(api, sub="carol-sub", email=CAROL)
    assert (await me(api, carol))["authenticated"] is True
    r = await api.delete(f"/api/invitations/{invitation['id']}", headers=bearer(alice))
    assert r.status_code == 204, r.text
    assert (await me(api, carol))["authenticated"] is False
    location, token = await login(api, sub="carol-sub", email=CAROL)
    assert token is None


@pytest.mark.asyncio
async def test_removing_the_membership_blocks_the_next_request(api):
    _, alice = await login(api)
    invitation = await _invite(api, alice)
    _, carol = await login(api, sub="carol-sub", email=CAROL)
    r = await api.post(f"/api/invitations/{invitation['token']}/accept", headers=bearer(carol))
    assert r.status_code == 200, r.text
    assert (await me(api, carol))["authenticated"] is True
    async with api.sessions() as s:
        perm = (await s.execute(select(NetworkPermission))).scalar_one()
        await s.delete(perm)
        await s.commit()
    assert (await me(api, carol))["authenticated"] is False
    body = {u["email"]: u for u in (await api.get("/api/users", headers=bearer(alice))).json()}
    assert body[CAROL]["effective_role"] == "no-access"


@pytest.mark.asyncio
async def test_mfa_pending_token_is_unaffected(api):
    """The allowlist sits next to the 2FA gate, not instead of it."""
    token = mfa.mint_session_token(
        {"sub": "s", "email": ALICE, "email_verified": True, "hd": DOMAIN, "system_role": "user", "idp_role": "user"},
        "verify",
    )
    assert (await me(api, token))["authenticated"] is False
