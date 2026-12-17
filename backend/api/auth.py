"""Auth API: login and dev token for development."""
import json
import logging
import secrets
import time
from datetime import datetime, timedelta
from typing import Optional
from urllib.parse import urlencode, urlparse

import httpx
from authlib.integrations.starlette_client import OAuth
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from ..config import settings
from ..auth import mfa
from ..auth import oidc as oidc_auth
from ..auth.oidc import (
    UserInfo,
    get_current_user_optional,
    is_true_claim,
    require_user,
    resolve_system_role,
    sign_in_rejection,
)
from ..auth.reauth import create_reauth_challenge, mark_reauth_completed, create_reauth_token
from ..database import get_session
from ..models.db import AuthExchangeCode, User
from ..services import instance_identity
from ..services.audit import get_client_ip, log_audit
from jose import JWTError, jwk, jwt
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth", tags=["auth"])

# OAuth client setup
oauth = OAuth()


def get_safe_redirect_url(request: Request) -> str:
    """
    Get a safe redirect URL for OAuth/OIDC callbacks.
    
    Prevents open redirect vulnerabilities by:
    1. Using OIDC redirect URI as primary source of truth
    2. Validating against allowed_redirect_hosts whitelist
    3. Falling back to request host only if explicitly allowed
    
    Returns the frontend base URL (scheme + host).
    """
    # Primary source: derive from OIDC redirect URI
    if settings.oidc_redirect_uri:
        parsed = urlparse(settings.oidc_redirect_uri)
        base_url = f"{parsed.scheme}://{parsed.netloc}"
        return base_url
    
    # Secondary: check if we have an allowed hosts whitelist
    if settings.allowed_redirect_hosts:
        request_host = request.headers.get("host", request.url.netloc)
        
        # Validate request host against whitelist
        for allowed_host in settings.allowed_redirect_hosts:
            if request_host == allowed_host or request_host.startswith(f"{allowed_host}:"):
                return f"{request.url.scheme}://{request_host}"
        
        # Host not in whitelist - use first allowed host as fallback
        logger.warning(
            "Request host %s not in allowed_redirect_hosts, using first allowed host",
            request_host
        )
        return f"{request.url.scheme}://{settings.allowed_redirect_hosts[0]}"
    
    # Fallback: use request host (less secure, but maintains backward compatibility)
    # This should only happen in development when OIDC is not configured
    request_host = request.headers.get("host", request.url.netloc)
    logger.warning(
        "No redirect validation configured (oidc_redirect_uri or allowed_redirect_hosts empty), "
        "using request host: %s",
        request_host
    )
    return f"{request.url.scheme}://{request_host}"


async def _claim_imported_user(session: AsyncSession, user_info: dict, oidc_sub: str, client_ip):
    """Link a first-time login to a user brought in by an instance import.

    Imported users keep their permissions under oidc_sub "imported:<old sub>" because
    the new identity provider issues different subs. They are claimed by email, but only
    when the provider asserts the email is verified; otherwise anyone who registered with
    someone else's (unverified) address could inherit that person's access."""
    email = (user_info.get("email") or "").strip()
    verified = user_info.get("email_verified")
    if not email or not (verified is True or str(verified).lower() == "true"):
        return None
    candidates = (
        await session.execute(
            select(User).where(
                User.oidc_sub.like("imported:%"),
                func.lower(User.email) == email.lower(),
            ).limit(2)
        )
    ).scalars().all()
    if len(candidates) != 1:
        return None
    user = candidates[0]
    user.oidc_sub = oidc_sub
    await session.flush()
    await log_audit(
        session,
        "user_import_claimed",
        resource_type="user",
        resource_id=user.id,
        actor_user_id=user.id,
        actor_identifier=email,
        client_ip=client_ip,
    )
    return user


async def _create_exchange_code(token: str, session: AsyncSession) -> str:
    """Store a JWT server-side and return a one-time opaque code to hand to the
    frontend instead, so the token never appears in a redirect URL."""
    code = secrets.token_urlsafe(32)
    row = AuthExchangeCode(
        code=code,
        token=token,
        expires_at=datetime.utcnow() + timedelta(seconds=60),
    )
    session.add(row)
    await session.flush()
    return code


def get_oauth_client():
    """Get or create OAuth client for OIDC."""
    if not settings.oidc_issuer_url:
        return None
    
    # Register OAuth client if not already registered
    if not hasattr(oauth, 'oidc'):
        # Use public issuer URL for discovery when set so the browser redirect (login)
        # goes to the correct host:port; otherwise use internal issuer URL.
        issuer_for_discovery = settings.oidc_public_issuer_url or settings.oidc_issuer_url
        well_known_url = f"{issuer_for_discovery.rstrip('/')}/.well-known/openid-configuration"

        oauth.register(
            name='oidc',
            client_id=settings.oidc_client_id,
            client_secret=settings.oidc_client_secret,
            server_metadata_url=well_known_url,
            client_kwargs={
                'scope': settings.oidc_scopes,
            }
        )
    return oauth.oidc


async def _get_discovery_metadata() -> dict:
    """Load (and let authlib cache) OIDC discovery metadata for the registered
    client. Returns {} if OIDC is not configured or metadata can't be loaded."""
    client = get_oauth_client()
    if not client:
        return {}
    try:
        return await client.load_server_metadata()
    except Exception as e:
        logger.warning("Failed to load OIDC discovery metadata: %s", e)
        return {}


class DevTokenResponse(BaseModel):
    token: str
    expires_in: int
    mfa: Optional[str] = None


@router.get("/dev-token", response_model=DevTokenResponse)
async def dev_token(
    request: Request,
    user: Optional[UserInfo] = Depends(get_current_user_optional),
    session: AsyncSession = Depends(get_session),
):
    """
    Return a JWT for development (debug mode, loopback only) or for standalone
    (no-OIDC) admin bootstrap when explicitly enabled via
    NEBULA_COMMANDER_STANDALONE_ADMIN_BOOTSTRAP. No authentication required.
    Disabled whenever OIDC is configured, and disabled by default otherwise.

    WARNING: This endpoint grants full admin access without authentication.
    Only use in development or for an explicitly opted-in standalone deployment.
    """
    if settings.oidc_issuer_url:
        # OIDC configured: this endpoint is never available, regardless of debug/bootstrap.
        raise HTTPException(status_code=404, detail="Not found")

    standalone_bootstrap = settings.standalone_admin_bootstrap
    if not settings.debug and not standalone_bootstrap:
        raise HTTPException(status_code=404, detail="Not found")

    if settings.debug and not standalone_bootstrap:
        client_host = request.client.host if request.client else None
        if client_host not in ("127.0.0.1", "::1"):
            raise HTTPException(status_code=404, detail="Not found")

    # Log warning when dev-token is accessed
    # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure
    # This is intentional security logging, not a credential leak. "DEV-TOKEN" is a label, not an actual token.
    logger.warning(
        "DEV-TOKEN accessed from %s - granting admin access without authentication",
        request.client.host if request.client else "unknown"
    )
    claims = {
        "sub": "dev",
        "email": "dev@localhost",
        "role": "system-admin",
        "system_role": "system-admin",
    }
    mfa_state = await mfa.login_mfa_state(session, "dev")
    token = mfa.mint_session_token(claims, mfa_state)
    await log_audit(
        session,
        "auth_dev_token",
        actor_identifier="dev",
        client_ip=get_client_ip(request),
    )
    await session.commit()
    return DevTokenResponse(
        token=token,
        expires_in=(mfa.PENDING_MINUTES if mfa_state in mfa.PENDING_STATES else settings.jwt_expiration_minutes) * 60,
        mfa=mfa_state,
    )


class ExchangeRequest(BaseModel):
    code: str


class ExchangeResponse(BaseModel):
    token: str
    # mfa state of a login token (backend/auth/mfa.py): "verify"/"setup" = a second
    # factor is still owed before the token works anywhere but /api/auth/2fa/*.
    mfa: Optional[str] = None


@router.post("/exchange", response_model=ExchangeResponse)
async def exchange_code(body: ExchangeRequest, session: AsyncSession = Depends(get_session)):
    """
    Exchange a one-time code (received via the /auth/callback or /reauth/complete
    redirect) for the real JWT. Single-use, short-lived.
    """
    result = await session.execute(
        select(AuthExchangeCode).where(AuthExchangeCode.code == body.code)
    )
    row = result.scalar_one_or_none()
    if row is None or row.used_at is not None or datetime.utcnow() > row.expires_at:
        raise HTTPException(status_code=400, detail="Invalid or expired code")

    row.used_at = datetime.utcnow()
    await session.flush()
    try:
        state = jwt.get_unverified_claims(row.token).get("mfa")
    except Exception:
        state = None
    return ExchangeResponse(token=row.token, mfa=state)


@router.get("/me")
async def me(
    current_user: UserInfo = Depends(get_current_user_optional),
    session: AsyncSession = Depends(get_session),
):
    """Return current user info if authenticated."""
    if current_user is None:
        return {"authenticated": False, "require_mfa": settings.require_mfa}
    return {
        "authenticated": True,
        "sub": current_user.sub,
        "email": current_user.email,
        "role": current_user.role,
        "system_role": current_user.system_role,
        # The role everyone gets unless made admin another way (Users page explains it).
        "default_system_role": settings.effective_default_system_role() if settings.oidc_issuer_url else None,
        "two_factor_enabled": await mfa.enabled_for_sub(session, current_user.sub),
        "require_mfa": settings.require_mfa,
        # The UI shows a read-only banner while this instance is moving (backend/api/move.py).
        "moving_to": move.new_url if (move := await instance_identity.active_move(session)) else None,
    }


@router.get("/login")
async def login(request: Request):
    """
    Redirect to the configured OIDC provider for authentication.
    Only available when OIDC is configured.
    """
    if not settings.oidc_issuer_url:
        raise HTTPException(
            status_code=501,
            detail="OIDC not configured. Use /api/auth/dev-token for development."
        )
    
    client = get_oauth_client()
    if not client:
        raise HTTPException(status_code=500, detail="OAuth client not initialized")
    
    redirect_uri = settings.oidc_redirect_uri or request.url_for('callback')
    extra = {}
    if len(settings.oidc_allowed_domains) == 1:
        # Google preselects an account from this domain. A UX hint only: the
        # callback enforces the allowlist.
        extra["hd"] = settings.oidc_allowed_domains[0]
    return await client.authorize_redirect(request, redirect_uri, **extra)


@router.get("/oidc-status")
async def oidc_status():
    """
    Lightweight readiness check for the configured OIDC provider.
    Returns 200 when metadata can be loaded, 503 when the provider is unavailable.
    """
    if not settings.oidc_issuer_url:
        # OIDC not configured; treat as "disabled" rather than an error
        return {"status": "disabled"}

    client = get_oauth_client()
    if not client:
        raise HTTPException(status_code=500, detail="OAuth client not initialized")

    try:
        # Force metadata load; this is where we currently see RemoteProtocolError when the OIDC provider is down.
        await client.load_server_metadata()
        return {"status": "ok"}
    except Exception as exc:  # pragma: no cover - defensive catch for transport errors
        logger.warning("OIDC status check failed: %s", exc)
        raise HTTPException(status_code=503, detail="OIDC provider unavailable") from exc


@router.get("/callback")
async def callback(request: Request, session: AsyncSession = Depends(get_session)):
    """
    OAuth callback endpoint. Exchange authorization code for tokens,
    validate the ID token, and create a JWT for the frontend.
    """
    if not settings.oidc_issuer_url:
        raise HTTPException(status_code=501, detail="OIDC not configured")
    
    client = get_oauth_client()
    if not client:
        raise HTTPException(status_code=500, detail="OAuth client not initialized")
    
    client_ip = get_client_ip(request)
    try:
        # Exchange authorization code for tokens
        token = await client.authorize_access_token(request)
        
        # Get user info from ID token or userinfo endpoint
        user_info = token.get('userinfo')
        if not user_info:
            # Parse ID token if userinfo not included
            id_token = token.get('id_token')
            if id_token:
                user_info = id_token
            else:
                # Fetch from userinfo endpoint
                user_info = await client.userinfo(token=token)
        
        oidc_sub = user_info.get("sub")
        email = user_info.get("email") or user_info.get("preferred_username") or "unknown"

        # Domain and email allowlists (or an invitation), before any user row is created.
        rejection = await sign_in_rejection(session, user_info)
        if rejection:
            await log_audit(
                session,
                "auth_login_rejected",
                result="failure",
                actor_identifier=email,
                details={"reason": rejection, "hd": user_info.get("hd")},
                client_ip=client_ip,
            )
            await session.commit()
            error = "email_not_allowed" if rejection == "email_not_allowed" else "domain_not_allowed"
            return RedirectResponse(url=f"{get_safe_redirect_url(request)}/login?error={error}")

        # Map to system role (only system-admin is elevated; network ownership is per-network in backend)
        idp_role = "user"  # from the provider's claims only
        if settings.oidc_admin_role_claim:
            # Provider-agnostic: a single top-level claim configured for this provider.
            claim_value = user_info.get(settings.oidc_admin_role_claim)
            if isinstance(claim_value, str):
                claim_value = [claim_value]
            if isinstance(claim_value, list) and settings.oidc_admin_role_value in claim_value:
                idp_role = "system-admin"
        else:
            # Default: Keycloak's client-roles protocol mapper shape.
            resource_access = user_info.get("resource_access", {})
            client_roles = resource_access.get(settings.oidc_client_id, {}).get("roles", [])
            if settings.oidc_admin_role_value in client_roles:
                idp_role = "system-admin"

        # Get or create user and log login success
        user_result = await session.execute(select(User).where(User.oidc_sub == oidc_sub))
        db_user = user_result.scalar_one_or_none()
        if db_user:
            # A renamed account keeps its sub: store the verified email the lists just checked,
            # so the Users page judges the address that signs in.
            verified_email = user_info.get("email") if is_true_claim(user_info.get("email_verified")) else None
            if verified_email and db_user.email != verified_email:
                db_user.email = verified_email
        if not db_user:
            db_user = await _claim_imported_user(session, user_info, oidc_sub, client_ip)
        if not db_user:
            # Stored as "user": the DB role is only for promotions from the Users page.
            # Admin from oidc_admin_emails or the provider claim is re-checked on every
            # request/login, so storing it here would outlive its removal.
            db_user = User(oidc_sub=oidc_sub, email=email, system_role="user")
            session.add(db_user)
            await session.flush()

        system_role = resolve_system_role(
            user_info.get("email"), user_info.get("email_verified"), idp_role, db_user.system_role
        )
        claims = {
            "sub": oidc_sub,
            "email": user_info.get("email"),
            "email_verified": is_true_claim(user_info.get("email_verified")),
            "hd": user_info.get("hd"),
            "name": user_info.get("name", user_info.get("preferred_username")),
            "role": system_role,  # Legacy field for backward compatibility
            "system_role": system_role,
            "idp_role": idp_role,
        }
        await log_audit(
            session,
            "auth_login_success",
            resource_type="user",
            resource_id=db_user.id,
            actor_user_id=db_user.id,
            actor_identifier=email,
            client_ip=client_ip,
        )
        await session.commit()

        # Our own JWT for the frontend - a pending one while a second factor is owed
        # (backend/auth/mfa.py); /api/auth/2fa/verify or /confirm swaps it for a full one.
        our_token = mfa.mint_session_token(claims, await mfa.login_mfa_state(session, oidc_sub))

        # Redirect to frontend with a one-time exchange code, not the token itself -
        # avoids the JWT ending up in the URL/browser history/referrer/logs.
        # Use validated redirect URL to prevent open redirect attacks
        code = await _create_exchange_code(our_token, session)
        frontend_url = get_safe_redirect_url(request)
        redirect_url = f"{frontend_url}/auth/callback?code={code}"

        return RedirectResponse(url=redirect_url)
        
    except Exception as e:
        # Log error and redirect to login with error
        print(f"OAuth callback error: {e}")
        import traceback
        traceback.print_exc()
        await log_audit(
            session,
            "auth_login_failure",
            result="failure",
            actor_identifier="unknown",
            details={"reason": "oauth_error"},
            client_ip=client_ip,
        )
        await session.commit()
        # Use validated redirect URL to prevent open redirect attacks
        frontend_url = get_safe_redirect_url(request)
        error_url = f"{frontend_url}/login?error=auth_failed"
        return RedirectResponse(url=error_url)


@router.get("/logout")
async def logout(request: Request, session: AsyncSession = Depends(get_session)):
    """
    Logout from the configured OIDC provider (if it advertises end_session_endpoint
    via discovery) and clear the local session; otherwise just clear the local
    session.
    """
    await log_audit(
        session,
        "auth_logout",
        actor_identifier="unknown",
        client_ip=get_client_ip(request),
    )
    await session.commit()
    if not settings.oidc_issuer_url:
        # No OIDC, just redirect to frontend
        frontend_url = get_safe_redirect_url(request)
        return RedirectResponse(url=frontend_url)

    frontend_url = get_safe_redirect_url(request)

    metadata = await _get_discovery_metadata()
    end_session_endpoint = metadata.get("end_session_endpoint")
    if not end_session_endpoint:
        # Provider doesn't support RP-Initiated Logout; local-only logout.
        logger.info("OIDC provider has no end_session_endpoint; performing local-only logout")
        return RedirectResponse(url=frontend_url)

    # Standard OIDC RP-Initiated Logout params.
    logout_params = urlencode({
        'post_logout_redirect_uri': frontend_url,
        'client_id': settings.oidc_client_id,
    })
    logout_url = f"{end_session_endpoint}?{logout_params}"

    return RedirectResponse(url=logout_url)


class ReauthChallengeResponse(BaseModel):
    challenge: str
    reauth_url: str


@router.post("/reauth/challenge", response_model=ReauthChallengeResponse)
async def create_reauth(
    request: Request,
    user: UserInfo = Depends(require_user),
    session: AsyncSession = Depends(get_session),
):
    """
    Create a reauthentication challenge for critical operations.
    Returns a challenge token and URL to redirect to for reauthentication.
    """
    challenge = await create_reauth_challenge(user.sub, session)
    
    if not settings.oidc_issuer_url:
        # No OIDC, return a simple challenge (for dev mode)
        host = request.headers.get("host", request.url.netloc)
        reauth_url = f"{request.url.scheme}://{host}/auth/reauth/complete?challenge={challenge}"
        return ReauthChallengeResponse(
            challenge=challenge,
            reauth_url=reauth_url
        )
    
    reauth_redirect_uri = _get_reauth_redirect_uri(request)

    # Use the discovered authorization endpoint with the configured prompt (login by
    # default); challenge is passed as state (not in redirect_uri).
    metadata = await _get_discovery_metadata()
    authorization_endpoint = metadata.get("authorization_endpoint")
    if not authorization_endpoint:
        raise HTTPException(status_code=500, detail="OIDC provider metadata missing authorization_endpoint")
    params = {
        'client_id': settings.oidc_client_id,
        'redirect_uri': reauth_redirect_uri,
        'response_type': 'code',
        'scope': settings.oidc_scopes,
        'state': challenge,
    }
    if settings.oidc_reauth_prompt:
        params['prompt'] = settings.oidc_reauth_prompt
    if settings.oidc_reauth_max_age is not None:
        params['max_age'] = str(settings.oidc_reauth_max_age)
    if settings.oidc_reauth_request_auth_time_claim:
        params['claims'] = json.dumps({"id_token": {"auth_time": {"essential": True}}}, separators=(",", ":"))
    if len(settings.oidc_allowed_domains) == 1:
        params['hd'] = settings.oidc_allowed_domains[0]
    auth_params = urlencode(params)
    reauth_url = f"{authorization_endpoint}?{auth_params}"
    
    return ReauthChallengeResponse(
        challenge=challenge,
        reauth_url=reauth_url
    )


def _get_reauth_redirect_uri(request: Request) -> str:
    """Same redirect_uri as used when building the reauth auth URL (must match for token exchange)."""
    if settings.oidc_redirect_uri:
        return (
            settings.oidc_redirect_uri.rstrip("/").removesuffix("/api/auth/callback")
            + "/api/auth/reauth/callback"
        )
    return str(request.url_for("reauth_callback"))


def _verify_id_token(id_token: str, access_token: Optional[str]) -> Optional[dict]:
    """Claims of an ID token signed by the provider (JWKS) for our client, or None."""
    key_data = oidc_auth._get_signing_key_from_jwks(id_token, settings.oidc_issuer_url)
    if not key_data:
        logger.warning("Reauth id_token has no matching key in the provider's JWKS")
        return None
    try:
        return jwt.decode(
            id_token,
            jwk.construct(key_data),
            algorithms=["RS256", "RS384", "RS512"],
            audience=settings.oidc_client_id,
            access_token=access_token,  # checks at_hash when present
            options={"verify_aud": bool(settings.oidc_client_id)},
        )
    except JWTError as e:
        logger.warning("Reauth id_token failed verification: %s", e)
        return None


def _reauth_expects_auth_time() -> bool:
    return settings.oidc_reauth_max_age is not None or settings.oidc_reauth_request_auth_time_claim


def _stale_auth_reason(id_claims: Optional[dict]) -> Optional[str]:
    """Why the provider sign-in behind this reauth is not recent enough, or None."""
    auth_time = (id_claims or {}).get("auth_time")
    if not isinstance(auth_time, (int, float)):
        return "missing_auth_time"
    age = time.time() - auth_time
    if age > settings.oidc_reauth_max_auth_age_seconds:
        return f"auth_time_too_old ({int(age)}s)"
    return None


@router.get("/reauth/callback")
async def reauth_callback(request: Request, session: AsyncSession = Depends(get_session)):
    """
    Reauthentication callback endpoint. The OIDC provider redirects here with code
    and state (our challenge). We exchange the code for tokens manually (no authlib
    session) and validate state ourselves.
    """
    challenge = request.query_params.get("state") or ""
    if not challenge:
        frontend_url = get_safe_redirect_url(request)
        return RedirectResponse(url=f"{frontend_url}/reauth/complete?error=missing_state")

    if not settings.oidc_issuer_url:
        # Dev mode: just mark as completed
        await mark_reauth_completed("dev", challenge, session)
        token = create_reauth_token("dev", challenge)
        code = await _create_exchange_code(token, session)
        frontend_url = get_safe_redirect_url(request)
        return RedirectResponse(url=f"{frontend_url}/reauth/complete?code={code}")

    code = request.query_params.get("code")
    if not code:
        frontend_url = get_safe_redirect_url(request)
        return RedirectResponse(url=f"{frontend_url}/reauth/complete?error=missing_code")

    redirect_uri = _get_reauth_redirect_uri(request)
    metadata = await _get_discovery_metadata()
    token_url = metadata.get("token_endpoint")
    if not token_url:
        raise HTTPException(status_code=500, detail="OIDC provider metadata missing token_endpoint")

    try:
        async with httpx.AsyncClient(timeout=15.0) as http_client:
            token_response = await http_client.post(
                token_url,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "client_id": settings.oidc_client_id,
                    "client_secret": settings.oidc_client_secret,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            token_response.raise_for_status()
            token_data = token_response.json()
    except Exception as e:
        logger.exception("Reauth token exchange failed: %s", e)
        frontend_url = get_safe_redirect_url(request)
        return RedirectResponse(url=f"{frontend_url}/reauth/complete?error=reauth_failed")

    # Get user sub from the id_token, verified against the provider's JWKS.
    user_sub = None
    id_claims = None
    id_token = token_data.get("id_token")
    if id_token:
        id_claims = _verify_id_token(id_token, token_data.get("access_token"))
        if id_claims is None:
            frontend_url = get_safe_redirect_url(request)
            return RedirectResponse(url=f"{frontend_url}/reauth/complete?error=reauth_failed")
        user_sub = id_claims.get("sub")

    # The provider may not force a fresh login (Google ignores prompt=login and
    # max_age), so when auth_time is expected, require a recent provider sign-in.
    if _reauth_expects_auth_time():
        stale = _stale_auth_reason(id_claims)
        if stale:
            await log_audit(
                session,
                "auth_reauth_rejected",
                result="failure",
                actor_identifier=(id_claims or {}).get("email") or user_sub or "unknown",
                details={"reason": stale},
                client_ip=get_client_ip(request),
            )
            await session.commit()
            frontend_url = get_safe_redirect_url(request)
            return RedirectResponse(url=f"{frontend_url}/reauth/complete?error=reauth_stale")

    identity = id_claims
    if not user_sub and token_data.get("access_token"):
        # Fallback: userinfo endpoint
        client = get_oauth_client()
        if client:
            try:
                user_info = await client.userinfo(token=token_data)
                user_sub = user_info.get("sub") if user_info else None
                identity = dict(user_info) if user_info else None
            except Exception as e:
                logger.debug("Userinfo fallback failed during reauth: %s", e)
    if not user_sub:
        frontend_url = get_safe_redirect_url(request)
        return RedirectResponse(url=f"{frontend_url}/reauth/complete?error=reauth_failed")

    # The login's sign-in rules again: someone taken off the domain or email list can't
    # step up with a session minted before.
    rejection = await sign_in_rejection(session, identity or {})
    if rejection:
        await log_audit(
            session,
            "auth_reauth_rejected",
            result="failure",
            actor_identifier=(identity or {}).get("email") or user_sub,
            details={"reason": rejection},
            client_ip=get_client_ip(request),
        )
        await session.commit()
        frontend_url = get_safe_redirect_url(request)
        return RedirectResponse(url=f"{frontend_url}/reauth/complete?error=reauth_failed")

    if not await mark_reauth_completed(user_sub, challenge, session):
        frontend_url = get_safe_redirect_url(request)
        return RedirectResponse(url=f"{frontend_url}/reauth/complete?error=invalid_challenge")

    reauth_token = create_reauth_token(user_sub, challenge)
    code = await _create_exchange_code(reauth_token, session)
    frontend_url = get_safe_redirect_url(request)
    return RedirectResponse(url=f"{frontend_url}/reauth/complete?code={code}")
