"""
OIDC authentication middleware. Validates JWT from OIDC provider (Authelia, Authentik, etc.)
or from our own JWT secret. When oidc_issuer_url is set, JWTs are validated using the
provider's JWKS; otherwise the configured JWT secret is used.
Also: device tokens (JWT with sub=device, node_id, ver) for dnclient-style enrollment.
"""
import logging
from datetime import datetime, timedelta
from typing import Annotated, Optional

import httpx
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwk, jwt
from pydantic import BaseModel

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import settings
from .device_throttle import rejected_device_tokens
from ..database import get_session
from ..models.db import Invitation, LegacyDeviceKey, NetworkPermission, Node, User
from ..services.encryption import decrypt_to_str
from .service_principal import is_service_subject

logger = logging.getLogger(__name__)

security = HTTPBearer(auto_error=False)

# Cache for JWKS (issuer URL -> {"keys": [...]})
_jwks_cache: dict[str, dict] = {}
_jwks_cache_issuer: Optional[str] = None


def _fetch_jwks(issuer_url: str) -> dict:
    """Fetch JWKS from OIDC issuer. Caches result per issuer.

    Resolves jwks_uri via OIDC discovery when available, falling back to the
    conventional /.well-known/jwks.json path (matches Keycloak) if discovery
    fails.
    """
    global _jwks_cache_issuer, _jwks_cache
    base = issuer_url.rstrip("/")
    if _jwks_cache_issuer != base:
        jwks_url = f"{base}/.well-known/jwks.json"
        try:
            with httpx.Client(timeout=10.0) as client:
                try:
                    discovery = client.get(f"{base}/.well-known/openid-configuration")
                    discovery.raise_for_status()
                    jwks_url = discovery.json().get("jwks_uri", jwks_url)
                except Exception as e:
                    logger.debug("OIDC discovery failed for %s, falling back to conventional JWKS path: %s", base, e)
                r = client.get(jwks_url)
                r.raise_for_status()
                _jwks_cache = r.json()
                _jwks_cache_issuer = base
        except Exception as e:
            logger.warning("Failed to fetch JWKS for issuer %s: %s", base, e)
            _jwks_cache = {}
    return _jwks_cache


def _get_signing_key_from_jwks(token: str, issuer_url: str) -> Optional[dict]:
    """Get the signing key for the token from JWKS."""
    try:
        unverified = jwt.get_unverified_header(token)
        kid = unverified.get("kid")
        if not kid:
            return None
        jwks = _fetch_jwks(issuer_url)
        for key in jwks.get("keys", []):
            if key.get("kid") == kid:
                return key
        return None
    except Exception:
        return None


def is_true_claim(value) -> bool:
    return value is True or str(value).lower() == "true"


def email_allowed(email: Optional[str]) -> bool:
    """Whether this email passes the sign-in email list (always, when there is none)."""
    allowed = settings.effective_allowed_emails()
    return not allowed or bool(email and email.strip().lower() in allowed)


def identity_rejection(claims: dict) -> Optional[str]:
    """Why these IdP claims may not sign in, or None if they may: oidc_allowed_domains,
    then the email list (settings.effective_allowed_emails).

    Google sets `hd` only for Workspace accounts, so a personal Gmail address never
    passes; the email suffix alone is not trusted."""
    domains = settings.oidc_allowed_domains
    emails = settings.effective_allowed_emails()
    if not domains and not emails:
        return None
    if not is_true_claim(claims.get("email_verified")):
        return "email_unverified"
    if domains:
        hd = claims.get("hd")
        if not hd:
            return "missing_hd"
        if str(hd).lower() not in domains:
            return "domain_not_allowed"
    if not email_allowed(claims.get("email")):
        return "email_not_allowed"
    return None


async def invited(session: AsyncSession, email: Optional[str]) -> bool:
    """A pending, unexpired invitation for this email, or a network membership (what
    accepting one creates)."""
    if not email:
        return False
    email = email.strip().lower()
    pending = select(Invitation.id).where(
        func.lower(Invitation.email) == email,
        Invitation.status == "pending",
        Invitation.expires_at > datetime.utcnow(),
    )
    member = select(NetworkPermission.id).join(User, NetworkPermission.user_id == User.id).where(
        func.lower(User.email) == email
    )
    return (await session.scalar(pending.limit(1))) is not None or (
        await session.scalar(member.limit(1))
    ) is not None


async def sign_in_rejection(session: AsyncSession, claims: dict) -> Optional[str]:
    """identity_rejection, where an invitation (see invited) stands in for the email list
    for an account in oidc_allowed_domains. Without a domain list it never does: an
    invitation must not admit an outside account."""
    reason = identity_rejection(claims)
    if reason == "email_not_allowed" and settings.oidc_allowed_domains and await invited(session, claims.get("email")):
        return None
    return reason


def resolve_system_role(email: Optional[str], email_verified, claim_role: str, db_role: Optional[str]) -> str:
    """system-admin from the provider's role claim, a verified email in oidc_admin_emails,
    or (with oidc_admin_from_db) the role an admin set on the Users page; otherwise the
    default role (settings.effective_default_system_role)."""
    if claim_role == "system-admin":
        return "system-admin"
    if settings.oidc_admin_from_db and db_role == "system-admin":
        return "system-admin"
    if email and is_true_claim(email_verified) and email.strip().lower() in settings.oidc_admin_emails:
        return "system-admin"
    return settings.effective_default_system_role()


async def effective_role_for_row(session: AsyncSession, email: Optional[str], db_role: Optional[str]) -> str:
    """The role a stored user gets on sign-in, for the Users page: "no-access" when the
    email list keeps them out and no invitation lets them in (sign_in_rejection). Stored
    emails come from a verified login that passed oidc_allowed_domains; the provider's
    role claim isn't stored, so an admin by claim alone shows as the default role."""
    if not settings.oidc_issuer_url:
        return db_role or "user"
    if not email_allowed(email) and not (settings.oidc_allowed_domains and await invited(session, email)):
        return "no-access"
    return resolve_system_role(email, True, "user", db_role)


def decode_token(token: str) -> Optional[dict]:
    """Decode and validate JWT. Uses OIDC JWKS if issuer is set, else JWT secret."""
    try:
        if settings.oidc_issuer_url:
            # Try OIDC JWKS validation first (for tokens from the configured OIDC provider)
            key_data = _get_signing_key_from_jwks(token, settings.oidc_issuer_url)
            if key_data:
                key = jwk.construct(key_data)
                payload = jwt.decode(
                    token,
                    key,
                    algorithms=["RS256", "RS384", "RS512"],
                    audience=settings.oidc_client_id,
                    options={"verify_aud": bool(settings.oidc_client_id)},
                )
                return payload
            # If JWKS validation fails (no kid or key not found), fall back to local JWT secret
            # This allows our own JWTs (created in /callback) to work alongside OIDC
        
        # Validate using local JWT secret
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )
        return payload
    except JWTError:
        return None


class UserInfo(BaseModel):
    """User info from OIDC token."""

    sub: str
    email: Optional[str] = None
    role: str = "user"  # Legacy field
    system_role: str = "user"  # system-admin or user; network ownership is per-network in backend
    # Role to store when an endpoint creates this user's row. With OIDC it is always
    # "user": the DB role is reserved for promotions from the Users page, so an admin
    # from oidc_admin_emails or a provider claim is never persisted.
    stored_role: str = "user"


async def _user_payload(credentials: Optional[HTTPAuthorizationCredentials], session: AsyncSession) -> Optional[dict]:
    """A decoded token that may stand for a user: not a device token (sub=device), not a
    step-up reauth token."""
    if not credentials or not credentials.credentials:
        return None
    payload = decode_token(credentials.credentials)
    if not payload or not payload.get("sub") or payload.get("reauth") or payload.get("sub") == "device":
        return None
    if is_service_subject(payload):
        # Service principals only use /api/service/* (backend/api/service.py).
        return None
    if settings.oidc_issuer_url:
        # Raw IdP tokens skip /api/auth/callback, and sessions minted before the
        # allowlist was turned on carry no `hd`: check every user token here. Per request,
        # so a revoked invitation or removed membership applies before the JWT expires.
        reason = await sign_in_rejection(session, payload)
        if reason:
            logger.warning("Rejected token for %s: %s", payload.get("email") or payload.get("sub"), reason)
            return None
    return payload


def _user_info(payload: dict) -> UserInfo:
    return UserInfo(
        sub=payload["sub"],
        email=payload.get("email"),
        role=payload.get("role", "user"),
        system_role=payload.get("system_role", payload.get("role", "user")),
        stored_role=payload.get("system_role", payload.get("role", "user")),
    )


async def get_current_user_optional(
    credentials: Annotated[
        Optional[HTTPAuthorizationCredentials], Depends(security)
    ] = None,
    session: AsyncSession = Depends(get_session),
) -> Optional[UserInfo]:
    """
    Dependency: optional current user from Bearer token.
    Returns None if no token or invalid token, and for a login that still owes its
    second factor (backend/auth/mfa.py): a pending token, or one without "mfa": "ok"
    when 2FA is required or the user has turned it on.
    """
    from . import mfa

    payload = await _user_payload(credentials, session)
    if payload is None:
        return None
    state = payload.get("mfa") or "none"
    if state in mfa.PENDING_STATES:
        return None
    if state != "ok" and (settings.require_mfa or await mfa.enabled_for_sub(session, payload["sub"])):
        return None
    user = _user_info(payload)
    if settings.oidc_issuer_url:
        user.system_role = user.role = await _current_system_role(session, payload)
        user.stored_role = "user"
    return user


async def _current_system_role(session: AsyncSession, payload: dict) -> str:
    """Per request, so list removals and UI demotions apply before the JWT expires.
    `idp_role` is the provider-claim role minted at login (older tokens: system_role)."""
    db_role = (
        await session.execute(select(User.system_role).where(User.oidc_sub == payload["sub"]))
    ).scalar_one_or_none()
    claim_role = payload.get("idp_role", payload.get("system_role", payload.get("role", "user")))
    return resolve_system_role(payload.get("email"), payload.get("email_verified"), claim_role, db_role)


async def get_login_in_progress(
    credentials: Annotated[
        Optional[HTTPAuthorizationCredentials], Depends(security)
    ] = None,
    session: AsyncSession = Depends(get_session),
) -> tuple[UserInfo, str, dict]:
    """Dependency for /api/auth/2fa/*: any user token, pending ones included. Returns
    (user, mfa state, claims); the endpoints decide what each state may do."""
    payload = await _user_payload(credentials, session)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _user_info(payload), payload.get("mfa") or "none", payload


async def require_user(
    user: Annotated[Optional[UserInfo], Depends(get_current_user_optional)] = None,
) -> UserInfo:
    """Dependency: require authenticated user. Raises 401 if not logged in."""
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


# --- Device token (for dnclient-style enrollment) ---

def create_device_token(node_id: int, version: int) -> str:
    """Create a long-lived JWT for a device (node).

    Payload: sub=device, node_id=N, ver=version
    """
    exp = datetime.utcnow() + timedelta(days=settings.device_token_expiration_days)
    payload = {"sub": "device", "node_id": node_id, "ver": version, "exp": exp}
    return jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )


def decode_device_token(token: str, secret: Optional[str] = None) -> Optional[tuple[int, int]]:
    """Decode device JWT; return (node_id, version) or None.

    `secret` defaults to the current JWT secret; require_device_token also tries
    signing keys brought in by an instance import (LegacyDeviceKey)."""
    try:
        payload = jwt.decode(
            token,
            secret or settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )
        if payload.get("sub") != "device":
            return None
        node_id = payload.get("node_id")
        if node_id is None:
            return None
        # Tokens issued before versioning did not include \"ver\"; treat them as version 1.
        version = payload.get("ver", 1)
        return int(node_id), int(version)
    except JWTError:
        return None


async def require_device_token(
    credentials: Annotated[
        Optional[HTTPAuthorizationCredentials], Depends(security)
    ] = None,
    session: AsyncSession = Depends(get_session),
) -> int:
    """Dependency: require device Bearer token; return node_id. Raises 401 if invalid.

    In addition to validating the JWT, this enforces per-node token versioning so that
    older tokens are invalidated when a new token is issued for the node.
    """
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid device token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = credentials.credentials
    # A device that keeps retrying a token we already rejected (ncclient before v0.7.0
    # did, with no delay) gets 429 instead, without a database lookup.
    retry_after = rejected_device_tokens.retry_after(token)
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Device token was rejected; enroll this device again",
            headers={"Retry-After": str(retry_after)},
        )
    decoded = decode_device_token(credentials.credentials)
    if decoded is None:
        # Devices enrolled on an instance this one was imported from still carry tokens
        # signed with that instance's secret.
        legacy_keys = (await session.execute(select(LegacyDeviceKey.key))).scalars().all()
        for stored in legacy_keys:
            decoded = decode_device_token(credentials.credentials, secret=decrypt_to_str(stored))
            if decoded is not None:
                break
    if decoded is None:
        rejected_device_tokens.record_rejection(token)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired device token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    node_id, token_version = decoded

    # Enforce that the token version matches the current version stored on the node.
    result = await session.execute(select(Node).where(Node.id == node_id))
    node = result.scalar_one_or_none()
    if not node or (node.device_token_version or 1) != token_version:
        rejected_device_tokens.record_rejection(token)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired device token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return node_id
