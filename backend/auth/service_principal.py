"""
Service principals: machine clients with short-lived HS256 tokens signed with the JWT secret.
A listed `sub` that breaks any rule below is rejected, never treated as a user. A leaked secret still mints tokens.
"""
import time
from typing import Optional

from jose import JWTError, jwt

from ..config import settings

# Tolerated clock skew between the service and this server.
_CLOCK_SKEW_SECONDS = 60


def is_service_subject(payload: dict) -> bool:
    sub = payload.get("sub")
    return bool(sub) and sub in settings.service_subjects


def service_token_rejection(token: str, payload: dict) -> Optional[str]:
    """Why this already signature-checked token may not act as a service principal,
    or None if it may. Only meaningful for a listed subject."""
    try:
        header = jwt.get_unverified_header(token)
    except JWTError:
        return "bad_header"
    if header.get("kid") or header.get("alg") != "HS256":
        return "not_a_local_token"
    if payload.get("iss") != settings.service_token_issuer:
        return "wrong_issuer"
    if payload.get("system_role") != "system-admin":
        return "not_system_admin"
    iat, exp = payload.get("iat"), payload.get("exp")
    if not isinstance(iat, (int, float)) or not isinstance(exp, (int, float)):
        return "missing_iat_or_exp"
    if exp - iat > settings.service_token_max_ttl_seconds:
        return "lifetime_too_long"
    if iat > time.time() + _CLOCK_SKEW_SECONDS:
        return "issued_in_the_future"
    return None
