"""
Server requests: a host asks to be registered with its own public key and IP, and a system
admin approves it in the UI. Nothing is signed until then.

Public (no credentials; rate limited, see backend/middleware/rate_limit.py):
  POST /api/server-requests/register        -> request id, poll secret, approval URL
  POST /api/server-requests/status/{id}     -> pending | rejected | expired | approved (+ code)
System admins:
  GET  /api/server-requests[/{id}]
  POST /api/server-requests/{id}/approve    -> registers the node (infra_registration)
  POST /api/server-requests/{id}/reject

Why an admin's click and not a credential: anyone could have minted a cert for any IP while
the CA key was exposed, and a shared token would live next to the script in git. The poll
secret only lets the requester read its own request (and, once approved, the one-time
enrollment code); the admin compares the key fingerprint the host printed before approving.
"""
import base64
import hashlib
import hmac
import ipaddress
import re
import secrets
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth.oidc import UserInfo
from ..auth.permissions import require_system_admin
from ..config import settings
from ..database import get_session
from ..models import AllocatedIP, Certificate, EnrollmentCode, Network, Node, ServerRequest, User
from ..services.audit import get_client_ip, log_audit
from ..services.cert_store import host_cert_path
from ..services.infra_registration import (
    RegistrationError,
    async_registration_lock,
    new_enrollment_code,
    register_existing_node,
)
from ..utils.names import validate_node_name

router = APIRouter(prefix="/api/server-requests", tags=["server-requests"])

CODE_HOURS = 24  # enrollment code lifetime after approval

# The whole input is one block, with the same label on both lines (\1).
_PEM_RE = re.compile(
    r"-----BEGIN NEBULA ((?:X25519 )?)PUBLIC KEY-----\n([A-Za-z0-9+/=\n]+?)\n-----END NEBULA \1PUBLIC KEY-----"
)


def _require_enabled() -> None:
    if not settings.server_requests_enabled:
        raise HTTPException(status_code=404, detail="Not found")


def _server_cidr() -> ipaddress.IPv4Network | ipaddress.IPv6Network:
    try:
        return ipaddress.ip_network(settings.server_requests_cidr or "", strict=False)
    except ValueError as e:
        raise HTTPException(status_code=503, detail="Server requests are not configured") from e


def _key_fingerprint(public_key_pem: str) -> str:
    """sha256 (hex) of the raw 32-byte key: the same value the host prints, whatever the
    PEM's line breaks. Raises ValueError for anything but one Nebula X25519 public key."""
    if "PRIVATE" in public_key_pem:
        raise ValueError("Send the public key, never the private one")
    m = _PEM_RE.fullmatch(_clean_pem(public_key_pem))
    if m is None:
        raise ValueError("public_key must be one Nebula X25519 public key PEM")
    try:
        raw = base64.b64decode("".join(m.group(2).split()), validate=True)
    except ValueError as e:
        raise ValueError("public_key is not valid base64") from e
    if len(raw) != 32:
        raise ValueError("public_key must hold a 32-byte X25519 key")
    return hashlib.sha256(raw).hexdigest()


def _clean_pem(public_key_pem: Optional[str]) -> str:
    """The PEM as stored and signed: the exact text the fingerprint was computed from."""
    return (public_key_pem or "").replace("\r\n", "\n").strip()


def _secret_hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def _status(req: ServerRequest, now: Optional[datetime] = None) -> str:
    if req.status == "pending" and (now or datetime.utcnow()) > req.expires_at:
        return "expired"
    return req.status


def _approval_url(req_id: int) -> str:
    path = f"/server-requests/{req_id}"
    return f"{settings.public_url.rstrip('/')}{path}" if settings.public_url else path


async def _network(session: AsyncSession) -> Network:
    network = (
        await session.get(Network, settings.server_requests_network_id)
        if settings.server_requests_network_id
        else None
    )
    if network is None:
        raise HTTPException(status_code=503, detail="Server requests are not configured")
    return network


async def _validate(
    session: AsyncSession,
    network: Network,
    *,
    hostname: str,
    ip: str,
    listen_port: int,
    exclude_request_id: Optional[int] = None,
) -> tuple[str, str]:
    """Checks a request must pass when created and again when approved. Returns the
    normalized (hostname, ip); raises 400/409 with a message the script prints."""
    try:
        hostname = validate_node_name(hostname)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    try:
        addr = ipaddress.ip_address((ip or "").strip())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Not an IP address: {ip!r}") from e
    cidr = _server_cidr()
    subnet = ipaddress.ip_network(network.subnet_cidr, strict=False)
    if (
        addr not in cidr
        or addr not in subnet
        or addr in (cidr.network_address, cidr.broadcast_address)
    ):
        raise HTTPException(status_code=400, detail=f"{addr} is not a host address in {cidr}")
    if not 1 <= listen_port <= 65535:
        raise HTTPException(status_code=400, detail="listen_port must be 1-65535")

    if await session.scalar(
        select(Node.id).where(Node.network_id == network.id, Node.hostname == hostname)
    ) is not None:
        raise HTTPException(status_code=409, detail=f"A node named {hostname!r} already exists")
    if await session.scalar(
        select(AllocatedIP.id).where(
            AllocatedIP.network_id == network.id, AllocatedIP.ip_address == str(addr)
        )
    ) is not None:
        raise HTTPException(status_code=409, detail=f"{addr} is already taken in Nebula Commander")
    q = select(ServerRequest).where(
        ServerRequest.network_id == network.id,
        ServerRequest.status == "pending",
        ServerRequest.expires_at > datetime.utcnow(),
        (ServerRequest.hostname == hostname) | (ServerRequest.ip_address == str(addr)),
    )
    if exclude_request_id is not None:
        q = q.where(ServerRequest.id != exclude_request_id)
    other = await session.scalar(q.limit(1))
    if other is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Request {other.id} for this name or IP is already pending: approve or reject it in Nebula Commander",
        )
    return hostname, str(addr)


# --- Public ---------------------------------------------------------------------------


class RegisterRequest(BaseModel):
    hostname: str
    ip: str
    listen_port: int
    public_key: str


class RegisterResponse(BaseModel):
    id: int
    secret: str
    approval_url: str
    hostname: str
    ip: str
    listen_port: int
    fingerprint: str
    expires_at: datetime


@router.post("/register", response_model=RegisterResponse, status_code=201)
async def register(
    request: Request,
    body: RegisterRequest,
    session: AsyncSession = Depends(get_session),
):
    """Create a pending request. Signs nothing."""
    _require_enabled()
    network = await _network(session)
    try:
        fingerprint = _key_fingerprint(body.public_key)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    secret = secrets.token_urlsafe(32)
    client_ip = get_client_ip(request)
    # Checks, count and insert in one critical section (shared with approve/reject), so two
    # requests for the same IP can't both pass, nor overshoot the pending cap.
    try:
        async with async_registration_lock():
            hostname, ip = await _validate(
                session, network, hostname=body.hostname, ip=body.ip, listen_port=body.listen_port
            )
            pending = await session.scalar(
                select(func.count(ServerRequest.id)).where(
                    ServerRequest.status == "pending", ServerRequest.expires_at > datetime.utcnow()
                )
            )
            if (pending or 0) >= settings.server_requests_max_pending:
                raise HTTPException(status_code=429, detail="Too many pending server requests; try again later")
            req = ServerRequest(
                network_id=network.id,
                hostname=hostname,
                ip_address=ip,
                listen_port=body.listen_port,
                public_key=_clean_pem(body.public_key) + "\n",
                fingerprint=fingerprint,
                source_ip=client_ip,
                secret_hash=_secret_hash(secret),
                status="pending",
                expires_at=datetime.utcnow() + timedelta(hours=settings.server_requests_ttl_hours),
            )
            session.add(req)
            await session.flush()
            await log_audit(
                session,
                "server_request_created",
                resource_type="server_request",
                resource_id=req.id,
                actor_identifier="server-request",
                details={"hostname": hostname, "ip": ip, "listen_port": body.listen_port, "fingerprint": fingerprint},
                client_ip=client_ip,
            )
            await session.commit()
    except RegistrationError as e:  # the lock timed out
        raise HTTPException(status_code=503, detail=str(e)) from e
    return RegisterResponse(
        id=req.id,
        secret=secret,
        approval_url=_approval_url(req.id),
        hostname=hostname,
        ip=ip,
        listen_port=req.listen_port,
        fingerprint=fingerprint,
        expires_at=req.expires_at,
    )


class StatusRequest(BaseModel):
    secret: str


class StatusResponse(BaseModel):
    id: int
    status: str  # pending | rejected | expired | approved
    hostname: str
    ip: str
    node_id: Optional[int] = None
    # Only while approved and the code is unused and unexpired.
    enrollment_code: Optional[str] = None
    enrollment_code_expires_at: Optional[datetime] = None


@router.post("/status/{request_id}", response_model=StatusResponse)
async def request_status(
    request_id: int,
    body: StatusRequest,
    session: AsyncSession = Depends(get_session),
):
    """The requester's view of its request, proven by the poll secret."""
    _require_enabled()
    req = await session.get(ServerRequest, request_id)
    # Same answer for an unknown id and a wrong secret.
    if req is None or not hmac.compare_digest(req.secret_hash, _secret_hash(body.secret or "")):
        raise HTTPException(status_code=404, detail="Unknown request or wrong secret")
    out = StatusResponse(
        id=req.id, status=_status(req), hostname=req.hostname, ip=req.ip_address, node_id=req.node_id
    )
    if out.status == "approved" and req.node_id is not None:
        code = await _request_code(session, req)
        if code is not None:
            out.enrollment_code = code.code
            out.enrollment_code_expires_at = code.expires_at
    return out


def _code_usable(code: Optional[EnrollmentCode], node_id: Optional[int], now: datetime) -> bool:
    return code is not None and code.node_id == node_id and code.used_at is None and code.expires_at > now


async def _request_code(session: AsyncSession, req: ServerRequest) -> Optional[EnrollmentCode]:
    """The approval's enrollment code while it's usable and the node untouched.

    If it's used or expired while the node is exactly as the approval left it, a new one is
    issued and bound to this request (the enroll answer got lost, or the host came back
    after 24 h); enrolling again bumps the device token version, so a lost token dies. "As
    the approval left it": never fetched its config nor sent a heartbeat, not revoked, no
    certificate retired (revoke / re-enroll / delete), and no code issued by anyone else.
    """
    now = datetime.utcnow()
    # Even an unused code is withheld once an admin acted on the node (revoked it, retired
    # its cert, issued another code).
    if not await _untouched_since_approval(session, req):
        return None
    code = await session.get(EnrollmentCode, req.enrollment_code_id) if req.enrollment_code_id else None
    if _code_usable(code, req.node_id, now):
        return code
    try:
        # One re-issue at a time: two polls racing must not both mint a code.
        async with async_registration_lock():
            await session.refresh(req)
            code = await session.get(EnrollmentCode, req.enrollment_code_id) if req.enrollment_code_id else None
            if code is not None:
                await session.refresh(code)
            if _code_usable(code, req.node_id, now):
                return code
            if not await _untouched_since_approval(session, req):
                return None
            bound_before = req.enrollment_code_id
            code = EnrollmentCode(
                node_id=req.node_id,
                code=new_enrollment_code(),
                expires_at=now + timedelta(hours=CODE_HOURS),
            )
            session.add(code)
            await session.flush()
            # Holding SQLite's write lock now, re-check against the previous binding (ignoring the
            # new code): a revoke or operator code committed meanwhile ends the request's access.
            if not await _untouched_since_approval(session, req, bound_id=bound_before, ignore_id=code.id):
                await session.rollback()
                return None
            req.enrollment_code_id = code.id
            await log_audit(
                session,
                "server_request_code_reissued",
                resource_type="server_request",
                resource_id=req.id,
                actor_identifier="server-request",
                details={"node_id": req.node_id},
            )
            await session.commit()
            return code
    except RegistrationError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


async def _untouched_since_approval(
    session: AsyncSession,
    req: ServerRequest,
    *,
    bound_id: Optional[int] = None,
    ignore_id: Optional[int] = None,
) -> bool:
    node = await session.get(Node, req.node_id)
    if node is None:
        return False
    await session.refresh(node)
    if node.status == "revoked" or node.first_polled_at is not None or node.last_seen is not None:
        return False
    retired = await session.scalar(
        select(func.count(Certificate.id)).where(
            Certificate.node_id == node.id, Certificate.revoked_at.is_not(None)
        )
    )
    if retired:
        return False
    newest = select(func.max(EnrollmentCode.id)).where(EnrollmentCode.node_id == node.id)
    if ignore_id is not None:
        newest = newest.where(EnrollmentCode.id != ignore_id)
    return await session.scalar(newest) == (bound_id if ignore_id is not None else req.enrollment_code_id)


# --- System admins --------------------------------------------------------------------


class ServerRequestResponse(BaseModel):
    id: int
    status: str
    hostname: str
    ip: str
    listen_port: int
    fingerprint: str
    source_ip: Optional[str]
    created_at: datetime
    expires_at: datetime
    decided_at: Optional[datetime]
    decided_by: Optional[str]
    node_id: Optional[int]
    # The group an approval signs into (setting server_requests_group), shown in the dialog.
    group: str


def _out(req: ServerRequest) -> ServerRequestResponse:
    return ServerRequestResponse(
        id=req.id,
        status=_status(req),
        hostname=req.hostname,
        ip=req.ip_address,
        listen_port=req.listen_port,
        fingerprint=req.fingerprint,
        source_ip=req.source_ip,
        created_at=req.created_at,
        expires_at=req.expires_at,
        decided_at=req.decided_at,
        decided_by=req.decided_by,
        node_id=req.node_id,
        group=settings.server_requests_group,
    )


@router.get("", response_model=list[ServerRequestResponse])
async def list_requests(
    _admin: UserInfo = Depends(require_system_admin),
    session: AsyncSession = Depends(get_session),
):
    """The latest 100 requests, newest first (the page shows pending ones on top)."""
    _require_enabled()
    rows = (
        await session.scalars(select(ServerRequest).order_by(ServerRequest.id.desc()).limit(100))
    ).all()
    return [_out(r) for r in rows]


@router.get("/{request_id}", response_model=ServerRequestResponse)
async def get_request(
    request_id: int,
    _admin: UserInfo = Depends(require_system_admin),
    session: AsyncSession = Depends(get_session),
):
    _require_enabled()
    req = await session.get(ServerRequest, request_id)
    if req is None:
        raise HTTPException(status_code=404, detail="Server request not found")
    return _out(req)


async def _actor(session: AsyncSession, admin: UserInfo) -> tuple[Optional[int], str]:
    user_id = await session.scalar(select(User.id).where(User.oidc_sub == admin.sub))
    return user_id, admin.email or admin.sub


async def _pending_or_409(session: AsyncSession, request_id: int) -> ServerRequest:
    req = await session.get(ServerRequest, request_id)
    if req is None:
        raise HTTPException(status_code=404, detail="Server request not found")
    state = _status(req)
    if state != "pending":
        raise HTTPException(status_code=409, detail=f"This request is {state}")
    return req


@router.post("/{request_id}/approve", response_model=ServerRequestResponse)
async def approve(
    request: Request,
    request_id: int,
    admin: UserInfo = Depends(require_system_admin),
    session: AsyncSession = Depends(get_session),
):
    """Register the node with the requested key, IP and port (strict IP, the configured
    group, duration capped at the CA). Works while signing_enabled is false."""
    _require_enabled()
    actor_user_id, actor = await _actor(session, admin)
    try:
        async with async_registration_lock():
            req = await _pending_or_409(session, request_id)
            network = await _network(session)
            if network.id != req.network_id:
                raise HTTPException(status_code=409, detail="The request belongs to another network")
            await _validate(
                session, network, hostname=req.hostname, ip=req.ip_address,
                listen_port=req.listen_port, exclude_request_id=req.id,
            )
            # Plain values: a rollback expires the ORM objects.
            network_id, hostname = network.id, req.hostname
            result: Optional[dict] = None
            try:
                result = await register_existing_node(
                    session,
                    network_id=network.id,
                    hostname=req.hostname,
                    public_key_pem=req.public_key,
                    ip=req.ip_address,
                    group=settings.server_requests_group,
                    listen_port=req.listen_port,
                    allow_when_signing_disabled=True,
                    actor_identifier=actor,
                    actor_user_id=actor_user_id,
                    code_hours=CODE_HOURS,
                )
                req.status = "approved"
                req.decided_at = datetime.utcnow()
                req.decided_by = actor
                req.node_id = result["node_id"]
                req.enrollment_code_id = await session.scalar(
                    select(EnrollmentCode.id).where(EnrollmentCode.node_id == result["node_id"])
                )
                await log_audit(
                    session,
                    "server_request_approved",
                    resource_type="server_request",
                    resource_id=req.id,
                    actor_user_id=actor_user_id,
                    actor_identifier=actor,
                    details={
                        "hostname": req.hostname,
                        "ip": req.ip_address,
                        "node_id": result["node_id"],
                        "fingerprint": req.fingerprint,
                    },
                    client_ip=get_client_ip(request),
                )
                await session.commit()
            except BaseException:
                await session.rollback()
                # The hostname had no node when this started, so a cert written for it is
                # this attempt's (same cleanup as the CLI).
                if result is not None:
                    host_cert_path(network_id, hostname).unlink(missing_ok=True)
                raise
    except RegistrationError as e:
        raise HTTPException(status_code=409, detail=f"Not registered: {e}") from e
    return _out(req)


@router.post("/{request_id}/reject", response_model=ServerRequestResponse)
async def reject(
    request: Request,
    request_id: int,
    admin: UserInfo = Depends(require_system_admin),
    session: AsyncSession = Depends(get_session),
):
    _require_enabled()
    actor_user_id, actor = await _actor(session, admin)
    try:
        # Same lock as approve: one decision per request.
        async with async_registration_lock():
            req = await _pending_or_409(session, request_id)
            req.status = "rejected"
            req.decided_at = datetime.utcnow()
            req.decided_by = actor
            await log_audit(
                session,
                "server_request_rejected",
                resource_type="server_request",
                resource_id=req.id,
                actor_user_id=actor_user_id,
                actor_identifier=actor,
                details={"hostname": req.hostname, "ip": req.ip_address, "fingerprint": req.fingerprint},
                client_ip=get_client_ip(request),
            )
            await session.commit()
    except RegistrationError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return _out(req)
