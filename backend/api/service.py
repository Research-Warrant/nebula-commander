"""
Service API (/api/service/*): the only routes a service principal may call (sign, lookup, config, delete).
Service tokens get 401 on every other route, and user tokens get 401 here.
"""
import logging
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth.oidc import UserInfo, decode_token, security
from ..auth.service_principal import is_service_subject, service_token_rejection
from ..database import get_session
from ..models import Node
from .certificates import SignRequest, SignResponse, sign_certificate
from .nodes import node_config_response, remove_node

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/service", tags=["service"])


def require_service_principal(
    credentials: Annotated[Optional[HTTPAuthorizationCredentials], Depends(security)] = None,
) -> UserInfo:
    """Dependency: a valid service token, as a system-admin UserInfo; 401 otherwise."""
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not credentials or not credentials.credentials:
        raise unauthorized
    payload = decode_token(credentials.credentials)
    if not payload or not is_service_subject(payload):
        raise unauthorized
    reason = service_token_rejection(credentials.credentials, payload)
    if reason:
        logger.warning("Rejected service token for %s: %s", payload.get("sub"), reason)
        raise unauthorized
    return UserInfo(sub=payload["sub"], role="system-admin", system_role="system-admin", stored_role="user")


async def _node(session: AsyncSession, node_id: int) -> Node:
    node = await session.scalar(select(Node).where(Node.id == node_id))
    if not node:
        raise HTTPException(status_code=404, detail="Node not found")
    return node


@router.post("/certificates/sign", response_model=SignResponse)
async def service_sign_certificate(
    body: SignRequest,
    request: Request,
    service: UserInfo = Depends(require_service_principal),
    session: AsyncSession = Depends(get_session),
):
    """Same as POST /api/certificates/sign, for a service principal."""
    return await sign_certificate(body, request, service, session)


class ServiceNode(BaseModel):
    id: int
    hostname: str
    ip_address: Optional[str] = None
    public_key: Optional[str] = None  # So the broker can tell its own sign from another node


@router.get("/nodes", response_model=list[ServiceNode])
async def service_find_nodes(
    network_id: int = Query(...),
    hostname: str = Query(..., min_length=1, max_length=63),
    service: UserInfo = Depends(require_service_principal),
    session: AsyncSession = Depends(get_session),
):
    """Nodes with this hostname in this network (normally zero or one)."""
    rows = await session.execute(
        select(Node).where(Node.network_id == network_id, Node.hostname == hostname).order_by(Node.id)
    )
    return [
        ServiceNode(id=n.id, hostname=n.hostname, ip_address=n.ip_address, public_key=n.public_key)
        for n in rows.scalars()
    ]


@router.get("/nodes/{node_id}/config")
async def service_node_config(
    node_id: int,
    request: Request,
    service: UserInfo = Depends(require_service_principal),
    session: AsyncSession = Depends(get_session),
):
    """Any node's YAML config, with ETag / If-None-Match."""
    return await node_config_response(session, request, await _node(session, node_id), service)


class ServiceNodeDeleteRequest(BaseModel):
    confirmation: str  # Must match node hostname


@router.delete("/nodes/{node_id}", status_code=status.HTTP_204_NO_CONTENT)
async def service_delete_node(
    node_id: int,
    body: ServiceNodeDeleteRequest,
    request: Request,
    service: UserInfo = Depends(require_service_principal),
    session: AsyncSession = Depends(get_session),
):
    """Delete a node (blocklist its cert, quarantine its IP) without interactive reauth:
    a service has no login to step up. The hostname must still be confirmed."""
    await remove_node(session, request, await _node(session, node_id), service, body.confirmation)
