"""Node config ETag / If-None-Match (304 with no audit row) and node_id in the sign response."""
import shutil
import subprocess

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.api import certificates as certificates_api
from backend.api import nodes as nodes_api
from backend.auth.oidc import UserInfo, require_user
from backend.config import settings
from backend.database import get_session
from backend.models import Base, Network, NetworkPermission, Node, User
from backend.models.db import AuditLog

pytestmark = pytest.mark.skipif(shutil.which("nebula-cert") is None, reason="needs nebula-cert on PATH")

OWNER = UserInfo(sub="owner-sub", email="owner@example.com", system_role="user")


@pytest_asyncio.fixture
async def api(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cert_store_path", str(tmp_path / "certs"))
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with sessions() as s:
        user = User(oidc_sub=OWNER.sub, email=OWNER.email, system_role="user")
        network = Network(name="net", subnet_cidr="10.100.0.0/24")
        s.add_all([user, network])
        await s.flush()
        s.add(NetworkPermission(user_id=user.id, network_id=network.id, role="owner", can_manage_nodes=True))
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
    for router in (certificates_api.router, nodes_api.router):
        app.include_router(router)
    app.dependency_overrides[require_user] = lambda: OWNER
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


async def _sign(api, name: str) -> dict:
    body = {"network_id": 1, "name": name, "public_key": _public_key(api.tmp_path, name)}
    r = await api.post("/api/certificates/sign", json=body)
    assert r.status_code == 200, r.text
    return r.json()


async def _downloads(api) -> int:
    async with api.sessions() as s:
        return await s.scalar(
            select(func.count()).select_from(AuditLog).where(AuditLog.action == "node_config_downloaded")
        )


@pytest.mark.asyncio
async def test_sign_returns_node_id(api):
    signed = await _sign(api, "laptop-10-100-0-5")
    async with api.sessions() as s:
        node = await s.scalar(select(Node).where(Node.hostname == "laptop-10-100-0-5"))
    assert signed["node_id"] == node.id
    assert signed["ip_address"] == node.ip_address


@pytest.mark.asyncio
async def test_config_sends_etag_and_304_when_unchanged(api):
    node_id = (await _sign(api, "node-a"))["node_id"]

    first = await api.get(f"/api/nodes/{node_id}/config")
    assert first.status_code == 200
    etag = first.headers["etag"]
    assert etag.startswith('"') and etag.endswith('"')
    assert await _downloads(api) == 1

    again = await api.get(f"/api/nodes/{node_id}/config", headers={"If-None-Match": etag})
    assert again.status_code == 304
    assert again.content == b""
    assert again.headers["etag"] == etag
    # An unchanged poll leaves no audit row.
    assert await _downloads(api) == 1


@pytest.mark.parametrize("form", ["{bare}", 'W/"{bare}"', '"other", "{bare}"', "*"])
@pytest.mark.asyncio
async def test_if_none_match_forms(api, form):
    node_id = (await _sign(api, "node-a"))["node_id"]
    bare = (await api.get(f"/api/nodes/{node_id}/config")).headers["etag"].strip('"')
    r = await api.get(f"/api/nodes/{node_id}/config", headers={"If-None-Match": form.format(bare=bare)})
    assert r.status_code == 304


@pytest.mark.asyncio
async def test_config_change_gives_new_etag(api):
    node_id = (await _sign(api, "node-a"))["node_id"]
    old = (await api.get(f"/api/nodes/{node_id}/config")).headers["etag"]

    # A new peer in the network changes node-a's config (static host map / firewall).
    r = await api.post(
        "/api/certificates/create",
        json={"network_id": 1, "name": "lighthouse", "is_lighthouse": True, "public_endpoint": "203.0.113.1:4242"},
    )
    assert r.status_code == 200, r.text

    r = await api.get(f"/api/nodes/{node_id}/config", headers={"If-None-Match": old})
    assert r.status_code == 200
    assert r.headers["etag"] != old
    assert await _downloads(api) == 2


@pytest.mark.asyncio
async def test_stale_or_missing_etag_gets_full_config(api):
    node_id = (await _sign(api, "node-a"))["node_id"]
    r = await api.get(f"/api/nodes/{node_id}/config", headers={"If-None-Match": '"stale"'})
    assert r.status_code == 200
    assert r.text
