"""
Register a node that already has a keypair (a lighthouse, relay or server set up before
Nebula Commander managed it, or a new server that generated its key itself) without
changing its key or IP.

The node's public key is signed for exactly the IP asked for: registration fails instead
of picking another IP when that address is taken or outside the subnet (POST
/api/certificates/sign would silently reassign it). The node row gets the lighthouse/relay
flags, public endpoint and listen port in the same transaction, and a one-time
enrollment code is returned. Redeeming that code on the host (POST /api/device/enroll)
gives it a device token for GET /api/device/config, which serves the CA and certificate
inline and points pki.key at the key the host already has.

Callers: the register_existing_node CLI (shell access is the authorization) and the
approval of a server request by a system admin (backend/api/server_requests.py). Both
may sign while signing_enabled is false, per call, without touching the setting.
"""
import asyncio
import contextlib
import fcntl
import ipaddress
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from typing import AsyncIterator, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import settings
from ..models import AllocatedIP, Certificate, EnrollmentCode, Network, Node
from .audit import log_audit
from .cert_manager import CertManager, cert_expires_at
from .cert_store import host_cert_path, read_cert_store_file
from .config_generator import normalize_public_endpoint
from ..utils.names import validate_group_name, validate_node_name
from ..utils.nebula_cert import cert_info

_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def new_enrollment_code() -> str:
    return "".join(secrets.choice(_CODE_ALPHABET) for _ in range(16))


class RegistrationError(Exception):
    """The node can't be registered as asked; nothing was written."""


def _lock_path() -> Path:
    root = Path(settings.cert_store_path)
    root.mkdir(parents=True, exist_ok=True)
    return root / ".register_existing_node.lock"



@contextlib.asynccontextmanager
async def async_registration_lock(timeout: float = 30.0) -> AsyncIterator[None]:
    """registration_lock() for the API: the same file lock (shared with the CLI running in
    the same container), taken without blocking the event loop. flock() locks belong to
    the open file, so two requests in this process also exclude each other."""
    with open(_lock_path(), "w", encoding="utf-8") as lock:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if loop.time() > deadline:
                    raise RegistrationError("Another registration is in progress; try again")
                await asyncio.sleep(0.1)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


@contextlib.contextmanager
def registration_lock():
    """One registration at a time on this server, from the "hostname unused / cert file
    absent" checks to commit or cleanup. Two concurrent runs for the same hostname could
    otherwise both see no file, and the loser's cleanup would delete the winner's cert."""
    with open(_lock_path(), "w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


async def register_existing_node(
    session: AsyncSession,
    *,
    network_id: int,
    hostname: str,
    public_key_pem: str,
    ip: str,
    group: Optional[str] = None,
    is_lighthouse: bool = False,
    is_relay: bool = False,
    public_endpoint: Optional[str] = None,
    listen_port: Optional[int] = None,
    duration_days: Optional[int] = None,
    code_hours: int = 24,
    allow_when_signing_disabled: bool = False,
    actor_identifier: str = "cli:register_existing_node",
    actor_user_id: Optional[int] = None,
) -> dict:
    """Sign, create the node and an enrollment code. The caller commits, holding
    registration_lock() (or async_registration_lock()) from before this call until
    after the commit."""
    network = await session.scalar(select(Network).where(Network.id == network_id))
    if network is None:
        raise RegistrationError(f"Network {network_id} not found")
    try:
        hostname = validate_node_name(hostname)
        group = validate_group_name(group)
    except ValueError as e:
        raise RegistrationError(str(e)) from e

    if await session.scalar(
        select(Node.id).where(Node.network_id == network_id, Node.hostname == hostname)
    ) is not None:
        raise RegistrationError(f"A node named {hostname!r} already exists in this network")

    try:
        addr = ipaddress.ip_address(ip)
    except ValueError as e:
        raise RegistrationError(f"Not an IP address: {ip!r}") from e
    net = ipaddress.ip_network(network.subnet_cidr, strict=False)
    if addr not in net or addr in (net.network_address, net.broadcast_address):
        raise RegistrationError(f"{ip} is not a host address in {network.subnet_cidr}")
    if await session.scalar(
        select(AllocatedIP.id).where(
            AllocatedIP.network_id == network_id, AllocatedIP.ip_address == str(addr)
        )
    ) is not None:
        raise RegistrationError(f"{ip} is already allocated (or quarantined) in this network")

    if (is_lighthouse or is_relay) and not public_endpoint:
        raise RegistrationError("A lighthouse or relay needs --public-endpoint")
    endpoint = None
    if public_endpoint:
        try:
            endpoint = normalize_public_endpoint(public_endpoint)
        except ValueError as e:
            raise RegistrationError(str(e)) from e
    if listen_port is not None and not 0 <= listen_port <= 65535:
        raise RegistrationError("--listen-port must be 0-65535")
    if listen_port == 0 and (is_lighthouse or is_relay):
        raise RegistrationError("A lighthouse or relay needs a fixed listen port, not 0")
    if not 1 <= code_hours <= 24 * 7:
        raise RegistrationError("--code-hours must be 1-168")

    # The node already trusts the network's existing CA: never let sign_host create a new
    # one (it would if the configured CA files were missing), or the host would get a
    # certificate its peers reject.
    ca_paths = [network.ca_cert_path, network.ca_key_path]
    if not all(ca_paths):
        # seed_ca.sh writes the encrypted CA files into the store but leaves the network's
        # paths empty (the API adopts them in ensure_ca). Adopt them the same way, without
        # ever generating a CA.
        store = Path(settings.cert_store_path) / str(network_id)
        if (store / "ca.crt").is_file() and (store / "ca.key").is_file():
            network.ca_cert_path, network.ca_key_path = str(store / "ca.crt"), str(store / "ca.key")
            ca_paths = [network.ca_cert_path, network.ca_key_path]
    if not all(ca_paths) or not all(Path(p).is_file() for p in ca_paths):
        raise RegistrationError(
            "The network has no CA on this server yet; seed the existing CA before "
            "registering nodes that already use it"
        )
    try:
        read_cert_store_file(Path(network.ca_key_path))
        cert_info(read_cert_store_file(Path(network.ca_cert_path)))
    except Exception as e:
        raise RegistrationError(f"The network's CA files can't be read: {e}") from e

    groups = [group] if group else []
    cert_manager = CertManager(session)
    cert_file = host_cert_path(network_id, hostname)
    stale_file = cert_file.exists()
    try:
        # Inside the cleanup block: sign_host writes the certificate before its last
        # database step, and a leftover file would make nebula-cert refuse the retry.
        signed_ip, cert_pem = await cert_manager.sign_host(
            network=network,
            name=hostname,
            public_key_pem=public_key_pem,
            groups=groups,
            suggested_ip=str(addr),
            duration_days=duration_days,
            allow_when_signing_disabled=allow_when_signing_disabled,
        )
        if signed_ip != str(addr):
            # Checked above, so only a concurrent allocation gets here; the caller rolls back.
            raise RegistrationError(f"Signed for {signed_ip} instead of {addr}; not registering")

        node = Node(
            network_id=network_id,
            hostname=hostname,
            public_key=public_key_pem,
            ip_address=signed_ip,
            status="active",
            groups=groups,
            is_lighthouse=is_lighthouse,
            is_relay=is_relay,
            public_endpoint=endpoint,
            listen_port=listen_port,
        )
        session.add(node)
        await session.flush()
        alloc = await session.scalar(
            select(AllocatedIP).where(
                AllocatedIP.network_id == network_id, AllocatedIP.ip_address == signed_ip
            )
        )
        if alloc is not None:
            alloc.node_id = node.id

        expires_at = cert_expires_at(cert_pem)
        session.add(Certificate(node_id=node.id, expires_at=expires_at))

        code = new_enrollment_code()
        code_expires_at = datetime.utcnow() + timedelta(hours=code_hours)
        session.add(EnrollmentCode(node_id=node.id, code=code, expires_at=code_expires_at))
        await session.flush()

        fingerprint, _ = cert_info(cert_pem)
        await log_audit(
            session,
            "node_registered_existing",
            resource_type="node",
            resource_id=node.id,
            actor_identifier=actor_identifier,
            actor_user_id=actor_user_id,
            details={
                "ip": signed_ip,
                "is_lighthouse": is_lighthouse,
                "is_relay": is_relay,
                "fingerprint": fingerprint,
            },
        )
    except BaseException:
        # The transaction rolls back; don't leave this attempt's certificate in the store
        # (the hostname has no node, so a file that wasn't there before is ours).
        if not stale_file:
            cert_file.unlink(missing_ok=True)
        raise
    return {
        "node_id": node.id,
        "hostname": hostname,
        "ip": signed_ip,
        "groups": groups,
        "is_lighthouse": is_lighthouse,
        "is_relay": is_relay,
        "public_endpoint": endpoint,
        "listen_port": listen_port,
        "fingerprint": fingerprint,
        "expires_at": expires_at.isoformat() + "Z",
        "enrollment_code": code,
        "enrollment_code_expires_at": code_expires_at.isoformat() + "Z",
    }
