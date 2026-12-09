"""
Register a node that already runs on the network's CA (a lighthouse, relay or server set
up before Nebula Commander managed it) without changing its keypair or IP.

The node's existing public key is signed for exactly the IP it already uses: the command
fails instead of picking another IP when that address is taken or outside the subnet
(POST /api/certificates/sign would silently reassign it). The node row gets the
lighthouse/relay flags, public endpoint and listen port in the same transaction, and a
one-time enrollment code is printed. Redeeming that code on the host (POST
/api/device/enroll) gives it a device token for GET /api/device/config, which serves the
CA and certificate inline and points pki.key at the key the host already has.

Shell access to the server is the authorization here, so the command can sign while
signing_enabled is false, but only with --override-signing-disabled, and only in this
process: the running server keeps refusing.

Usage (same environment/config as the running app):
  python -m backend.scripts.register_existing_node --network-id 1 --hostname relay-a \\
      --ip 10.0.1.1 --public-key /path/host.pub --relay --public-endpoint 203.0.113.7:4242
Prints one JSON object on success; exits non-zero with nothing committed on failure.
"""
import argparse
import asyncio
import contextlib
import fcntl
import ipaddress
import json
import secrets
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import settings
from backend.models import AllocatedIP, Certificate, EnrollmentCode, Network, Node
from backend.services.audit import log_audit
from backend.services.cert_manager import CertManager, cert_expires_at
from backend.services.cert_store import host_cert_path, read_cert_store_file
from backend.services.config_generator import normalize_public_endpoint
from backend.utils.names import validate_group_name, validate_node_name
from backend.utils.nebula_cert import cert_info

_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


class RegistrationError(Exception):
    """The node can't be registered as asked; nothing was written."""


@contextlib.contextmanager
def _registration_lock():
    """One registration at a time on this server, from the "hostname unused / cert file
    absent" checks to commit or cleanup. Two concurrent runs for the same hostname could
    otherwise both see no file, and the loser's cleanup would delete the winner's cert."""
    root = Path(settings.cert_store_path)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".register_existing_node.lock", "w", encoding="utf-8") as lock:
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
) -> dict:
    """Sign, create the node and an enrollment code. The caller commits, holding
    _registration_lock() from before this call until after the commit (main() does)."""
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

        code = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(16))
        code_expires_at = datetime.utcnow() + timedelta(hours=code_hours)
        session.add(EnrollmentCode(node_id=node.id, code=code, expires_at=code_expires_at))
        await session.flush()

        fingerprint, _ = cert_info(cert_pem)
        await log_audit(
            session,
            "node_registered_existing",
            resource_type="node",
            resource_id=node.id,
            actor_identifier="cli:register_existing_node",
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


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m backend.scripts.register_existing_node",
        description="Register an existing node with its current public key and IP.",
    )
    p.add_argument("--network-id", type=int, required=True)
    p.add_argument("--hostname", required=True)
    p.add_argument("--ip", required=True, help="The IP the node already uses (no prefix)")
    p.add_argument(
        "--public-key", required=True, help="Path to the node's Nebula public key PEM, or - for stdin"
    )
    p.add_argument("--group")
    p.add_argument("--lighthouse", action="store_true")
    p.add_argument("--relay", action="store_true")
    p.add_argument("--public-endpoint", help="host:port other nodes reach it at")
    p.add_argument("--listen-port", type=int)
    p.add_argument("--duration-days", type=int, help="Capped at the CA's expiry")
    p.add_argument("--code-hours", type=int, default=24, help="Enrollment code lifetime (default 24)")
    p.add_argument(
        "--override-signing-disabled",
        action="store_true",
        help="Sign in this process even though signing_enabled is false",
    )
    return p.parse_args(argv)


async def main(argv: Optional[list[str]] = None) -> int:
    from backend.database import AsyncSessionLocal

    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if not settings.signing_enabled:
        if not args.override_signing_disabled:
            print(
                "Signing is disabled on this server; pass --override-signing-disabled to "
                "register this node anyway.",
                file=sys.stderr,
            )
            return 2
        settings.signing_enabled = True  # this process only
    if args.public_key == "-":
        public_key_pem = sys.stdin.read()
    else:
        with open(args.public_key, encoding="utf-8") as f:
            public_key_pem = f.read()
    if "PUBLIC KEY" not in public_key_pem or "PRIVATE" in public_key_pem:
        print("--public-key must be a Nebula public key PEM", file=sys.stderr)
        return 2

    with _registration_lock():
        return await _register_and_commit(AsyncSessionLocal, args, public_key_pem)


async def _register_and_commit(session_factory, args: argparse.Namespace, public_key_pem: str) -> int:
    result: Optional[dict] = None
    async with session_factory() as session:
        try:
            result = await register_existing_node(
                session,
                network_id=args.network_id,
                hostname=args.hostname,
                public_key_pem=public_key_pem,
                ip=args.ip,
                group=args.group,
                is_lighthouse=args.lighthouse,
                is_relay=args.relay,
                public_endpoint=args.public_endpoint,
                listen_port=args.listen_port,
                duration_days=args.duration_days,
                code_hours=args.code_hours,
            )
            await session.commit()
        except RegistrationError as e:
            await session.rollback()
            print(f"Not registered: {e}", file=sys.stderr)
            return 1
        except BaseException:
            await session.rollback()
            # A failure after signing (e.g. at commit) leaves no node row behind, so the
            # certificate written to the store is orphaned; remove it so a retry works.
            # The hostname was unused when this run started, so the file is this run's.
            if result is not None:
                host_cert_path(args.network_id, result["hostname"]).unlink(missing_ok=True)
            raise
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
