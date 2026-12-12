"""
Register a node that already runs on the network's CA (a lighthouse, relay or server set
up before Nebula Commander managed it) without changing its keypair or IP.
The logic lives in backend/services/infra_registration.py (shared with the approval of
server requests); see its docstring.

Shell access to the server is the authorization here, so the command can sign while
signing_enabled is false, but only with --override-signing-disabled, and only for this
registration: the setting itself is never changed.

Usage (same environment/config as the running app):
  python -m backend.scripts.register_existing_node --network-id 1 --hostname relay-a \\
      --ip 10.0.1.1 --public-key /path/host.pub --relay --public-endpoint 203.0.113.7:4242
Prints one JSON object on success; exits non-zero with nothing committed on failure.
"""
import argparse
import asyncio
import json
import sys
from typing import Optional

from backend.config import settings
from backend.services.cert_store import host_cert_path
from backend.services.infra_registration import (  # noqa: F401 (re-exported for callers/tests)
    RegistrationError,
    register_existing_node,
    registration_lock as _registration_lock,
)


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
                allow_when_signing_disabled=args.override_signing_disabled,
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
