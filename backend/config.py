"""
Application configuration for Nebula Commander
"""
import os
from typing import Literal, Optional
from urllib.parse import urlparse

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings


def _parse_cors_origins(v: str | list[str]) -> list[str]:
    """Parse CORS_ORIGINS from env: '*' or comma-separated list."""
    if isinstance(v, list):
        return v
    s = (v or "").strip()
    if not s or s == "*":
        return ["*"]
    return [x.strip() for x in s.split(",") if x.strip()]


class Settings(BaseSettings):
    """Application settings"""

    # Application
    app_name: str = "Nebula Commander"
    debug: bool = False

    # Check GitHub for a newer release (used by the About screen's update
    # notification). Set to False for air-gapped/privacy-conscious deployments
    # that don't want any outbound calls to github.com.
    update_check_enabled: bool = True

    # Server
    host: str = "0.0.0.0"  # nosec B104 - containerized service, Docker handles network isolation
    port: int = 8081

    # Database (SQLite by default). Use four slashes for absolute path so DB is at /var/lib/... not CWD/var/lib/...
    database_url: str = "sqlite+aiosqlite:////var/lib/nebula-commander/db.sqlite"

    # Certificate store
    cert_store_path: str = "/var/lib/nebula-commander/certs"

    # Encryption at rest (required). Fernet key for encrypting sensitive DB columns and cert store files.
    encryption_key: Optional[str] = None
    encryption_key_file: Optional[str] = None

    # Public URL (app as reached by users: FQDN or host:port, e.g. https://nebula.example.com or http://192.168.1.1:9091)
    # Used to derive OIDC redirect URI and for redirect validation when set
    public_url: Optional[str] = None

    # Allow the unauthenticated dev-token admin bootstrap endpoint when no OIDC
    # provider is configured. Must be explicitly opted into - standalone
    # deployments that skip OIDC setup no longer get this by default.
    standalone_admin_bootstrap: bool = False

    # OIDC
    oidc_issuer_url: Optional[str] = None
    oidc_public_issuer_url: Optional[str] = None  # Public URL for browser redirects (logout, etc.)
    oidc_client_id: Optional[str] = None
    oidc_client_secret: Optional[str] = None
    oidc_client_secret_file: Optional[str] = None
    oidc_redirect_uri: Optional[str] = None  # If unset and public_url is set, derived as public_url + /api/auth/callback
    oidc_scopes: str = "openid profile email"
    # Admin role detection: which claim (and value within it) grants system-admin.
    # Left unset, falls back to Keycloak's client-roles shape:
    # resource_access.<client_id>.roles. Set oidc_admin_role_claim to a top-level
    # claim name (e.g. "roles", "groups", or an Auth0-style namespaced key) for
    # other providers.
    oidc_admin_role_claim: Optional[str] = None
    oidc_admin_role_value: str = "system-admin"
    # Google Workspace: only accounts whose ID token has email_verified=true and an
    # `hd` claim in this list may sign in (callback and raw IdP Bearer tokens).
    # Empty = no domain restriction.
    oidc_allowed_domains: str | list[str] = []
    # Verified emails granted system-admin at login and on every request, for
    # providers without a roles claim.
    oidc_admin_emails: str | list[str] = []
    # Also honor the role set on the Users page (users.system_role). Off by default:
    # older versions stored the provider's admin claim there, so on an existing
    # install review stored roles before turning this on.
    oidc_admin_from_db: bool = False
    # Verified emails that may sign in (on top of oidc_allowed_domains). Empty: falls back to
    # oidc_admin_emails; "*": no email check. See effective_allowed_emails().
    oidc_allowed_emails: str | list[str] = []
    # Role for everyone not made admin another way. Unset: system-admin while sign-in is
    # restricted to an email list, user otherwise.
    oidc_default_system_role: Optional[Literal["user", "system-admin"]] = None
    # Step-up reauth (/api/auth/reauth/*). Google ignores prompt=login: use
    # prompt=select_account, max_age=0 and request the auth_time claim.
    oidc_reauth_prompt: Optional[str] = "login"
    oidc_reauth_max_age: Optional[int] = None
    oidc_reauth_request_auth_time_claim: bool = False
    # When auth_time is expected, how recent the provider login must be.
    oidc_reauth_max_auth_age_seconds: int = 300

    # JWT (for API / session after OIDC)
    jwt_secret_key: str = "change-this-in-production"
    jwt_secret_file: Optional[str] = None
    jwt_algorithm: str = "HS256"
    jwt_expiration_minutes: int = 60 * 24  # 24 hours

    # Service principals (backend/auth/service_principal.py): machine clients that call
    # the API with short-lived HS256 tokens signed with the JWT secret. Comma-separated
    # `sub` values; empty disables service tokens.
    service_subjects: str | list[str] = []
    service_token_issuer: str = "nebula-commander-service"
    service_token_max_ttl_seconds: int = 300

    # Default certificate expiry (days)
    default_cert_expiry_days: int = 365

    # False: every path that issues a host certificate returns 503 before allocating an IP
    # (for a server sharing its CA and subnet with nodes it doesn't know yet).
    signing_enabled: bool = True

    # Server requests (api/server_requests.py): an admin's approval signs even with signing off.
    # Off by default; needs the network id and the CIDR requests may use.
    server_requests_enabled: bool = False
    server_requests_network_id: Optional[int] = None
    server_requests_cidr: Optional[str] = None
    server_requests_group: str = "bunker-server"
    server_requests_max_pending: int = 20
    server_requests_ttl_hours: int = 24

    # True: dnsmasq answers every unknown name under the network's DNS domain with the
    # first node's IP (address=/<domain>/<ip>). False: unknown and deleted names get
    # NXDOMAIN; only nodes, aliases and the domain's own records resolve.
    dns_catchall_enabled: bool = True

    # Device token (issued on enroll) expiry in days; long-lived but not \"forever\"
    device_token_expiration_days: int = 365

    # CORS: env accepts "*" or comma-separated list (avoids JSON parse of env).
    # Set NEBULA_COMMANDER_CORS_ORIGINS in env (e.g. * or frontend URL); no service ports hardcoded.
    cors_origins: str | list[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
    ]

    # Session security
    session_https_only: bool = False  # Set to True in production with HTTPS

    # Interactive API docs (/api/docs, /api/redoc) and the schema (/api/openapi.json).
    # Every endpoint still requires auth; disabling hides the endpoint list and version.
    api_docs_enabled: bool = True
    
    # Two-factor login (backend/api/two_factor.py). Off: TOTP is optional per user.
    # On: every user must set up and use a TOTP code at login (Nebula Commander Cloud).
    require_mfa: bool = False

    # Server move (backend/api/move.py): the shortest wait an admin may pick before
    # devices switch. ncclient enforces its own floor on top of this.
    move_min_wait_hours: int = 1
    # Moved-only mode: path to a move-responder.json downloaded from the Move page. When
    # set, the backend serves only the move statement (no database, no OIDC).
    moved_only_file: Optional[str] = None

    # Redirect security - allowed hosts for OAuth/OIDC redirects
    # Prevents open redirect vulnerabilities by validating redirect URLs
    allowed_redirect_hosts: str | list[str] = []  # Empty = derive from oidc_redirect_uri
    
    # Email / SMTP
    smtp_enabled: bool = False
    smtp_host: str = "localhost"
    smtp_port: int = 587
    smtp_username: Optional[str] = None
    smtp_password: Optional[str] = None
    smtp_password_file: Optional[str] = None
    smtp_use_tls: bool = True
    smtp_from_email: str = "noreply@example.com"
    smtp_from_name: str = "Nebula Commander"

    # Analytics (optional). Exposed to frontend via GET /api/public-config for script injection.
    plausible_domain: Optional[str] = None  # e.g. nebulacdr.net
    plausible_script_src: Optional[str] = None  # e.g. https://plausible.beardedtek.org/js/script.file-downloads.hash.outbound-links.js
    ga_measurement_id: Optional[str] = None  # e.g. G-XXXXXXXXXX
    analytics_custom_scripts: Optional[str] = None  # JSON array of { "src": "https://...", "defer": true } or { "inline": "..." }

    @field_validator("cors_origins", mode="after")
    @classmethod
    def normalize_cors_origins(cls, v: str | list[str]) -> list[str]:
        return _parse_cors_origins(v) if isinstance(v, str) else v
    
    @field_validator("allowed_redirect_hosts", mode="after")
    @classmethod
    def normalize_allowed_redirect_hosts(cls, v: str | list[str]) -> list[str]:
        """Parse allowed redirect hosts from env."""
        if isinstance(v, list):
            return v
        s = (v or "").strip()
        if not s:
            return []
        return [x.strip() for x in s.split(",") if x.strip()]

    @field_validator("service_subjects", mode="after")
    @classmethod
    def normalize_service_subjects(cls, v: str | list[str]) -> list[str]:
        """Comma-separated env value or list -> list (case preserved: `sub` is opaque)."""
        items = v if isinstance(v, list) else (v or "").split(",")
        return [x.strip() for x in items if x and x.strip()]

    @field_validator("oidc_allowed_domains", "oidc_admin_emails", "oidc_allowed_emails", mode="after")
    @classmethod
    def normalize_lowercase_lists(cls, v: str | list[str]) -> list[str]:
        """Comma-separated env value or list -> lowercased list."""
        items = v if isinstance(v, list) else (v or "").split(",")
        return [x.strip().lower() for x in items if x and x.strip()]

    def effective_allowed_emails(self) -> list[str]:
        """Emails that may sign in; empty means no email restriction."""
        if self.oidc_allowed_emails == ["*"]:
            return []
        return self.oidc_allowed_emails or self.oidc_admin_emails

    def effective_default_system_role(self) -> str:
        if self.oidc_default_system_role:
            return self.oidc_default_system_role
        return "system-admin" if self.effective_allowed_emails() else "user"

    @model_validator(mode="after")
    def check_default_role_needs_an_email_list(self):
        """A system-admin default without an email list would make every account the
        provider (and oidc_allowed_domains) lets through an admin."""
        if (
            self.oidc_issuer_url
            and self.oidc_default_system_role == "system-admin"
            and not self.effective_allowed_emails()
        ):
            raise ValueError(
                "NEBULA_COMMANDER_OIDC_DEFAULT_SYSTEM_ROLE=system-admin needs an email list: set "
                "NEBULA_COMMANDER_OIDC_ALLOWED_EMAILS (or NEBULA_COMMANDER_OIDC_ADMIN_EMAILS)."
            )
        if "*" in self.oidc_allowed_emails and self.oidc_allowed_emails != ["*"]:
            raise ValueError('NEBULA_COMMANDER_OIDC_ALLOWED_EMAILS: "*" can\'t be combined with emails.')
        return self

    @model_validator(mode="after")
    def derive_oidc_redirect_uri_from_public_url(self):
        """When public_url is set: derive oidc_redirect_uri and allowed_redirect_hosts when unset."""
        if not self.public_url:
            return self
        base = self.public_url.rstrip("/")
        if not self.oidc_redirect_uri:
            self.oidc_redirect_uri = f"{base}/api/auth/callback"
        if not self.allowed_redirect_hosts:
            netloc = urlparse(self.public_url).netloc
            if netloc:
                self.allowed_redirect_hosts = [netloc]
        return self

    class Config:
        env_prefix = "NEBULA_COMMANDER_"
        env_file = "/etc/nebula-commander/config.env"
        env_file_encoding = "utf-8"
        case_sensitive = False


def load_jwt_secret(settings_obj: Settings) -> str:
    """Load JWT secret from file or env. Required for startup; raises if left at the insecure default."""
    secret = settings_obj.jwt_secret_key
    if settings_obj.jwt_secret_file and os.path.exists(settings_obj.jwt_secret_file):
        try:
            with open(settings_obj.jwt_secret_file, "r") as f:
                file_secret = f.read().strip()
                if file_secret:
                    secret = file_secret
        except Exception as e:
            print(f"Warning: Could not read JWT secret: {e}")
    if secret == "change-this-in-production":  # nosec B105 - rejects the insecure default, not a credential
        raise SystemExit(
            "NEBULA_COMMANDER_JWT_SECRET_KEY is using the insecure default. Set "
            "NEBULA_COMMANDER_JWT_SECRET_KEY or NEBULA_COMMANDER_JWT_SECRET_FILE. "
            "Generate with: python -c \"import secrets; print(secrets.token_urlsafe(64))\""
        )
    return secret


def load_oidc_secret(settings_obj: Settings) -> Optional[str]:
    """Load OIDC client secret from file if specified."""
    if settings_obj.oidc_client_secret_file and os.path.exists(
        settings_obj.oidc_client_secret_file
    ):
        try:
            with open(settings_obj.oidc_client_secret_file, "r") as f:
                return f.read().strip()
        except Exception as e:
            print(f"Warning: Could not read OIDC secret: {e}")
    return settings_obj.oidc_client_secret


def load_smtp_password(settings_obj: Settings) -> Optional[str]:
    """Load SMTP password from file if specified."""
    if settings_obj.smtp_password_file and os.path.exists(settings_obj.smtp_password_file):
        try:
            with open(settings_obj.smtp_password_file, "r") as f:
                return f.read().strip()
        except Exception as e:
            print(f"Warning: Could not read SMTP password: {e}")
    return settings_obj.smtp_password


def load_encryption_key(settings_obj: Settings) -> str:
    """Load encryption key from file or env. Required for startup; raises if missing or invalid."""
    key: Optional[str] = None
    if settings_obj.encryption_key_file and os.path.exists(settings_obj.encryption_key_file):
        try:
            with open(settings_obj.encryption_key_file, "r") as f:
                key = f.read().strip()
        except Exception as e:
            raise SystemExit(
                f"NEBULA_COMMANDER_ENCRYPTION_KEY_FILE is set but could not read key: {e}"
            ) from e
    if not key and settings_obj.encryption_key:
        key = settings_obj.encryption_key.strip()
    if not key:
        raise SystemExit(
            "Encryption at rest is required. Set NEBULA_COMMANDER_ENCRYPTION_KEY or "
            "NEBULA_COMMANDER_ENCRYPTION_KEY_FILE (Fernet key). "
            "Generate with: python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\""
        )
    # Validate key by constructing Fernet
    try:
        from cryptography.fernet import Fernet
        Fernet(key.encode() if isinstance(key, str) else key)
    except Exception as e:
        raise SystemExit(f"Invalid encryption key: {e}") from e
    return key


settings = Settings()
if not getattr(settings, "_jwt_loaded", False):
    settings.jwt_secret_key = load_jwt_secret(settings)
    settings.oidc_client_secret = load_oidc_secret(settings)
    settings.smtp_password = load_smtp_password(settings)
    settings._encryption_key = load_encryption_key(settings)
