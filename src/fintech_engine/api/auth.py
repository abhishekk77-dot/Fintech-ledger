"""DB-backed & config-backed RBAC authorizer with RLS tenant namespaces, BOLA checks & rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from fastapi import Header, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from fintech_engine.config import AuthConfig
from fintech_engine.db.models import APIKeyRecord, Tenant
from fintech_engine.db.session import session_scope
from fintech_engine.saas.control_plane import make_tenant_namespace


def _sha256_hex(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CallerPrincipal:
    key_id: str
    owner_id: str  # "*" for org/platform roles, or specific end-user owner_id for BOLA
    scopes: frozenset[str]
    rls_tenant_id: str = "default"  # Passed directly into Postgres SET LOCAL app.current_tenant_id
    org_id: str | None = None
    mode: str = "default"  # sandbox | live | default
    mandate_id: str | None = None

    @property
    def tenant_id(self) -> str:
        """Composite idempotency tenant key isolating both B2B orgs and BOLA end-users."""
        if self.mandate_id is not None:
            return f"{self.rls_tenant_id}:mandate:{self.mandate_id}"
        if self.owner_id != "*":
            return f"{self.rls_tenant_id}:{self.owner_id}"
        return self.rls_tenant_id if self.rls_tenant_id != "default" else self.key_id

    def has_scope(self, scope: str) -> bool:
        return "*" in self.scopes or "admin:*" in self.scopes or scope in self.scopes


class SlidingWindowRateLimiter:
    """Thread-safe per-caller sliding-window rate limiter supporting per-tenant plan quotas."""

    def __init__(self, default_rpm: int = 600) -> None:
        self.default_rpm = max(1, int(default_rpm))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, caller_id: str, limit_rpm: int | None = None) -> None:
        limit = max(1, int(limit_rpm if limit_rpm is not None else self.default_rpm))
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._buckets.setdefault(caller_id, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded.",
                    headers={"Retry-After": "60"},
                )
            q.append(now)


class RBACAuthorizer:
    """Validates X-API-Key against DB `api_keys` (with revocation/expiry) & config keys, enforcing RBAC & RLS."""

    def __init__(
        self,
        config: AuthConfig,
        session_factory: sessionmaker[Session] | None = None,
    ) -> None:
        self.config = config
        self.session_factory = session_factory
        self.rate_limiter = SlidingWindowRateLimiter(config.rate_limit_rpm)
        self._hashed_keys: list[tuple[str, CallerPrincipal]] = [
            (
                _sha256_hex(raw_key),
                CallerPrincipal(
                    key_id=spec.key_id,
                    owner_id=spec.owner_id,
                    scopes=frozenset(spec.scopes),
                    rls_tenant_id="default",
                    org_id=None,
                    mode="default",
                ),
            )
            for raw_key, spec in config.api_keys.items()
        ]

    def _lookup_db_key(self, incoming_hash: str) -> tuple[CallerPrincipal, int] | None:
        if self.session_factory is None:
            return None
        with session_scope(self.session_factory, tenant_id="__system__") as s:
            rec = s.execute(
                select(APIKeyRecord).where(APIKeyRecord.key_hash == incoming_hash)
            ).scalar_one_or_none()
            if rec is None:
                return None
            now = datetime.now(UTC)
            if rec.revoked_at is not None:
                raise HTTPException(status_code=401, detail="API key has been revoked.")
            if rec.expires_at is not None:
                exp = rec.expires_at if rec.expires_at.tzinfo else rec.expires_at.replace(tzinfo=UTC)
                if exp <= now:
                    raise HTTPException(status_code=401, detail="API key has expired.")
            tenant = s.get(Tenant, rec.tenant_id)
            if tenant is None or tenant.status != "ACTIVE":
                raise HTTPException(status_code=403, detail="Tenant organization is not active.")
            principal = CallerPrincipal(
                key_id=rec.id,
                owner_id=rec.owner_id,
                scopes=frozenset(rec.scopes_json),
                rls_tenant_id=make_tenant_namespace(rec.tenant_id, rec.mode),
                org_id=rec.tenant_id,
                mode=rec.mode,
                mandate_id=rec.mandate_id,
            )
            return principal, int(tenant.rate_limit_rpm)

    def authenticate_and_authorize(
        self,
        api_key: str | None,
        required_scope: str,
        client_host: str = "unknown",
        alternate_scope: str | None = None,
    ) -> CallerPrincipal:
        # Always authenticate if a DB-issued fl_test_/fl_live_ key is supplied (enables multi-tenant testing even in dev!)
        if api_key:
            incoming_hash = _sha256_hex(api_key)
            db_hit = self._lookup_db_key(incoming_hash)
            if db_hit is not None:
                principal, rpm = db_hit
                self.rate_limiter.check(f"tenant:{principal.rls_tenant_id}", limit_rpm=rpm)
                scope = alternate_scope if principal.mandate_id is not None else required_scope
                if scope is None or not principal.has_scope(scope):
                    raise HTTPException(
                        status_code=403,
                        detail=f"API key '{principal.key_id}' lacks required scope '{required_scope}'.",
                    )
                return principal

            # Check static config keys
            for key_hash, principal in self._hashed_keys:
                if hmac.compare_digest(incoming_hash, key_hash):
                    self.rate_limiter.check(f"key:{principal.key_id}")
                    if not principal.has_scope(required_scope):
                        raise HTTPException(
                            status_code=403,
                            detail=f"API key '{principal.key_id}' lacks required scope '{required_scope}'.",
                        )
                    return principal

            if self.config.require_auth:
                raise HTTPException(status_code=401, detail="Invalid API key.")

        if self.config.require_auth:
            raise HTTPException(status_code=401, detail="Missing X-API-Key header.")

        principal = CallerPrincipal(
            key_id="dev_anonymous",
            owner_id="*",
            scopes=frozenset({"*"}),
            rls_tenant_id="default",
            org_id=None,
            mode="default",
        )
        self.rate_limiter.check(f"ip:{client_host}")
        return principal

    def dependency(
        self, required_scope: str, *, alternate_scope: str | None = None
    ) -> Callable[..., CallerPrincipal]:
        def _dep(
            request: Request,
            x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        ) -> CallerPrincipal:
            host = request.client.host if request.client else "unknown"
            return self.authenticate_and_authorize(
                x_api_key, required_scope, client_host=host, alternate_scope=alternate_scope
            )

        return _dep


def assert_account_ownership(principal: CallerPrincipal, target_owner_id: str) -> None:
    if principal.owner_id != "*" and principal.owner_id != target_owner_id:
        raise HTTPException(
            status_code=403,
            detail=f"Forbidden: principal '{principal.key_id}' does not own resource for '{target_owner_id}'.",
        )


def assert_can_backdate(principal: CallerPrincipal, effective_at: object | None) -> None:
    if effective_at is not None and not principal.has_scope("platform:backdate"):
        raise HTTPException(
            status_code=403,
            detail="Forbidden: custom effective_at backdating requires 'platform:backdate' scope.",
        )
