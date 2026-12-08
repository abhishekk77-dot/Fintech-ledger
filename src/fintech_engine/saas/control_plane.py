"""B2B SaaS Tenant Control Plane: onboarding, sandbox/live keys, dual-key rotation, risk policies, webhooks & metering."""

from __future__ import annotations

import hashlib
import ipaddress
import secrets
import socket
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fintech_engine.db.models import (
    APIKeyRecord,
    AuditLog,
    Tenant,
    TenantRiskPolicy,
    UsageEvent,
    WebhookEndpoint,
)

FULL_TENANT_SCOPES: list[str] = [
    "payments:write",
    "payments:read",
    "treasury:funding",
    "risk_ops:review",
    "ledger:audit",
    "platform:backdate",
    "saas:manage",
]

PLAN_RATE_LIMITS: dict[str, int] = {
    "starter": 600,
    "growth": 3_000,
    "enterprise": 15_000,
}


def sha256_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def make_tenant_namespace(tenant_id: str, mode: str) -> str:
    """Canonical PostgreSQL RLS namespace isolating sandbox and live environments per tenant."""
    return f"{tenant_id}:{mode.lower()}"


_BLOCKED_WEBHOOK_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
    }
)
_BLOCKED_WEBHOOK_SUFFIXES = (".localhost", ".local", ".internal", ".arpa", ".home.arpa")


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Block loopback, RFC1918 private, link-local (169.254.169.254), CGNAT, multicast, reserved & unspecified IPs."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_webhook_url(url: str) -> str:
    """Validate a public HTTPS webhook URL at registration."""
    cleaned, _ = resolve_webhook_url(url, allow_unresolved=True)
    return cleaned


def resolve_webhook_url(url: str, *, allow_unresolved: bool = False) -> tuple[str, list[str]]:
    """Return validated public IP addresses that can be used directly for delivery."""
    cleaned = (url or "").strip()
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError("Webhook URL must use the 'https://' scheme.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Webhook URL must not embed credentials.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("Webhook URL must include a valid hostname.")
    if host in _BLOCKED_WEBHOOK_HOSTS or any(host.endswith(sfx) for sfx in _BLOCKED_WEBHOOK_SUFFIXES):
        raise ValueError(f"Webhook host '{host}' is forbidden (internal/loopback/metadata target).")
    port = parsed.port
    if port == 0:
        raise ValueError("Webhook URL must use a valid port.")

    # 1. Direct IP literal check (IPv4, IPv6, IPv4-mapped IPv6)
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_forbidden_ip(literal_ip):
            raise ValueError(f"Webhook IP '{literal_ip}' is forbidden (non-public address).")
        return cleaned, [str(literal_ip)]

    if "." not in host:
        raise ValueError(f"Webhook host '{host}' must be a fully qualified public domain name.")

    # 2. DNS resolution check: if hostname resolves, every resolved address MUST be public
    try:
        infos = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        if allow_unresolved:
            return cleaned, []
        raise ValueError("Webhook hostname could not be resolved.") from exc

    addresses = []
    for _family, _socktype, _proto, _canonname, sockaddr in infos:
        resolved_str = str(sockaddr[0]).split("%", 1)[0]
        resolved_ip = ipaddress.ip_address(resolved_str)
        if _is_forbidden_ip(resolved_ip):
            raise ValueError(
                f"Webhook host '{host}' resolves to forbidden non-public IP '{resolved_ip}'."
            )
        addresses.append(str(resolved_ip))
    if not addresses and not allow_unresolved:
        raise ValueError("Webhook hostname has no public addresses.")
    return cleaned, list(dict.fromkeys(addresses))


def record_audit_log(
    session: Session,
    tenant_ns: str,
    actor_key_id: str,
    action: str,
    resource_type: str,
    resource_id: str,
    details: dict[str, Any] | None = None,
) -> AuditLog:
    row = AuditLog(
        tenant_id=tenant_ns,
        actor_key_id=actor_key_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        details_json=details or {},
    )
    session.add(row)
    session.flush()
    return row


def record_usage(
    session: Session,
    tenant_ns: str,
    metric_name: str,
    quantity: int = 1,
    idempotency_key: str | None = None,
) -> None:
    session.add(
        UsageEvent(
            tenant_id=tenant_ns,
            metric_name=metric_name,
            quantity=int(quantity),
            idempotency_key=idempotency_key,
        )
    )


class TenantControlPlane:
    """Manages B2B customer lifecycle, API key rotation, risk policies, webhooks & usage billing."""

    def _issue_key(
        self,
        session: Session,
        tenant_id: str,
        mode: str,
        owner_id: str = "*",
        scopes: list[str] | None = None,
        expires_at: datetime | None = None,
        mandate_id: str | None = None,
    ) -> tuple[APIKeyRecord, str]:
        prefix = "fl_test_" if mode == "sandbox" else "fl_live_"
        raw_secret = prefix + secrets.token_urlsafe(24)
        rec = APIKeyRecord(
            id=f"key_{uuid.uuid4().hex[:16]}",
            tenant_id=tenant_id,
            mode=mode,
            key_prefix=raw_secret[:14],
            key_hash=sha256_key(raw_secret),
            owner_id=owner_id,
            scopes_json=list(scopes or FULL_TENANT_SCOPES),
            mandate_id=mandate_id,
            expires_at=expires_at,
        )
        session.add(rec)
        session.flush()
        return rec, raw_secret

    def issue_mandate_key(
        self, session: Session, *, tenant_id: str, mode: str, mandate_id: str, expires_at: datetime
    ) -> tuple[APIKeyRecord, str]:
        return self._issue_key(
            session,
            tenant_id=tenant_id,
            mode=mode,
            scopes=["payments:mandate"],
            expires_at=expires_at,
            mandate_id=mandate_id,
        )

    def create_tenant(
        self,
        session: Session,
        name: str,
        plan_tier: str = "starter",
        actor_key_id: str = "platform_onboarding",
    ) -> dict[str, Any]:
        """Onboard a new B2B customer with isolated `sandbox` and `live` namespaces & API keys."""
        plan = plan_tier.lower()
        tid = f"org_{uuid.uuid4().hex[:12]}"
        tenant = Tenant(
            id=tid,
            name=name,
            plan_tier=plan,
            status="ACTIVE",
            rate_limit_rpm=PLAN_RATE_LIMITS.get(plan, 600),
        )
        session.add(tenant)
        session.flush()

        for mode in ("sandbox", "live"):
            ns = make_tenant_namespace(tid, mode)
            session.add(
                TenantRiskPolicy(
                    tenant_ns=ns,
                    tenant_id=tid,
                    mode=mode,
                    shadow_mode=False,
                    t_low=0.056,
                    t_high=0.14,
                    fee_bps=50,
                    daily_outbound_limit_minor=10_000_000,
                    hard_velocity_1m_limit=10,
                    mule_ring_unique_senders_1h_limit=5,
                    blocklisted_owners_json=["sanctioned_entity", "ofac_blocked"],
                    allowlisted_owners_json=["vip_treasury"],
                )
            )

        sbx_rec, sbx_raw = self._issue_key(session, tid, mode="sandbox")
        live_rec, live_raw = self._issue_key(session, tid, mode="live")

        record_audit_log(
            session,
            tenant_ns=make_tenant_namespace(tid, "live"),
            actor_key_id=actor_key_id,
            action="tenant.created",
            resource_type="tenant",
            resource_id=tid,
            details={"name": name, "plan_tier": plan},
        )
        return {
            "tenant_id": tid,
            "name": name,
            "plan_tier": plan,
            "rate_limit_rpm": tenant.rate_limit_rpm,
            "sandbox_namespace": make_tenant_namespace(tid, "sandbox"),
            "live_namespace": make_tenant_namespace(tid, "live"),
            "sandbox_api_key": {"key_id": sbx_rec.id, "prefix": sbx_rec.key_prefix, "secret": sbx_raw},
            "live_api_key": {"key_id": live_rec.id, "prefix": live_rec.key_prefix, "secret": live_raw},
        }

    def rotate_api_key(
        self,
        session: Session,
        tenant_id: str,
        old_key_id: str,
        grace_hours: int = 24,
        actor_key_id: str = "self",
    ) -> dict[str, Any]:
        """Dual-key zero-downtime rotation: issues a replacement key and sets grace expiry on old key."""
        old = session.execute(
            select(APIKeyRecord).where(APIKeyRecord.id == old_key_id, APIKeyRecord.tenant_id == tenant_id)
        ).scalar_one_or_none()
        if old is None:
            raise ValueError(f"API key '{old_key_id}' not found for tenant '{tenant_id}'.")
        if old.revoked_at is not None:
            raise ValueError(f"API key '{old_key_id}' is already revoked.")

        new_rec, new_raw = self._issue_key(
            session,
            tenant_id=tenant_id,
            mode=old.mode,
            owner_id=old.owner_id,
            scopes=list(old.scopes_json),
            expires_at=old.expires_at if old.mandate_id is not None else None,
            mandate_id=old.mandate_id,
        )
        grace_end = datetime.now(UTC) + timedelta(hours=max(1, grace_hours))
        if old.mandate_id is not None and old.expires_at is not None:
            expiry = old.expires_at
            grace_end = min(grace_end, expiry if expiry.tzinfo else expiry.replace(tzinfo=UTC))
        old.expires_at = grace_end
        session.flush()

        record_audit_log(
            session,
            tenant_ns=make_tenant_namespace(tenant_id, old.mode),
            actor_key_id=actor_key_id,
            action="api_key.rotated",
            resource_type="api_key",
            resource_id=new_rec.id,
            details={"replaced_key_id": old.id, "old_key_expires_at": old.expires_at.isoformat()},
        )
        return {
            "new_key_id": new_rec.id,
            "new_key_prefix": new_rec.key_prefix,
            "new_key_secret": new_raw,
            "old_key_id": old.id,
            "old_key_expires_at": old.expires_at.isoformat(),
            "mode": old.mode,
        }

    def revoke_api_key(
        self,
        session: Session,
        tenant_id: str,
        key_id: str,
        actor_key_id: str = "self",
    ) -> dict[str, Any]:
        rec = session.execute(
            select(APIKeyRecord).where(APIKeyRecord.id == key_id, APIKeyRecord.tenant_id == tenant_id)
        ).scalar_one_or_none()
        if rec is None:
            raise ValueError(f"API key '{key_id}' not found for tenant '{tenant_id}'.")
        now = datetime.now(UTC)
        rec.revoked_at = now
        session.flush()
        record_audit_log(
            session,
            tenant_ns=make_tenant_namespace(tenant_id, rec.mode),
            actor_key_id=actor_key_id,
            action="api_key.revoked",
            resource_type="api_key",
            resource_id=key_id,
        )
        return {"key_id": key_id, "revoked_at": now.isoformat()}

    def get_risk_policy(self, session: Session, tenant_ns: str) -> TenantRiskPolicy | None:
        return session.get(TenantRiskPolicy, tenant_ns)

    def update_risk_policy(
        self,
        session: Session,
        tenant_ns: str,
        updates: dict[str, Any],
        actor_key_id: str = "self",
    ) -> TenantRiskPolicy:
        policy = session.get(TenantRiskPolicy, tenant_ns)
        if policy is None:
            raise ValueError(f"No risk policy found for namespace '{tenant_ns}'.")
        before = {
            "shadow_mode": policy.shadow_mode,
            "t_low": policy.t_low,
            "t_high": policy.t_high,
            "fee_bps": policy.fee_bps,
        }
        for field in (
            "shadow_mode",
            "t_low",
            "t_high",
            "fee_bps",
            "daily_outbound_limit_minor",
            "hard_velocity_1m_limit",
            "mule_ring_unique_senders_1h_limit",
            "blocklisted_owners_json",
            "allowlisted_owners_json",
        ):
            if field in updates and updates[field] is not None:
                setattr(policy, field, updates[field])
        if not (0.0 < policy.t_low < policy.t_high < 1.0):
            raise ValueError(f"Invalid thresholds: require 0 < t_low ({policy.t_low}) < t_high ({policy.t_high}) < 1.")
        policy.updated_at = datetime.now(UTC)
        session.flush()

        record_audit_log(
            session,
            tenant_ns=tenant_ns,
            actor_key_id=actor_key_id,
            action="risk_policy.updated",
            resource_type="tenant_risk_policy",
            resource_id=tenant_ns,
            details={"before": before, "after": updates},
        )
        return policy

    def register_webhook(
        self,
        session: Session,
        tenant_ns: str,
        url: str,
        subscribed_events: list[str] | None = None,
        actor_key_id: str = "self",
    ) -> dict[str, Any]:
        safe_url = validate_webhook_url(url)
        secret = "whsec_" + secrets.token_urlsafe(24)
        ep = WebhookEndpoint(
            id=f"whep_{uuid.uuid4().hex[:14]}",
            tenant_id=tenant_ns,
            url=safe_url,
            hmac_secret=secret,
            subscribed_events_json=list(subscribed_events or ["*"]),
            active=True,
        )
        session.add(ep)
        session.flush()
        record_audit_log(
            session,
            tenant_ns=tenant_ns,
            actor_key_id=actor_key_id,
            action="webhook.registered",
            resource_type="webhook_endpoint",
            resource_id=ep.id,
            details={"url": safe_url, "events": ep.subscribed_events_json},
        )
        return {
            "endpoint_id": ep.id,
            "url": ep.url,
            "hmac_secret": secret,
            "subscribed_events": ep.subscribed_events_json,
        }

    def get_usage_summary(self, session: Session, tenant_ns: str) -> dict[str, Any]:
        rows = session.execute(
            select(UsageEvent.metric_name, func.coalesce(func.sum(UsageEvent.quantity), 0))
            .where(UsageEvent.tenant_id == tenant_ns)
            .group_by(UsageEvent.metric_name)
        ).all()
        totals = {str(m): int(q) for m, q in rows}
        return {"tenant_namespace": tenant_ns, "metrics": totals}
