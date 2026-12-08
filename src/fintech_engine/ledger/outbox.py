"""Transactional Outbox Relay Worker (SKIP LOCKED, per-tenant HMAC secrets, retries & Dead-Letter Queue)."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from fintech_engine.db.models import OutboxEvent, WebhookEndpoint
from fintech_engine.saas.control_plane import validate_webhook_url


def sign_webhook_payload(payload: dict[str, Any], secret: str) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()


def verify_webhook_signature(payload: dict[str, Any], signature: str, secret: str) -> bool:
    expected = sign_webhook_payload(payload, secret)
    return hmac.compare_digest(expected, signature)


class OutboxRelayWorker:
    """Reliably delivers committed outbox events with SKIP LOCKED, retry limits & DLQ replay."""

    def __init__(
        self,
        webhook_secret: str,
        max_attempts: int = 3,
        delivery_fn: Callable[[OutboxEvent, str], None] | None = None,
    ) -> None:
        self.webhook_secret = webhook_secret
        self.max_attempts = max(1, int(max_attempts))
        self.delivery_fn = delivery_fn

    def _resolve_endpoint(self, session: Session, tenant_id: str) -> WebhookEndpoint | None:
        return session.execute(
            select(WebhookEndpoint)
            .where(WebhookEndpoint.tenant_id == tenant_id, WebhookEndpoint.active.is_(True))
            .limit(1)
        ).scalar_one_or_none()

    def _resolve_signing_secret(self, session: Session, tenant_id: str) -> str:
        ep = self._resolve_endpoint(session, tenant_id)
        if ep is not None:
            # Defense-in-depth SSRF re-validation at delivery time (prevents DNS rebinding & DB tampering)
            validate_webhook_url(ep.url)
            return ep.hmac_secret
        return self.webhook_secret

    def relay_batch(self, session: Session, batch_size: int = 50) -> list[dict[str, Any]]:
        """Claim unpublished non-DLQ events via FOR UPDATE SKIP LOCKED, sign, deliver, or dead-letter."""
        q = (
            select(OutboxEvent)
            .where(OutboxEvent.published.is_(False), OutboxEvent.dead_lettered.is_(False))
            .order_by(OutboxEvent.id.asc())
            .limit(batch_size)
            .execution_options(populate_existing=True)
        )
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            q = q.with_for_update(skip_locked=True)

        events = list(session.execute(q).scalars().all())
        now = datetime.now(UTC)
        delivered: list[dict[str, Any]] = []

        for ev in events:
            ev.attempt_count += 1
            try:
                secret = self._resolve_signing_secret(session, ev.tenant_id)
                sig = sign_webhook_payload(ev.payload_json, secret)
                if self.delivery_fn is not None:
                    self.delivery_fn(ev, sig)
                ev.published = True
                ev.signature_hmac = sig
                ev.published_at = now
                ev.last_error = None
                delivered.append(
                    {
                        "id": ev.id,
                        "tenant_id": ev.tenant_id,
                        "event_type": ev.event_type,
                        "aggregate_id": ev.aggregate_id,
                        "signature_hmac": sig,
                        "payload": ev.payload_json,
                    }
                )
            except Exception as exc:
                ev.last_error = str(exc)
                if ev.attempt_count >= self.max_attempts:
                    ev.dead_lettered = True

        session.flush()
        return delivered

    def replay_dead_letter(self, session: Session, event_id: int) -> dict[str, Any]:
        """Reset a dead-lettered event and immediately attempt delivery."""
        ev = session.get(OutboxEvent, event_id)
        if ev is None:
            raise ValueError(f"Outbox event {event_id} not found.")
        if not ev.dead_lettered:
            raise ValueError(f"Outbox event {event_id} is not dead-lettered.")
        secret = self._resolve_signing_secret(session, ev.tenant_id)
        sig = sign_webhook_payload(ev.payload_json, secret)
        ev.attempt_count += 1
        if self.delivery_fn is not None:
            self.delivery_fn(ev, sig)
        ev.dead_lettered = False
        ev.published = True
        ev.signature_hmac = sig
        ev.published_at = datetime.now(UTC)
        ev.last_error = None
        session.flush()
        return {
            "id": ev.id,
            "tenant_id": ev.tenant_id,
            "event_type": ev.event_type,
            "published": True,
            "signature_hmac": sig,
        }
