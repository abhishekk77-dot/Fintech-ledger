"""Transactional outbox relay with signed HTTPS delivery, retries, and dead-letter replay."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime
from typing import Any

import httpx
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from fintech_engine.db.models import OutboxEvent, WebhookEndpoint
from fintech_engine.saas.control_plane import resolve_webhook_url


def _encode_payload(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _sign_body(body: bytes, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def sign_webhook_payload(payload: dict[str, Any], secret: str) -> str:
    return _sign_body(_encode_payload(payload), secret)


def verify_webhook_signature(payload: dict[str, Any], signature: str, secret: str) -> bool:
    return hmac.compare_digest(sign_webhook_payload(payload, secret), signature)


class WebhookDeliveryError(Exception):
    """A configured webhook could not be delivered successfully."""


def _send_webhook(endpoint: WebhookEndpoint, event: OutboxEvent, body: bytes, signature: str) -> None:
    try:
        url = httpx.URL(endpoint.url)
        _, addresses = resolve_webhook_url(str(url))
    except (ValueError, httpx.InvalidURL) as exc:
        raise WebhookDeliveryError(str(exc)) from exc

    headers = {
        "Host": url.netloc.decode("ascii"),
        "Content-Type": "application/json",
        "X-Webhook-Signature": signature,
        "X-Webhook-Event-Id": str(event.id),
        "X-Webhook-Event-Type": event.event_type,
    }
    # A separate client for each endpoint keeps TLS sessions scoped to its original hostname.
    # Connect to a validated IP and retain the registered hostname for TLS verification.
    with httpx.Client(timeout=5.0, trust_env=False, follow_redirects=False) as client:
        for address in addresses:
            try:
                with client.stream(
                    "POST",
                    url.copy_with(host=address),
                    content=body,
                    headers=headers,
                    extensions={"sni_hostname": url.raw_host.decode("ascii").rstrip(".")},
                ) as response:
                    if not response.is_success:
                        raise WebhookDeliveryError(f"Webhook returned HTTP {response.status_code}.")
                    return
            except (httpx.ConnectError, httpx.ConnectTimeout):
                # Try another validated address only if a connection could not be established.
                continue
            except httpx.HTTPError as exc:
                raise WebhookDeliveryError(f"Webhook request failed ({type(exc).__name__}).") from exc
    raise WebhookDeliveryError("Could not connect to any public address for the webhook endpoint.")


class OutboxRelayWorker:
    """Deliver events to subscribed endpoints, with at-least-once delivery and stable event IDs."""

    def __init__(self, max_attempts: int = 3) -> None:
        self.max_attempts = max(1, int(max_attempts))

    def _active_endpoints(
        self, session: Session, tenant_id: str | None
    ) -> dict[str, list[WebhookEndpoint]]:
        query = (
            select(WebhookEndpoint)
            .where(WebhookEndpoint.active.is_(True))
            .order_by(WebhookEndpoint.created_at, WebhookEndpoint.id)
        )
        if tenant_id is not None:
            query = query.where(WebhookEndpoint.tenant_id == tenant_id)
        endpoints: dict[str, list[WebhookEndpoint]] = {}
        for endpoint in session.scalars(query):
            endpoints.setdefault(endpoint.tenant_id, []).append(endpoint)
        return endpoints

    def _subscribers(self, endpoints: list[WebhookEndpoint], event_type: str) -> list[WebhookEndpoint]:
        return [
            endpoint for endpoint in endpoints
            if "*" in endpoint.subscribed_events_json or event_type in endpoint.subscribed_events_json
        ]

    def _attempt_delivery(self, event: OutboxEvent, subscribers: list[WebhookEndpoint]) -> None:
        event.attempt_count += 1
        body = _encode_payload(event.payload_json)
        signatures = dict(event.delivery_signatures_json or {})
        failures = []
        for endpoint in subscribers:
            if endpoint.id in signatures:
                continue
            signature = _sign_body(body, endpoint.hmac_secret)
            try:
                _send_webhook(endpoint, event, body, signature)
            except WebhookDeliveryError as exc:
                failures.append(f"{endpoint.id}: {exc}")
            else:
                signatures[endpoint.id] = signature

        event.delivery_signatures_json = signatures
        if failures:
            event.last_error = "; ".join(failures)
            event.dead_lettered = event.attempt_count >= self.max_attempts
            return

        event.signature_hmac = signatures[subscribers[0].id]
        event.published_at = datetime.now(UTC)
        event.published = True
        event.dead_lettered = False
        event.last_error = None

    def relay_batch(
        self, session: Session, batch_size: int = 50, *, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Claim eligible outbox events without counting unsubscribed events as deliveries."""
        endpoints = self._active_endpoints(session, tenant_id)
        eligible = []
        for namespace, tenant_endpoints in endpoints.items():
            event_types = {name for endpoint in tenant_endpoints for name in endpoint.subscribed_events_json}
            if "*" in event_types:
                eligible.append(OutboxEvent.tenant_id == namespace)
            elif event_types:
                eligible.append(and_(OutboxEvent.tenant_id == namespace, OutboxEvent.event_type.in_(event_types)))
        if not eligible:
            return []

        query = (
            select(OutboxEvent)
            .where(OutboxEvent.published.is_(False), OutboxEvent.dead_lettered.is_(False), or_(*eligible))
            .order_by(OutboxEvent.id)
            .limit(batch_size)
            .execution_options(populate_existing=True)
        )
        if session.get_bind().dialect.name == "postgresql":
            query = query.with_for_update(skip_locked=True)

        delivered = []
        for event in session.scalars(query).all():
            self._attempt_delivery(event, self._subscribers(endpoints[event.tenant_id], event.event_type))
            if event.published:
                delivered.append(
                    {
                        "id": event.id,
                        "tenant_id": event.tenant_id,
                        "event_type": event.event_type,
                        "aggregate_id": event.aggregate_id,
                        "signature_hmac": event.signature_hmac,
                        "payload": event.payload_json,
                    }
                )

        session.flush()
        return delivered

    def replay_dead_letter(
        self, session: Session, event_id: int, *, tenant_id: str | None = None
    ) -> dict[str, Any]:
        """Retry delivery and keep failed replays dead-lettered."""
        query = select(OutboxEvent).where(OutboxEvent.id == event_id).execution_options(populate_existing=True)
        if tenant_id is not None:
            query = query.where(OutboxEvent.tenant_id == tenant_id)
        if session.get_bind().dialect.name == "postgresql":
            query = query.with_for_update()
        event = session.scalars(query).one_or_none()
        if event is None:
            raise ValueError(f"Outbox event {event_id} not found.")
        if not event.dead_lettered:
            raise ValueError(f"Outbox event {event_id} is not dead-lettered.")

        endpoints = self._active_endpoints(session, event.tenant_id)
        subscribers = self._subscribers(endpoints.get(event.tenant_id, []), event.event_type)
        if not subscribers:
            raise ValueError(f"Outbox event {event_id} has no active subscribers.")
        self._attempt_delivery(event, subscribers)
        if not event.published:
            event.dead_lettered = True
        session.flush()
        return {
            "id": event.id,
            "tenant_id": event.tenant_id,
            "event_type": event.event_type,
            "published": event.published,
            "signature_hmac": event.signature_hmac,
            **({"last_error": event.last_error} if not event.published else {}),
        }
