"""Tenant-scoped Stripe-style idempotency state machine with atomic claim, payload hashing & TTL purge."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from fintech_engine.db.models import IdempotencyKey


class IdempotencyError(Exception):
    """Base error for idempotency violations."""


class IdempotencyPayloadMismatchError(IdempotencyError):
    """Raised when an existing Idempotency-Key is reused with a different request payload (HTTP 422)."""


class IdempotencyInProgressError(IdempotencyError):
    """Raised when an identical request is currently in-flight under an active lease (HTTP 409)."""


@dataclass
class IdempotencyClaimResult:
    acquired: bool
    replayed: bool
    http_status: int | None = None
    response_body: dict[str, Any] | None = None
    recovery_point: str = "STARTED"


def compute_request_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def scoped_journal_idem_key(tenant_id: str, key: str) -> str:
    """Namespaced idempotency key stored on journal_entries to avoid cross-tenant collisions."""
    return f"{tenant_id}:{key}"


def claim_idempotency_key(
    session: Session,
    key: str,
    request_payload: dict[str, Any],
    lock_ttl_seconds: int = 30,
    tenant_id: str = "default",
) -> IdempotencyClaimResult:
    """Atomically claim `(tenant_id, key)` via INSERT ... ON CONFLICT DO NOTHING RETURNING."""
    now = datetime.now(UTC)
    locked_until = now + timedelta(seconds=lock_ttl_seconds)
    req_hash = compute_request_hash(request_payload)

    bind = session.get_bind()
    dialect = bind.dialect.name if bind is not None else "postgresql"
    values = {
        "tenant_id": tenant_id,
        "key": key,
        "request_hash": req_hash,
        "status": "IN_PROGRESS",
        "recovery_point": "STARTED",
        "locked_until": locked_until,
        "created_at": now,
        "updated_at": now,
    }

    if dialect == "postgresql":
        stmt = (
            pg_insert(IdempotencyKey)
            .values(**values)
            .on_conflict_do_nothing(index_elements=["tenant_id", "key"])
            .returning(IdempotencyKey.key)
        )
    elif dialect == "sqlite":
        stmt = (
            sqlite_insert(IdempotencyKey)
            .values(**values)
            .on_conflict_do_nothing(index_elements=["tenant_id", "key"])
            .returning(IdempotencyKey.key)
        )
    else:
        stmt = None

    if stmt is not None:
        inserted = session.execute(stmt).scalar_one_or_none()
        if inserted is not None:
            return IdempotencyClaimResult(acquired=True, replayed=False, recovery_point="STARTED")

    q = (
        select(IdempotencyKey)
        .where(IdempotencyKey.tenant_id == tenant_id, IdempotencyKey.key == key)
        .execution_options(populate_existing=True)
    )
    if dialect == "postgresql":
        q = q.with_for_update()
    existing = session.execute(q).scalar_one()

    if existing.request_hash != req_hash:
        raise IdempotencyPayloadMismatchError(
            f"Idempotency-Key '{key}' was already used with a different request payload."
        )

    if existing.status == "COMPLETED":
        return IdempotencyClaimResult(
            acquired=False,
            replayed=True,
            http_status=existing.http_status or 200,
            response_body=existing.response_body or {},
            recovery_point=existing.recovery_point,
        )

    existing_locked_until = existing.locked_until
    if existing_locked_until.tzinfo is None:
        existing_locked_until = existing_locked_until.replace(tzinfo=UTC)

    if existing.status == "IN_PROGRESS" and existing_locked_until > now:
        raise IdempotencyInProgressError(
            f"Request with Idempotency-Key '{key}' is currently in progress. Retry shortly."
        )

    existing.status = "IN_PROGRESS"
    existing.locked_until = locked_until
    existing.updated_at = now
    session.flush()
    return IdempotencyClaimResult(
        acquired=True,
        replayed=False,
        recovery_point=existing.recovery_point,
    )


def complete_idempotency_key(
    session: Session,
    key: str,
    http_status: int,
    response_body: dict[str, Any],
    recovery_point: str = "POSTED",
    tenant_id: str = "default",
) -> None:
    row = session.get(IdempotencyKey, (tenant_id, key))
    if row is None:
        return
    row.status = "COMPLETED"
    row.recovery_point = recovery_point
    row.http_status = int(http_status)
    row.response_body = response_body
    row.updated_at = datetime.now(UTC)
    session.flush()


def fail_idempotency_key(
    session: Session,
    key: str,
    http_status: int,
    error_body: dict[str, Any],
    tenant_id: str = "default",
) -> None:
    row = session.get(IdempotencyKey, (tenant_id, key))
    if row is None:
        return
    row.status = "FAILED"
    row.http_status = int(http_status)
    row.response_body = error_body
    row.locked_until = datetime.now(UTC)
    row.updated_at = datetime.now(UTC)
    session.flush()


def purge_expired_idempotency_keys(session: Session, retention_hours: int = 72) -> int:
    """Retention cleanup preventing unbounded growth of the idempotency_keys table."""
    cutoff = datetime.now(UTC) - timedelta(hours=retention_hours)
    res = session.execute(
        delete(IdempotencyKey).where(
            IdempotencyKey.status.in_(["COMPLETED", "FAILED"]),
            IdempotencyKey.updated_at < cutoff,
        )
    )
    return int(res.rowcount or 0)
