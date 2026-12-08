"""Dedicated SaaS background maintenance worker (outbox relay, hold expiry, idempotency purge, reconciliation)."""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import select

from fintech_engine.config import EngineConfig, load_config
from fintech_engine.db.models import Tenant
from fintech_engine.db.session import create_db_engine, create_session_factory, session_scope
from fintech_engine.ledger.idempotency import purge_expired_idempotency_keys
from fintech_engine.ledger.outbox import OutboxRelayWorker
from fintech_engine.ledger.reconcile import create_merkle_checkpoint, run_reconciliation
from fintech_engine.ledger.service import LedgerService
from fintech_engine.saas.control_plane import make_tenant_namespace

logger = logging.getLogger(__name__)


def run_worker_cycle(config: EngineConfig | None = None, checkpoint: bool = True) -> dict[str, Any]:
    """Execute one full maintenance sweep across `default` and every registered B2B tenant namespace."""
    cfg = config or load_config()
    engine = create_db_engine(cfg.database)
    factory = create_session_factory(engine)
    ledger = LedgerService(cfg.ledger)
    outbox = OutboxRelayWorker()

    # Discover all active tenant namespaces (default + each tenant's sandbox & live namespaces)
    namespaces = ["default"]
    with session_scope(factory, tenant_id="__system__") as s:
        tenants = list(s.execute(select(Tenant).where(Tenant.status == "ACTIVE")).scalars().all())
        for t in tenants:
            namespaces.append(make_tenant_namespace(t.id, "sandbox"))
            namespaces.append(make_tenant_namespace(t.id, "live"))

    summary: dict[str, Any] = {"namespaces": {}, "purged_idempotency_keys": 0}
    with session_scope(factory, tenant_id="__system__") as s:
        summary["purged_idempotency_keys"] = purge_expired_idempotency_keys(s, retention_hours=72)

    for ns in namespaces:
        with session_scope(factory, tenant_id=ns) as s:
            relayed = outbox.relay_batch(s, batch_size=100, tenant_id=ns)

        with session_scope(factory, tenant_id=ns) as s:
            expired = ledger.expire_stale_holds(s, limit=100)
            rec = run_reconciliation(s)
            cp = create_merkle_checkpoint(s, tenant_id=ns) if (checkpoint and rec.total_ledger_lines > 0) else None
            summary["namespaces"][ns] = {
                "relayed_outbox": len(relayed),
                "expired_holds": len(expired),
                "reconciliation_passed": rec.passed,
                "trial_balance": rec.trial_balance_by_currency,
                "checkpoint_id": cp.id if cp is not None else None,
            }
            if not rec.passed:
                logger.error("RECONCILIATION DRIFT ALERT for namespace %s: %s", ns, rec.to_dict())

    engine.dispose()
    return summary
