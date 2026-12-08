"""Multi-Tenant B2B SaaS Payments Ledger + Hybrid Rules/ONNX Fraud Gateway (PostgreSQL RLS Enforced)."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import PlainTextResponse
from sqlalchemy import select, text

from fintech_engine.api.auth import (
    CallerPrincipal,
    RBACAuthorizer,
    assert_account_ownership,
    assert_can_backdate,
)
from fintech_engine.api.schemas import (
    AccountResponse,
    CardScoreRequest,
    ChargebackRequest,
    CreateAccountRequest,
    CreateFXQuoteRequest,
    CreateMandateRequest,
    CreateTenantRequest,
    CreateUserAccountsResponse,
    DepositRequest,
    FXTransferRequest,
    HoldCaptureRequest,
    HoldReleaseRequest,
    RegisterWebhookRequest,
    RiskSummaryResponse,
    RotateAPIKeyRequest,
    SimulateRiskPolicyRequest,
    TransferRequest,
    TransferResponse,
    UpdateRiskPolicyRequest,
)
from fintech_engine.config import EngineConfig, RulesConfig, load_config
from fintech_engine.db.models import (
    Account,
    AuditLog,
    Hold,
    RiskAssessment,
    SpendingMandate,
    WebhookEndpoint,
)
from fintech_engine.db.session import create_db_engine, create_session_factory, session_scope
from fintech_engine.fraud.drift import evaluate_drift_report
from fintech_engine.fraud.features import build_card_feature_vector, build_ledger_feature_vector
from fintech_engine.fraud.rules import RulesEngine
from fintech_engine.fraud.scorer import RiskDecision, RiskScorer
from fintech_engine.fraud.velocity import VelocityStore
from fintech_engine.ledger.fx import FXQuoteError, FXQuoteService
from fintech_engine.ledger.idempotency import (
    IdempotencyInProgressError,
    IdempotencyPayloadMismatchError,
    claim_idempotency_key,
    complete_idempotency_key,
    fail_idempotency_key,
    scoped_journal_idem_key,
)
from fintech_engine.ledger.outbox import OutboxRelayWorker
from fintech_engine.ledger.reconcile import (
    build_merkle_inclusion_proof,
    create_merkle_checkpoint,
    run_reconciliation,
)
from fintech_engine.ledger.service import (
    AccountStateError,
    DailyLimitExceededError,
    HoldStateError,
    InsufficientFundsError,
    LedgerError,
    LedgerService,
    MandateViolationError,
    user_held_code,
)
from fintech_engine.saas.control_plane import TenantControlPlane, record_audit_log, record_usage
from fintech_engine.saas.simulator import simulate_risk_policy


def _acct_to_schema(a: Account) -> AccountResponse:
    return AccountResponse(
        id=a.id,
        code=a.code,
        owner_id=a.owner_id,
        account_type=a.account_type,
        currency=a.currency,
        allow_negative=a.allow_negative,
        status=a.status,
        balance_minor=a.balance_minor,
    )


def create_app(config: EngineConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    cfg.assert_production_safe()

    engine = create_db_engine(cfg.database)
    session_factory = create_session_factory(engine)
    ledger = LedgerService(cfg.ledger)
    fx_quotes = FXQuoteService(cfg.ledger)
    velocity = VelocityStore(cfg.velocity)
    rules = RulesEngine(cfg.rules)
    scorer = RiskScorer(cfg.fraud)
    auth = RBACAuthorizer(cfg.auth, session_factory=session_factory)
    outbox_worker = OutboxRelayWorker()
    control_plane = TenantControlPlane()

    with session_scope(session_factory, tenant_id="default") as s:
        ledger.bootstrap_system_accounts(s, cfg.ledger.default_currency, tenant_id="default")

    app = FastAPI(
        title="FinTech B2B SaaS Ledger & Millisecond Fraud Engine",
        version="0.4.0",
    )
    app.state.config = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.ledger = ledger
    app.state.fx_quotes = fx_quotes
    app.state.velocity = velocity
    app.state.rules = rules
    app.state.scorer = scorer
    app.state.auth = auth
    app.state.outbox_worker = outbox_worker
    app.state.control_plane = control_plane
    app.state.metrics = {
        "transfers_total": {"POSTED": 0, "HELD": 0, "DECLINED": 0},
        "idempotency_replays_total": 0,
        "risk_latency_ms_sum": 0.0,
        "risk_latency_ms_count": 0,
        "cached_reconciliation_drift_minor": 0,
        "cached_ledger_lines_total": 0,
    }

    # -----------------------------------------------------------------------
    # Health & O(1) Prometheus Observability
    # -----------------------------------------------------------------------

    @app.get("/health")
    @app.get("/health/live")
    def health_live() -> dict[str, Any]:
        return {
            "status": "ok",
            "environment": cfg.environment,
            "db_dialect": engine.dialect.name,
            "loaded_models": list(scorer.profiles.keys()),
            "rules_version": cfg.rules.version,
            "fee_shards": cfg.ledger.fee_shard_count,
            "rbac_enforced": cfg.auth.require_auth,
            "rls_enabled": engine.dialect.name == "postgresql",
            "circuit_breaker_state": scorer.circuit_breaker_state,
        }

    @app.get("/health/ready")
    def health_ready() -> dict[str, Any]:
        try:
            with session_scope(session_factory, tenant_id="__system__") as s:
                s.execute(text("SELECT 1"))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Database not ready: {exc}") from exc
        if cfg.fraud.ledger_model_name not in scorer.profiles:
            raise HTTPException(status_code=503, detail="Primary fraud model not loaded.")
        return {
            "status": "ready",
            "db_ok": True,
            "loaded_models": list(scorer.profiles.keys()),
            "circuit_breaker_state": scorer.circuit_breaker_state,
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics(
        _principal: CallerPrincipal = Depends(auth.dependency("ledger:audit")),
    ) -> str:
        cb_map = {"CLOSED": 0, "HALF_OPEN": 1, "OPEN": 2}
        m = app.state.metrics
        lines = [
            "# HELP fintech_transfers_total Total processed transfer requests by outcome.",
            "# TYPE fintech_transfers_total counter",
            f'fintech_transfers_total{{status="POSTED"}} {m["transfers_total"]["POSTED"]}',
            f'fintech_transfers_total{{status="HELD"}} {m["transfers_total"]["HELD"]}',
            f'fintech_transfers_total{{status="DECLINED"}} {m["transfers_total"]["DECLINED"]}',
            "# HELP fintech_idempotency_replays_total Total idempotent cache replays served.",
            "# TYPE fintech_idempotency_replays_total counter",
            f'fintech_idempotency_replays_total {m["idempotency_replays_total"]}',
            "# HELP fintech_risk_scoring_latency_ms_sum Sum of risk scoring latencies in milliseconds.",
            "# TYPE fintech_risk_scoring_latency_ms_sum counter",
            f'fintech_risk_scoring_latency_ms_sum {m["risk_latency_ms_sum"]:.4f}',
            "# HELP fintech_risk_scoring_latency_ms_count Number of risk scoring evaluations.",
            "# TYPE fintech_risk_scoring_latency_ms_count counter",
            f'fintech_risk_scoring_latency_ms_count {m["risk_latency_ms_count"]}',
            "# HELP fintech_circuit_breaker_state Circuit breaker state (0=CLOSED, 1=HALF_OPEN, 2=OPEN).",
            "# TYPE fintech_circuit_breaker_state gauge",
            f'fintech_circuit_breaker_state {cb_map.get(scorer.circuit_breaker_state, 0)}',
            "# HELP fintech_reconciliation_drift_minor Cached absolute ledger drift in minor units (MUST be 0).",
            "# TYPE fintech_reconciliation_drift_minor gauge",
            f'fintech_reconciliation_drift_minor {m["cached_reconciliation_drift_minor"]}',
            "# HELP fintech_ledger_lines_total Cached total immutable append-only ledger lines.",
            "# TYPE fintech_ledger_lines_total gauge",
            f'fintech_ledger_lines_total {m["cached_ledger_lines_total"]}',
            "",
        ]
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # B2B SaaS Control Plane Endpoints
    # -----------------------------------------------------------------------

    @app.post("/v1/saas/tenants", status_code=201)
    def onboard_tenant(
        req: CreateTenantRequest,
        principal: CallerPrincipal = Depends(auth.dependency("platform:admin")),
    ) -> dict[str, Any]:
        with session_scope(session_factory, tenant_id="__system__") as s:
            created = control_plane.create_tenant(
                s, name=req.name, plan_tier=req.plan_tier, actor_key_id=principal.key_id
            )
            # Bootstrap isolated system accounts for both sandbox and live RLS namespaces
            for ns in (created["sandbox_namespace"], created["live_namespace"]):
                ledger.bootstrap_system_accounts(s, cfg.ledger.default_currency, tenant_id=ns)
            return created

    @app.post("/v1/saas/api-keys/rotate")
    def rotate_api_key_endpoint(
        req: RotateAPIKeyRequest,
        principal: CallerPrincipal = Depends(auth.dependency("saas:manage")),
    ) -> dict[str, Any]:
        if principal.org_id is None:
            raise HTTPException(status_code=400, detail="Requires a DB-issued B2B tenant API key.")
        try:
            with session_scope(session_factory, tenant_id="__system__") as s:
                return control_plane.rotate_api_key(
                    s,
                    tenant_id=principal.org_id,
                    old_key_id=req.old_key_id,
                    grace_hours=req.grace_hours,
                    actor_key_id=principal.key_id,
                )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/saas/api-keys/{key_id}/revoke")
    def revoke_api_key_endpoint(
        key_id: str,
        principal: CallerPrincipal = Depends(auth.dependency("saas:manage")),
    ) -> dict[str, Any]:
        if principal.org_id is None:
            raise HTTPException(status_code=400, detail="Requires a DB-issued B2B tenant API key.")
        try:
            with session_scope(session_factory, tenant_id="__system__") as s:
                return control_plane.revoke_api_key(
                    s, tenant_id=principal.org_id, key_id=key_id, actor_key_id=principal.key_id
                )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/saas/risk-policy")
    def get_risk_policy_endpoint(
        principal: CallerPrincipal = Depends(auth.dependency("risk_ops:review")),
    ) -> dict[str, Any]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            pol = control_plane.get_risk_policy(s, principal.rls_tenant_id)
            if pol is None:
                return {
                    "tenant_ns": principal.rls_tenant_id,
                    "shadow_mode": False,
                    "t_low": cfg.fraud.t_low,
                    "t_high": cfg.fraud.t_high,
                    "fee_bps": cfg.ledger.platform_fee_bps,
                }
            return {
                "tenant_ns": pol.tenant_ns,
                "mode": pol.mode,
                "shadow_mode": pol.shadow_mode,
                "t_low": pol.t_low,
                "t_high": pol.t_high,
                "fee_bps": pol.fee_bps,
                "daily_outbound_limit_minor": pol.daily_outbound_limit_minor,
                "hard_velocity_1m_limit": pol.hard_velocity_1m_limit,
                "mule_ring_unique_senders_1h_limit": pol.mule_ring_unique_senders_1h_limit,
                "blocklisted_owners_json": pol.blocklisted_owners_json,
                "allowlisted_owners_json": pol.allowlisted_owners_json,
            }

    @app.put("/v1/saas/risk-policy")
    def update_risk_policy_endpoint(
        req: UpdateRiskPolicyRequest,
        principal: CallerPrincipal = Depends(auth.dependency("risk_ops:review")),
    ) -> dict[str, Any]:
        try:
            with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
                pol = control_plane.update_risk_policy(
                    s,
                    tenant_ns=principal.rls_tenant_id,
                    updates=req.model_dump(exclude_none=True),
                    actor_key_id=principal.key_id,
                )
                return {
                    "tenant_ns": pol.tenant_ns,
                    "shadow_mode": pol.shadow_mode,
                    "t_low": pol.t_low,
                    "t_high": pol.t_high,
                    "fee_bps": pol.fee_bps,
                    "daily_outbound_limit_minor": pol.daily_outbound_limit_minor,
                }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/saas/risk-policy/simulate")
    def simulate_risk_policy_endpoint(
        req: SimulateRiskPolicyRequest,
        principal: CallerPrincipal = Depends(auth.dependency("risk_ops:review")),
    ) -> dict[str, Any]:
        try:
            with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
                policy = control_plane.get_risk_policy(s, principal.rls_tenant_id)
                default_velocity = policy.hard_velocity_1m_limit if policy else cfg.rules.hard_velocity_1m_limit
                default_mule = (
                    policy.mule_ring_unique_senders_1h_limit if policy else cfg.rules.mule_ring_unique_senders_1h_limit
                )
                return simulate_risk_policy(
                    s,
                    t_low=req.t_low,
                    t_high=req.t_high,
                    hard_velocity_1m_limit=req.hard_velocity_1m_limit or default_velocity,
                    mule_ring_unique_senders_1h_limit=req.mule_ring_unique_senders_1h_limit or default_mule,
                    model_profile=cfg.fraud.ledger_model_name,
                    tenant_id=principal.rls_tenant_id,
                    lookback_days=req.lookback_days,
                    limit=req.limit,
                    false_positive_friction_minor=(
                        req.false_positive_friction_minor
                        if req.false_positive_friction_minor is not None
                        else cfg.fraud.false_positive_friction_minor
                    ),
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/saas/webhooks", status_code=201)
    def register_webhook_endpoint(
        req: RegisterWebhookRequest,
        principal: CallerPrincipal = Depends(auth.dependency("saas:manage")),
    ) -> dict[str, Any]:
        try:
            with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
                return control_plane.register_webhook(
                    s,
                    tenant_ns=principal.rls_tenant_id,
                    url=req.url,
                    subscribed_events=req.subscribed_events,
                    actor_key_id=principal.key_id,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/saas/webhooks")
    def list_webhooks_endpoint(
        principal: CallerPrincipal = Depends(auth.dependency("saas:manage")),
    ) -> list[dict[str, Any]]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            eps = list(s.execute(select(WebhookEndpoint).order_by(WebhookEndpoint.created_at.desc())).scalars().all())
            return [
                {
                    "endpoint_id": e.id,
                    "url": e.url,
                    "active": e.active,
                    "subscribed_events": e.subscribed_events_json,
                    "consecutive_failures": e.consecutive_failures,
                }
                for e in eps
            ]

    @app.post("/v1/saas/outbox/{event_id}/replay-dlq")
    def replay_dlq_endpoint(
        event_id: int,
        response: Response,
        principal: CallerPrincipal = Depends(auth.dependency("ledger:audit")),
    ) -> dict[str, Any]:
        try:
            with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
                result = outbox_worker.replay_dead_letter(s, event_id=event_id, tenant_id=principal.rls_tenant_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not result["published"]:
            response.status_code = 502
        return result

    @app.get("/v1/saas/usage")
    def get_usage_endpoint(
        principal: CallerPrincipal = Depends(auth.dependency("ledger:audit")),
    ) -> dict[str, Any]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            return control_plane.get_usage_summary(s, principal.rls_tenant_id)

    @app.get("/v1/saas/audit-logs")
    def get_audit_logs_endpoint(
        limit: int = 50,
        principal: CallerPrincipal = Depends(auth.dependency("ledger:audit")),
    ) -> list[dict[str, Any]]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            rows = list(
                s.execute(select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)).scalars().all()
            )
            return [
                {
                    "id": r.id,
                    "actor_key_id": r.actor_key_id,
                    "action": r.action,
                    "resource_type": r.resource_type,
                    "resource_id": r.resource_id,
                    "details": r.details_json,
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ]

    # -----------------------------------------------------------------------
    # Tenant-Isolated Core Payments & Risk Endpoints (RLS Enforced)
    # -----------------------------------------------------------------------

    @app.post("/v1/accounts", response_model=CreateUserAccountsResponse, status_code=201)
    def create_accounts(
        req: CreateAccountRequest,
        principal: CallerPrincipal = Depends(auth.dependency("payments:write")),
    ) -> CreateUserAccountsResponse:
        assert_account_ownership(principal, req.owner_id)
        ns = principal.rls_tenant_id
        with session_scope(session_factory, tenant_id=ns) as s:
            ledger.bootstrap_system_accounts(s, req.currency, tenant_id=ns)
            avail, held = ledger.create_user_accounts(s, owner_id=req.owner_id, currency=req.currency, tenant_id=ns)
            return CreateUserAccountsResponse(
                available_account=_acct_to_schema(avail),
                held_account=_acct_to_schema(held),
            )

    @app.get("/v1/accounts/{account_id}", response_model=AccountResponse)
    def get_account(
        account_id: str,
        principal: CallerPrincipal = Depends(auth.dependency("payments:read")),
    ) -> AccountResponse:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            acct = s.get(Account, account_id)
            if acct is None:
                raise HTTPException(status_code=404, detail=f"Account {account_id} not found.")
            assert_account_ownership(principal, acct.owner_id)
            return _acct_to_schema(acct)

    @app.get("/v1/accounts/{account_id}/balance-as-of")
    def get_balance_as_of(
        account_id: str,
        effective_at: datetime,
        principal: CallerPrincipal = Depends(auth.dependency("ledger:audit")),
    ) -> dict[str, Any]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            acct = s.get(Account, account_id)
            if acct is None:
                raise HTTPException(status_code=404, detail=f"Account {account_id} not found.")
            bal = ledger.get_balance_as_of(s, account_id, effective_at)
            return {
                "account_id": account_id,
                "currency": acct.currency,
                "effective_at": effective_at.isoformat(),
                "balance_minor_as_of": bal,
            }

    @app.post("/v1/deposits", status_code=201)
    def post_deposit(
        req: DepositRequest,
        response: Response,
        idempotency_key: str = Header(..., alias="Idempotency-Key"),
        principal: CallerPrincipal = Depends(auth.dependency("treasury:funding")),
    ) -> dict[str, Any]:
        assert_can_backdate(principal, req.effective_at)
        payload = req.model_dump(mode="json")
        tenant = principal.tenant_id
        ns = principal.rls_tenant_id
        try:
            with session_scope(session_factory, tenant_id=ns) as s:
                claim = claim_idempotency_key(
                    s,
                    key=idempotency_key,
                    request_payload=payload,
                    lock_ttl_seconds=cfg.ledger.idempotency_lock_ttl_seconds,
                    tenant_id=tenant,
                )
        except IdempotencyPayloadMismatchError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except IdempotencyInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc), headers={"Retry-After": "1"}) from exc

        if claim.replayed:
            app.state.metrics["idempotency_replays_total"] += 1
            response.headers["Idempotent-Replayed"] = "true"
            response.status_code = claim.http_status or 201
            return claim.response_body or {}

        try:
            with session_scope(session_factory, tenant_id=ns) as s:
                entry = ledger.deposit(
                    s,
                    destination_account_id=req.destination_account_id,
                    amount_minor=req.amount_minor,
                    currency=req.currency,
                    idempotency_key=scoped_journal_idem_key(tenant, idempotency_key),
                    effective_at=req.effective_at,
                    description=req.description,
                    tenant_id=ns,
                )
                body = {
                    "status": "POSTED",
                    "journal_entry_id": entry.id,
                    "currency": entry.currency,
                    "amount_minor": req.amount_minor,
                    "idempotency_key": idempotency_key,
                }
                complete_idempotency_key(s, idempotency_key, 201, body, tenant_id=tenant)
                return body
        except (AccountStateError, LedgerError) as exc:
            with session_scope(session_factory, tenant_id=ns) as s:
                fail_idempotency_key(s, idempotency_key, 400, {"detail": str(exc)}, tenant_id=tenant)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/fx-quotes", status_code=201)
    def create_fx_quote_endpoint(
        req: CreateFXQuoteRequest,
        principal: CallerPrincipal = Depends(auth.dependency("payments:write")),
    ) -> dict[str, Any]:
        ns = principal.rls_tenant_id
        try:
            with session_scope(session_factory, tenant_id=ns) as s:
                q = fx_quotes.create_quote(s, req.source_currency, req.destination_currency, tenant_id=ns)
                return {
                    "quote_id": q.id,
                    "source_currency": q.source_currency,
                    "destination_currency": q.destination_currency,
                    "fx_rate": q.rate_str,
                    "expires_at": q.expires_at.isoformat(),
                }
        except FXQuoteError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/fx-transfers", status_code=201)
    def post_fx_transfer(
        req: FXTransferRequest,
        response: Response,
        idempotency_key: str = Header(..., alias="Idempotency-Key"),
        principal: CallerPrincipal = Depends(auth.dependency("payments:write")),
    ) -> dict[str, Any]:
        assert_can_backdate(principal, req.effective_at)
        payload = req.model_dump(mode="json")
        tenant = principal.tenant_id
        ns = principal.rls_tenant_id

        with session_scope(session_factory, tenant_id=ns) as s:
            src_acct = s.get(Account, req.source_account_id)
            if src_acct is None:
                raise HTTPException(status_code=404, detail=f"Account {req.source_account_id} not found.")
            assert_account_ownership(principal, src_acct.owner_id)
            fx_policy = control_plane.get_risk_policy(s, ns)

        try:
            with session_scope(session_factory, tenant_id=ns) as s:
                claim = claim_idempotency_key(
                    s,
                    key=idempotency_key,
                    request_payload=payload,
                    lock_ttl_seconds=cfg.ledger.idempotency_lock_ttl_seconds,
                    tenant_id=tenant,
                )
        except IdempotencyPayloadMismatchError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except IdempotencyInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc), headers={"Retry-After": "1"}) from exc

        if claim.replayed:
            app.state.metrics["idempotency_replays_total"] += 1
            response.headers["Idempotent-Replayed"] = "true"
            response.status_code = claim.http_status or 201
            return claim.response_body or {}

        try:
            with session_scope(session_factory, tenant_id=ns) as s:
                quote = fx_quotes.lock_and_validate_quote(
                    s,
                    quote_id=req.quote_id,
                    source_currency=req.source_currency,
                    destination_currency=req.destination_currency,
                )
                scoped_k = scoped_journal_idem_key(tenant, idempotency_key)
                entry, dst_amt = ledger.post_fx_transfer(
                    s,
                    source_account_id=req.source_account_id,
                    destination_account_id=req.destination_account_id,
                    source_amount_minor=req.source_amount_minor,
                    source_currency=req.source_currency,
                    destination_currency=req.destination_currency,
                    fx_rate=quote.rate_str,
                    daily_limit_override=(fx_policy.daily_outbound_limit_minor if fx_policy is not None else None),
                    mandate_id=req.mandate_id,
                    idempotency_key=scoped_k,
                    effective_at=req.effective_at,
                    description=req.description,
                    tenant_id=ns,
                )
                quote.used_by_entry_id = entry.id
                record_usage(s, ns, "fx_conversions", 1, idempotency_key=scoped_k)
                body = {
                    "status": "POSTED",
                    "journal_entry_id": entry.id,
                    "quote_id": quote.id,
                    "source_currency": req.source_currency.upper(),
                    "source_amount_minor": req.source_amount_minor,
                    "destination_currency": req.destination_currency.upper(),
                    "destination_amount_minor": dst_amt,
                    "fx_rate": quote.rate_str,
                    "idempotency_key": idempotency_key,
                }
                complete_idempotency_key(s, idempotency_key, 201, body, tenant_id=tenant)
                return body
        except InsufficientFundsError as exc:
            with session_scope(session_factory, tenant_id=ns) as s:
                fail_idempotency_key(s, idempotency_key, 400, {"detail": str(exc)}, tenant_id=tenant)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (FXQuoteError, AccountStateError, DailyLimitExceededError, LedgerError) as exc:
            with session_scope(session_factory, tenant_id=ns) as s:
                fail_idempotency_key(s, idempotency_key, 422, {"detail": str(exc)}, tenant_id=tenant)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/transfers", response_model=TransferResponse)
    def post_transfer(
        req: TransferRequest,
        response: Response,
        idempotency_key: str = Header(..., alias="Idempotency-Key"),
        principal: CallerPrincipal = Depends(
            auth.dependency("payments:write", alternate_scope="payments:mandate")
        ),
    ) -> TransferResponse | dict[str, Any]:
        assert_can_backdate(principal, req.effective_at)
        payload = req.model_dump(mode="json")
        tenant = principal.tenant_id
        ns = principal.rls_tenant_id
        if principal.mandate_id is not None and req.mandate_id != principal.mandate_id:
            raise HTTPException(status_code=403, detail="This API key requires its assigned mandate.")

        # Enforce BOLA ownership & load per-tenant risk policy inside RLS-scoped transaction
        with session_scope(session_factory, tenant_id=ns) as s:
            if principal.mandate_id is not None:
                mandate = s.get(SpendingMandate, principal.mandate_id)
                if mandate is None or mandate.tenant_id != ns or mandate.source_account_id != req.source_account_id:
                    raise HTTPException(status_code=403, detail="Source account is outside this API key's mandate.")
                if mandate.status == "REVOKED":
                    raise HTTPException(status_code=403, detail="This API key's mandate has been revoked.")
            src_acct = s.get(Account, req.source_account_id)
            dst_acct = s.get(Account, req.destination_account_id)
            if src_acct is None or dst_acct is None:
                missing_id = req.source_account_id if src_acct is None else req.destination_account_id
                raise HTTPException(status_code=404, detail=f"Account {missing_id} not found.")
            assert_account_ownership(principal, src_acct.owner_id)
            created = src_acct.created_at if src_acct.created_at.tzinfo else src_acct.created_at.replace(tzinfo=UTC)
            acct_age_days = max(0.0, (datetime.now(UTC) - created).total_seconds() / 86_400.0)
            sender_bal = src_acct.balance_minor
            sender_owner = src_acct.owner_id
            dest_owner = dst_acct.owner_id
            policy = control_plane.get_risk_policy(s, ns)

        try:
            with session_scope(session_factory, tenant_id=ns) as s:
                claim = claim_idempotency_key(
                    s,
                    key=idempotency_key,
                    request_payload=payload,
                    lock_ttl_seconds=cfg.ledger.idempotency_lock_ttl_seconds,
                    tenant_id=tenant,
                )
        except IdempotencyPayloadMismatchError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except IdempotencyInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc), headers={"Retry-After": "1"}) from exc

        if claim.replayed:
            app.state.metrics["idempotency_replays_total"] += 1
            response.headers["Idempotent-Replayed"] = "true"
            response.status_code = claim.http_status or 200
            return claim.response_body or {}

        scoped_key = scoped_journal_idem_key(tenant, idempotency_key)
        committed_flag = False
        vel_snap = velocity.reserve_in_flight(
            source_account_id=req.source_account_id,
            destination_account_id=req.destination_account_id,
            amount_minor=req.amount_minor,
            idempotency_key=scoped_key,
        )

        try:
            feats = build_ledger_feature_vector(
                amount_minor=req.amount_minor,
                sender_balance_minor=sender_bal,
                account_age_days=acct_age_days,
                velocity=vel_snap,
                channel=req.channel,
            )

            # Use per-tenant custom rules if tenant policy exists
            active_rules = (
                RulesEngine(
                    RulesConfig(
                        version=f"{cfg.rules.version}:{ns}",
                        blocklisted_owners=list(policy.blocklisted_owners_json),
                        allowlisted_owners=list(policy.allowlisted_owners_json),
                        hard_velocity_1m_limit=policy.hard_velocity_1m_limit,
                        mule_ring_unique_senders_1h_limit=policy.mule_ring_unique_senders_1h_limit,
                    )
                )
                if policy is not None
                else rules
            )

            t_risk_start = time.perf_counter()
            rule_eval = active_rules.evaluate(
                sender_owner=sender_owner,
                dest_owner=dest_owner,
                amount_minor=req.amount_minor,
                velocity=vel_snap,
            )

            policy_context = None
            if rule_eval.action != "PASS_TO_ML":
                rule_score = 1.0 if rule_eval.action == "DECLINE" else (0.6 if rule_eval.action == "HOLD" else 0.0)
                risk = RiskDecision(
                    model_profile="rules_engine",
                    model_version=rule_eval.rule_version,
                    threshold_version=rule_eval.rule_version,
                    risk_score=rule_score,
                    shadow_score=None,
                    decision=rule_eval.action,
                    latency_ms=(time.perf_counter() - t_risk_start) * 1000.0,
                    t_low=policy.t_low if policy else cfg.fraud.t_low,
                    t_high=policy.t_high if policy else cfg.fraud.t_high,
                    features=feats,
                    reason_codes=rule_eval.triggered_rules,
                )
                if any(
                    rule["rule_id"] in ("HARD_VELOCITY_CEILING", "MULE_RING_FAN_IN")
                    for rule in rule_eval.triggered_rules
                ):
                    policy_context = {
                        "sender_allowlisted": active_rules.is_allowlisted(sender_owner),
                        "model_score": scorer.score_for_replay(cfg.fraud.ledger_model_name, feats),
                    }
            else:
                risk = scorer.score(
                    profile_name=cfg.fraud.ledger_model_name,
                    features=feats,
                    amount_minor=req.amount_minor,
                    include_shadow=True,
                    t_low_override=(policy.t_low if policy is not None else None),
                    t_high_override=(policy.t_high if policy is not None else None),
                )

            # B2B Shadow Mode: log would-have-been HOLD/DECLINE while approving live traffic
            is_shadow = bool(policy is not None and policy.shadow_mode)
            effective_decision = risk.decision
            logged_decision = risk.decision
            if is_shadow and risk.decision in ("HOLD", "DECLINE"):
                logged_decision = f"SHADOW_{risk.decision}"
                effective_decision = "APPROVE"

            fee_bps_override = policy.fee_bps if policy is not None else None
            daily_limit_override = policy.daily_outbound_limit_minor if policy is not None else None
            assessment_id = f"ra_{uuid.uuid4().hex}"

            with session_scope(session_factory, tenant_id=ns) as s:
                entry_id: str | None = None
                hold_id: str | None = None

                if effective_decision in ("APPROVE", "FAIL_SAFE_APPROVE"):
                    entry = ledger.post_transfer(
                        s,
                        source_account_id=req.source_account_id,
                        destination_account_id=req.destination_account_id,
                        amount_minor=req.amount_minor,
                        currency=req.currency,
                        charge_fee=req.charge_fee,
                        fee_bps_override=fee_bps_override,
                        daily_limit_override=daily_limit_override,
                        mandate_id=req.mandate_id,
                        idempotency_key=scoped_key,
                        effective_at=req.effective_at,
                        description=req.description,
                        tenant_id=ns,
                        metadata={
                            "risk_score": risk.risk_score,
                            "risk_decision": logged_decision,
                            "shadow_mode": is_shadow,
                            "actor_key_id": principal.key_id,
                            **({"mandate_id": req.mandate_id} if req.mandate_id else {}),
                        },
                    )
                    entry_id = entry.id
                    tx_status = "POSTED"
                    record_usage(s, ns, "transfers_posted", 1, idempotency_key=scoped_key)
                elif effective_decision in ("HOLD", "FAIL_SAFE_HOLD"):
                    held_acct = s.execute(
                        select(Account).where(Account.tenant_id == ns, Account.code == user_held_code(sender_owner, req.currency))
                    ).scalar_one_or_none()
                    if held_acct is None:
                        _, held_acct = ledger.create_user_accounts(s, sender_owner, req.currency, tenant_id=ns)
                    entry, hold = ledger.place_hold(
                        s,
                        source_account_id=req.source_account_id,
                        held_account_id=held_acct.id,
                        destination_account_id=req.destination_account_id,
                        amount_minor=req.amount_minor,
                        currency=req.currency,
                        charge_fee=req.charge_fee,
                        fee_bps_override=fee_bps_override,
                        daily_limit_override=daily_limit_override,
                        mandate_id=req.mandate_id,
                        idempotency_key=scoped_key,
                        effective_at=req.effective_at,
                        description=f"Held by risk engine ({logged_decision})",
                        tenant_id=ns,
                        metadata={
                            "risk_score": risk.risk_score,
                            "risk_decision": logged_decision,
                            "actor_key_id": principal.key_id,
                            **({"mandate_id": req.mandate_id} if req.mandate_id else {}),
                        },
                    )
                    entry_id = entry.id
                    hold_id = hold.id
                    tx_status = "HELD"
                    record_usage(s, ns, "holds_placed", 1, idempotency_key=scoped_key)
                else:
                    tx_status = "DECLINED"

                record_usage(s, ns, "fraud_scores", 1, idempotency_key=scoped_key)
                s.add(
                    RiskAssessment(
                        id=assessment_id,
                        tenant_id=ns,
                        idempotency_key=scoped_key,
                        journal_entry_id=entry_id,
                        model_profile=risk.model_profile,
                        model_version=risk.model_version,
                        threshold_version=risk.threshold_version,
                        risk_score=risk.risk_score,
                        shadow_score=risk.shadow_score,
                        decision=logged_decision,
                        latency_ms=risk.latency_ms,
                        features_json=risk.features,
                        reason_codes_json=risk.reason_codes,
                        triggered_rules_json=rule_eval.triggered_rules,
                        policy_context_json=policy_context,
                    )
                )

                resp_obj = TransferResponse(
                    status=tx_status,
                    journal_entry_id=entry_id,
                    hold_id=hold_id,
                    currency=req.currency.upper(),
                    amount_minor=req.amount_minor,
                    idempotency_key=idempotency_key,
                    risk=RiskSummaryResponse(
                        assessment_id=assessment_id,
                        model_profile=risk.model_profile,
                        model_version=risk.model_version,
                        risk_score=risk.risk_score,
                        shadow_score=risk.shadow_score,
                        decision=logged_decision,
                        latency_ms=risk.latency_ms,
                        t_low=risk.t_low,
                        t_high=risk.t_high,
                        reason_codes=risk.reason_codes,
                        triggered_rules=rule_eval.triggered_rules,
                    ),
                )
                complete_idempotency_key(s, idempotency_key, 200, resp_obj.model_dump(mode="json"), tenant_id=tenant)

            committed_flag = True
            app.state.metrics["transfers_total"][tx_status] = app.state.metrics["transfers_total"].get(tx_status, 0) + 1
            app.state.metrics["risk_latency_ms_sum"] += float(risk.latency_ms)
            app.state.metrics["risk_latency_ms_count"] += 1
            velocity.record_event(
                source_account_id=req.source_account_id,
                destination_account_id=req.destination_account_id,
                amount_minor=req.amount_minor,
                idempotency_key=scoped_key,
            )
            return resp_obj

        except InsufficientFundsError as exc:
            with session_scope(session_factory, tenant_id=ns) as s:
                fail_idempotency_key(s, idempotency_key, 400, {"detail": str(exc)}, tenant_id=tenant)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (AccountStateError, DailyLimitExceededError, LedgerError) as exc:
            with session_scope(session_factory, tenant_id=ns) as s:
                fail_idempotency_key(s, idempotency_key, 422, {"detail": str(exc)}, tenant_id=tenant)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            if not committed_flag:
                velocity.release_in_flight(
                    req.source_account_id, req.destination_account_id, scoped_key, committed=False
                )

    @app.post("/v1/holds/{hold_id}/capture")
    def capture_hold_endpoint(
        hold_id: str,
        req: HoldCaptureRequest | None = None,
        principal: CallerPrincipal = Depends(auth.dependency("risk_ops:review")),
    ) -> dict[str, Any]:
        try:
            with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
                entry, hold = ledger.capture_hold(
                    s,
                    hold_id=hold_id,
                    capture_amount_minor=(req.capture_amount_minor if req else None),
                    description=(req.reason if req else "Hold captured"),
                )
                return {
                    "hold_id": hold.id,
                    "status": hold.status,
                    "resolution_entry_id": entry.id,
                    "authorized_amount_minor": hold.amount_minor,
                    "captured_amount_minor": hold.captured_amount_minor,
                    "released_remainder_minor": hold.amount_minor - hold.captured_amount_minor,
                }
        except HoldStateError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/v1/holds/{hold_id}/release")
    def release_hold_endpoint(
        hold_id: str,
        req: HoldReleaseRequest | None = None,
        principal: CallerPrincipal = Depends(auth.dependency("risk_ops:review")),
    ) -> dict[str, Any]:
        try:
            with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
                entry, hold = ledger.release_hold(
                    s,
                    hold_id=hold_id,
                    confirmed_fraud=bool(req.confirmed_fraud if req else False),
                    description=(req.reason if req else "Hold released"),
                )
                return {
                    "hold_id": hold.id,
                    "status": hold.status,
                    "resolution_entry_id": entry.id,
                    "amount_minor": hold.amount_minor,
                }
        except HoldStateError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/v1/holds/expire")
    def expire_holds_endpoint(
        principal: CallerPrincipal = Depends(auth.dependency("risk_ops:review")),
    ) -> dict[str, Any]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            expired_ids = ledger.expire_stale_holds(s)
            return {"expired_count": len(expired_ids), "expired_hold_ids": expired_ids}

    @app.post("/v1/entries/{entry_id}/chargeback")
    def chargeback_endpoint(
        entry_id: str,
        req: ChargebackRequest,
        principal: CallerPrincipal = Depends(auth.dependency("risk_ops:review")),
    ) -> dict[str, Any]:
        try:
            with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
                rev = ledger.reverse_or_chargeback(
                    s, original_entry_id=entry_id, is_chargeback=True, reason=req.reason
                )
                return {"status": "CHARGED_BACK", "chargeback_entry_id": rev.id, "original_entry_id": entry_id}
        except LedgerError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/score/card", response_model=RiskSummaryResponse)
    def score_card_endpoint(
        req: CardScoreRequest,
        _principal: CallerPrincipal = Depends(auth.dependency("payments:write")),
    ) -> RiskSummaryResponse:
        feats = build_card_feature_vector(req.time_seconds, req.amount, req.v_features)
        risk = scorer.score(
            profile_name=cfg.fraud.card_model_name,
            features=feats,
            amount_minor=int(round(req.amount * 100)),
            force_explain=req.force_explain,
            include_shadow=True,
        )
        return RiskSummaryResponse(
            assessment_id=f"card_{uuid.uuid4().hex}",
            model_profile=risk.model_profile,
            model_version=risk.model_version,
            risk_score=risk.risk_score,
            shadow_score=risk.shadow_score,
            decision=risk.decision,
            latency_ms=risk.latency_ms,
            t_low=risk.t_low,
            t_high=risk.t_high,
            reason_codes=risk.reason_codes,
        )

    @app.get("/v1/reconcile")
    def reconcile_endpoint(
        principal: CallerPrincipal = Depends(auth.dependency("ledger:audit")),
    ) -> dict[str, Any]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            rec = run_reconciliation(s)
        drift = sum(abs(v) for v in rec.trial_balance_by_currency.values()) + sum(
            abs(m["drift_minor"]) for m in rec.mismatched_accounts
        )
        app.state.metrics["cached_reconciliation_drift_minor"] = drift
        app.state.metrics["cached_ledger_lines_total"] = rec.total_ledger_lines
        return rec.to_dict()

    @app.post("/v1/reconcile/checkpoint")
    def create_checkpoint_endpoint(
        principal: CallerPrincipal = Depends(auth.dependency("ledger:audit")),
    ) -> dict[str, Any]:
        ns = principal.rls_tenant_id
        with session_scope(session_factory, tenant_id=ns) as s:
            cp = create_merkle_checkpoint(s, tenant_id=ns)
            if cp is None:
                return {"status": "EMPTY_LEDGER"}
            return {
                "checkpoint_id": cp.id,
                "entry_count": cp.entry_count,
                "last_entry_id": cp.last_entry_id,
                "merkle_root": cp.merkle_root,
            }

    @app.get("/v1/entries/{entry_id}/proof")
    def get_merkle_proof_endpoint(
        entry_id: str,
        checkpoint_id: int | None = None,
        principal: CallerPrincipal = Depends(auth.dependency("ledger:audit")),
    ) -> dict[str, Any]:
        try:
            with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
                return build_merkle_inclusion_proof(s, entry_id=entry_id, checkpoint_id=checkpoint_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    # -----------------------------------------------------------------------
    # AI-Agent Scoped Spending Mandates (Atomic FOR UPDATE Budget Guardrails)
    # -----------------------------------------------------------------------

    def _mandate_to_dict(m: SpendingMandate) -> dict[str, Any]:
        return {
            "mandate_id": m.id,
            "agent_id": m.agent_id,
            "source_account_id": m.source_account_id,
            "currency": m.currency,
            "max_per_tx_minor": m.max_per_tx_minor,
            "max_daily_minor": m.max_daily_minor,
            "max_total_minor": m.max_total_minor,
            "spent_total_minor": m.spent_total_minor,
            "remaining_total_minor": max(0, m.max_total_minor - m.spent_total_minor),
            "allowed_recipient_owners": list(m.allowed_recipient_owners_json),
            "status": m.status,
            "expires_at": m.expires_at.isoformat(),
            "revoked_at": m.revoked_at.isoformat() if m.revoked_at else None,
            "created_at": m.created_at.isoformat(),
        }

    @app.post("/v1/mandates", status_code=201)
    def create_mandate_endpoint(
        req: CreateMandateRequest,
        principal: CallerPrincipal = Depends(auth.dependency("payments:write")),
    ) -> dict[str, Any]:
        ns = principal.rls_tenant_id
        try:
            with session_scope(session_factory, tenant_id=ns) as s:
                src = s.get(Account, req.source_account_id)
                if src is None:
                    raise HTTPException(status_code=404, detail=f"Account {req.source_account_id} not found.")
                assert_account_ownership(principal, src.owner_id)
                m = ledger.create_mandate(
                    s,
                    agent_id=req.agent_id,
                    source_account_id=req.source_account_id,
                    currency=req.currency,
                    max_per_tx_minor=req.max_per_tx_minor,
                    max_daily_minor=req.max_daily_minor,
                    max_total_minor=req.max_total_minor,
                    allowed_recipient_owners=req.allowed_recipient_owners,
                    expires_in_hours=req.expires_in_hours,
                    tenant_id=ns,
                )
                record_audit_log(
                    s,
                    tenant_ns=ns,
                    actor_key_id=principal.key_id,
                    action="mandate.created",
                    resource_type="spending_mandate",
                    resource_id=m.id,
                    details={
                        "agent_id": m.agent_id,
                        "source_account_id": m.source_account_id,
                        "max_total_minor": m.max_total_minor,
                    },
                )
                return _mandate_to_dict(m)
        except (AccountStateError, MandateViolationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/mandates")
    def list_mandates_endpoint(
        agent_id: str | None = None,
        status: str | None = None,
        principal: CallerPrincipal = Depends(auth.dependency("payments:read")),
    ) -> list[dict[str, Any]]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            q = select(SpendingMandate).order_by(SpendingMandate.created_at.desc()).limit(100)
            if agent_id:
                q = q.where(SpendingMandate.agent_id == agent_id)
            if status:
                q = q.where(SpendingMandate.status == status.upper())
            rows = list(s.execute(q).scalars().all())
            if principal.owner_id != "*":
                owned_ids = {
                    a.id
                    for a in s.execute(select(Account).where(Account.owner_id == principal.owner_id)).scalars().all()
                }
                rows = [m for m in rows if m.source_account_id in owned_ids]
            return [_mandate_to_dict(m) for m in rows]

    @app.post("/v1/mandates/{mandate_id}/api-key", status_code=201)
    def issue_mandate_key_endpoint(
        mandate_id: str,
        principal: CallerPrincipal = Depends(auth.dependency("payments:write")),
    ) -> dict[str, Any]:
        if principal.org_id is None:
            raise HTTPException(status_code=400, detail="Requires a DB-issued B2B tenant API key.")
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            mandate = s.get(SpendingMandate, mandate_id)
            if mandate is None or mandate.tenant_id != principal.rls_tenant_id:
                raise HTTPException(status_code=404, detail="Spending mandate not found.")
            source = s.get(Account, mandate.source_account_id)
            if source is None:
                raise HTTPException(status_code=404, detail="Mandate source account not found.")
            assert_account_ownership(principal, source.owner_id)
            expiry = mandate.expires_at
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=UTC)
            if mandate.status != "ACTIVE" or expiry <= datetime.now(UTC):
                raise HTTPException(status_code=409, detail="Spending mandate is inactive or expired.")
            key, secret = control_plane.issue_mandate_key(
                s, tenant_id=principal.org_id, mode=principal.mode, mandate_id=mandate.id, expires_at=expiry
            )
            record_audit_log(
                s,
                tenant_ns=principal.rls_tenant_id,
                actor_key_id=principal.key_id,
                action="mandate.api_key.issued",
                resource_type="spending_mandate",
                resource_id=mandate.id,
                details={"key_id": key.id, "agent_id": mandate.agent_id},
            )
            return {"key_id": key.id, "prefix": key.key_prefix, "secret": secret, "mandate_id": mandate.id}

    @app.get("/v1/mandates/{mandate_id}")
    def get_mandate_endpoint(
        mandate_id: str,
        principal: CallerPrincipal = Depends(auth.dependency("payments:read")),
    ) -> dict[str, Any]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            m = s.get(SpendingMandate, mandate_id)
            if m is None:
                raise HTTPException(status_code=404, detail=f"Spending mandate '{mandate_id}' not found.")
            src = s.get(Account, m.source_account_id)
            if src is not None:
                assert_account_ownership(principal, src.owner_id)
            return _mandate_to_dict(m)

    @app.post("/v1/mandates/{mandate_id}/revoke")
    def revoke_mandate_endpoint(
        mandate_id: str,
        principal: CallerPrincipal = Depends(auth.dependency("payments:write")),
    ) -> dict[str, Any]:
        ns = principal.rls_tenant_id
        try:
            with session_scope(session_factory, tenant_id=ns) as s:
                existing = s.get(SpendingMandate, mandate_id)
                if existing is None:
                    raise HTTPException(status_code=404, detail=f"Spending mandate '{mandate_id}' not found.")
                src = s.get(Account, existing.source_account_id)
                if src is not None:
                    assert_account_ownership(principal, src.owner_id)
                m = ledger.revoke_mandate(s, mandate_id)
                record_audit_log(
                    s,
                    tenant_ns=ns,
                    actor_key_id=principal.key_id,
                    action="mandate.revoked",
                    resource_type="spending_mandate",
                    resource_id=m.id,
                )
                return _mandate_to_dict(m)
        except MandateViolationError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/outbox/relay")
    def relay_outbox_endpoint(
        batch_size: int = Query(default=50, ge=1, le=100),
        principal: CallerPrincipal = Depends(auth.dependency("ledger:audit")),
    ) -> dict[str, Any]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            delivered = outbox_worker.relay_batch(s, batch_size=batch_size, tenant_id=principal.rls_tenant_id)
            return {"relayed_count": len(delivered), "events": delivered}

    @app.get("/v1/drift")
    def drift_endpoint(
        limit: int = 500,
        principal: CallerPrincipal = Depends(auth.dependency("ledger:audit")),
    ) -> dict[str, Any]:
        prof = scorer.profiles.get(cfg.fraud.ledger_model_name)
        ref_bins = prof.meta.get("reference_bins", {}) if prof is not None else {}
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            rows = (
                s.execute(
                    select(RiskAssessment.features_json)
                    .where(RiskAssessment.model_profile.in_([cfg.fraud.ledger_model_name, "rules_engine"]))
                    .order_by(RiskAssessment.created_at.desc())
                    .limit(limit)
                )
                .scalars()
                .all()
            )
        live_feats = [r for r in rows if isinstance(r, dict) and r]
        return evaluate_drift_report(ref_bins, live_feats)

    @app.get("/v1/holds")
    def list_holds(
        status: str | None = None,
        principal: CallerPrincipal = Depends(auth.dependency("risk_ops:review")),
    ) -> list[dict[str, Any]]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            q = select(Hold).order_by(Hold.created_at.desc()).limit(100)
            if status:
                q = q.where(Hold.status == status.upper())
            holds = s.execute(q).scalars().all()
            return [
                {
                    "id": h.id,
                    "hold_entry_id": h.hold_entry_id,
                    "source_account_id": h.source_account_id,
                    "destination_account_id": h.destination_account_id,
                    "currency": h.currency,
                    "amount_minor": h.amount_minor,
                    "captured_amount_minor": h.captured_amount_minor,
                    "status": h.status,
                    "expires_at": h.expires_at.isoformat(),
                    "created_at": h.created_at.isoformat(),
                }
                for h in holds
            ]

    @app.get("/v1/risk-assessments")
    def list_risk_assessments(
        limit: int = 50,
        principal: CallerPrincipal = Depends(auth.dependency("risk_ops:review")),
    ) -> list[dict[str, Any]]:
        with session_scope(session_factory, tenant_id=principal.rls_tenant_id) as s:
            rows = (
                s.execute(select(RiskAssessment).order_by(RiskAssessment.created_at.desc()).limit(limit))
                .scalars()
                .all()
            )
            return [
                {
                    "id": r.id,
                    "journal_entry_id": r.journal_entry_id,
                    "model_profile": r.model_profile,
                    "risk_score": r.risk_score,
                    "shadow_score": r.shadow_score,
                    "decision": r.decision,
                    "latency_ms": r.latency_ms,
                    "reason_codes": r.reason_codes_json,
                    "triggered_rules": r.triggered_rules_json,
                    "true_label": r.true_label,
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ]

    return app


def __getattr__(name: str) -> Any:
    """Lazily instantiate default ASGI `app` for `uvicorn fintech_engine.api.app:app` without import-time DB I/O."""
    if name == "app":
        return create_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
