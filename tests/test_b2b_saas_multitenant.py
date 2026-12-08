"""Real-PostgreSQL B2B SaaS tests: FORCE RLS isolation, sandbox/live keys, Shadow Mode, rotation, DLQ & worker."""

from __future__ import annotations

import json
import socket

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError

from fintech_engine.api.app import create_app
from fintech_engine.db.models import Account, OutboxEvent
from fintech_engine.db.session import session_scope
from fintech_engine.ledger.outbox import verify_webhook_signature
from fintech_engine.worker import run_worker_cycle


def test_postgres_rls_enforces_cross_tenant_and_sandbox_live_isolation(pg_config, pg_engine_and_factory) -> None:
    """Prove PostgreSQL FORCE RLS blocks cross-tenant SELECT and INSERT even without WHERE clauses."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    admin_hdr = {"X-API-Key": "pk_admin_dev"}

    # Onboard two B2B SaaS customers: Acme Corp & Globex Inc
    acme = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "Acme Corp", "plan_tier": "growth"}).json()
    globex = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "Globex Inc", "plan_tier": "enterprise"}).json()

    acme_live_hdr = {"X-API-Key": acme["live_api_key"]["secret"]}
    acme_sbx_hdr = {"X-API-Key": acme["sandbox_api_key"]["secret"]}
    globex_live_hdr = {"X-API-Key": globex["live_api_key"]["secret"]}

    # Both Acme (live), Acme (sandbox), and Globex (live) create an `alice` account with identical code!
    acme_live_a = client.post("/v1/accounts", headers=acme_live_hdr, json={"owner_id": "alice", "currency": "USD"}).json()["available_account"]["id"]
    acme_sbx_a = client.post("/v1/accounts", headers=acme_sbx_hdr, json={"owner_id": "alice", "currency": "USD"}).json()["available_account"]["id"]
    globex_live_a = client.post("/v1/accounts", headers=globex_live_hdr, json={"owner_id": "alice", "currency": "USD"}).json()["available_account"]["id"]

    # Deposit different balances into each isolated namespace
    client.post("/v1/deposits", headers={**acme_live_hdr, "Idempotency-Key": "d1"}, json={"destination_account_id": acme_live_a, "amount_minor": 111_000, "currency": "USD"})
    client.post("/v1/deposits", headers={**acme_sbx_hdr, "Idempotency-Key": "d1"}, json={"destination_account_id": acme_sbx_a, "amount_minor": 222_000, "currency": "USD"})
    client.post("/v1/deposits", headers={**globex_live_hdr, "Idempotency-Key": "d1"}, json={"destination_account_id": globex_live_a, "amount_minor": 333_000, "currency": "USD"})

    # 1. API-level isolation: Acme live CANNOT read Globex live or even Acme sandbox!
    assert client.get(f"/v1/accounts/{globex_live_a}", headers=acme_live_hdr).status_code == 404
    assert client.get(f"/v1/accounts/{acme_sbx_a}", headers=acme_live_hdr).status_code == 404
    assert client.get(f"/v1/accounts/{acme_live_a}", headers=acme_live_hdr).json()["balance_minor"] == 111_000
    assert client.get(f"/v1/accounts/{acme_sbx_a}", headers=acme_sbx_hdr).json()["balance_minor"] == 222_000
    assert client.get(f"/v1/accounts/{globex_live_a}", headers=globex_live_hdr).json()["balance_minor"] == 333_000

    # 2. Direct PostgreSQL FORCE RLS proof: raw `SELECT * FROM accounts` (NO WHERE clause!) returns ONLY current tenant
    with session_scope(app.state.session_factory, tenant_id=acme["live_namespace"]) as s:
        visible_tenants = {a.tenant_id for a in s.execute(select(Account)).scalars().all()}
        assert visible_tenants == {acme["live_namespace"]}

    # 3. Direct PostgreSQL RLS WITH CHECK proof: attempting to INSERT a Globex row inside Acme's session FAILS!
    with pytest.raises(DBAPIError):
        with session_scope(app.state.session_factory, tenant_id=acme["live_namespace"]) as s:
            s.add(
                Account(
                    id="acct_rls_violation_test",
                    tenant_id=globex["live_namespace"],
                    code="USER:evil:AVAILABLE:USD",
                    owner_id="evil",
                    account_type="LIABILITY",
                    currency="USD",
                )
            )


def test_self_serve_shadow_mode_risk_policy_and_usage_metering(pg_config, pg_engine_and_factory) -> None:
    """Enabling Shadow Mode logs SHADOW_DECLINE/HOLD while approving traffic; disabling enforces blocks."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    admin_hdr = {"X-API-Key": "pk_admin_dev"}
    t = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "ShadowFin", "plan_tier": "starter"}).json()
    hdr = {"X-API-Key": t["live_api_key"]["secret"]}

    # Configure Shadow Mode ON + custom blocklisted owner `"evil_corp"` + custom 100 bps fee
    upd = client.put(
        "/v1/saas/risk-policy",
        headers=hdr,
        json={"shadow_mode": True, "fee_bps": 100, "blocklisted_owners_json": ["evil_corp"]},
    )
    assert upd.status_code == 200
    assert upd.json()["shadow_mode"] is True

    src = client.post("/v1/accounts", headers=hdr, json={"owner_id": "evil_corp", "currency": "USD"}).json()["available_account"]["id"]
    dst = client.post("/v1/accounts", headers=hdr, json={"owner_id": "good_merch", "currency": "USD"}).json()["available_account"]["id"]
    client.post("/v1/deposits", headers={**hdr, "Idempotency-Key": "sh-dep"}, json={"destination_account_id": src, "amount_minor": 100_000, "currency": "USD"})

    # Under Shadow Mode: blocklisted transfer STILL POSTS, while risk logs SHADOW_DECLINE!
    r_shadow = client.post(
        "/v1/transfers",
        headers={**hdr, "Idempotency-Key": "sh-tr-1"},
        json={"source_account_id": src, "destination_account_id": dst, "amount_minor": 10_000, "currency": "USD"},
    ).json()
    assert r_shadow["status"] == "POSTED"
    assert r_shadow["risk"]["decision"] == "SHADOW_DECLINE"
    # Custom 100 bps (1%) fee applied -> merchant gets $99.00 (9900 minor)
    assert client.get(f"/v1/accounts/{dst}", headers=hdr).json()["balance_minor"] == 9_900

    # Turn Shadow Mode OFF -> identical transfer is now actively DECLINED!
    client.put("/v1/saas/risk-policy", headers=hdr, json={"shadow_mode": False})
    r_enforced = client.post(
        "/v1/transfers",
        headers={**hdr, "Idempotency-Key": "sh-tr-2"},
        json={"source_account_id": src, "destination_account_id": dst, "amount_minor": 10_000, "currency": "USD"},
    ).json()
    assert r_enforced["status"] == "DECLINED"
    assert r_enforced["risk"]["decision"] == "DECLINE"

    # Usage metering reflects 2 fraud_scores and 1 transfer_posted
    usage = client.get("/v1/saas/usage", headers=hdr).json()
    assert usage["metrics"]["fraud_scores"] == 2
    assert usage["metrics"]["transfers_posted"] == 1


def test_dual_key_rotation_revocation_webhook_dlq_and_background_worker(
    pg_config, pg_engine_and_factory, monkeypatch
) -> None:
    """Verify zero-downtime key rotation, revocation, per-tenant webhook DLQ replay, audit logs & worker."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    admin_hdr = {"X-API-Key": "pk_admin_dev"}
    t = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "PayOps LLC", "plan_tier": "growth"}).json()
    old_id = t["live_api_key"]["key_id"]
    old_secret = t["live_api_key"]["secret"]
    old_hdr = {"X-API-Key": old_secret}

    # 1. Dual-key zero-downtime rotation: both old (in 24h grace) and new key work simultaneously!
    rot = client.post("/v1/saas/api-keys/rotate", headers=old_hdr, json={"old_key_id": old_id, "grace_hours": 24})
    assert rot.status_code == 200
    new_hdr = {"X-API-Key": rot.json()["new_key_secret"]}
    assert client.get("/v1/saas/risk-policy", headers=old_hdr).status_code == 200
    assert client.get("/v1/saas/risk-policy", headers=new_hdr).status_code == 200

    # 2. Revoke old key -> old key immediately returns 401, new key keeps working!
    rev = client.post(f"/v1/saas/api-keys/{old_id}/revoke", headers=new_hdr)
    assert rev.status_code == 200
    assert client.get("/v1/saas/risk-policy", headers=old_hdr).status_code == 401
    assert client.get("/v1/saas/risk-policy", headers=new_hdr).status_code == 200

    # 3. Two subscribers share a resolved address but each uses its own hostname and signing secret.
    def resolve(host, port, *, type):
        assert host in {"primary.webhook.example", "backup.webhook.example"}
        return [(socket.AF_INET, type, socket.IPPROTO_TCP, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    hooks = {}
    for host in ("primary.webhook.example", "backup.webhook.example"):
        registered = client.post(
            "/v1/saas/webhooks", headers=new_hdr,
            json={"url": f"https://{host}/v1?source=ledger", "subscribed_events": ["ledger.deposit.posted"]},
        )
        assert registered.status_code == 201
        hooks[host] = registered.json()

    backup_outcomes = iter([503, httpx.ReadTimeout("timed out"), 302, 503, 204])
    webhook_requests: list[httpx.Request] = []

    def deliver(_transport, request: httpx.Request) -> httpx.Response:
        webhook_requests.append(request)
        host = request.headers["Host"]
        assert request.method == "POST"
        assert str(request.url) == "https://93.184.216.34/v1?source=ledger"
        assert request.extensions["sni_hostname"] == host
        assert request.headers["X-Webhook-Event-Type"] == "ledger.deposit.posted"
        assert request.headers["Content-Type"] == "application/json"
        assert verify_webhook_signature(
            json.loads(request.content), request.headers["X-Webhook-Signature"], hooks[host]["hmac_secret"]
        )
        if host == "primary.webhook.example":
            return httpx.Response(204)
        outcome = next(backup_outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return httpx.Response(outcome, headers={"Location": "https://redirect.webhook.example/"})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", deliver)

    acct = client.post("/v1/accounts", headers=new_hdr, json={"owner_id": "u1", "currency": "USD"}).json()["available_account"]["id"]
    with session_scope(app.state.session_factory, tenant_id=t["live_namespace"]) as s:
        s.add(OutboxEvent(tenant_id=t["live_namespace"], event_type="unsubscribed", aggregate_id=acct))
    client.post("/v1/deposits", headers={**new_hdr, "Idempotency-Key": "dlq-dep"}, json={"destination_account_id": acct, "amount_minor": 5_000, "currency": "USD"})

    for attempt in range(1, 4):
        worker_report = run_worker_cycle(pg_config, checkpoint=False)
        assert worker_report["namespaces"][t["live_namespace"]]["relayed_outbox"] == 0
        with session_scope(app.state.session_factory, tenant_id=t["live_namespace"]) as s:
            event = s.scalars(select(OutboxEvent).where(OutboxEvent.event_type == "ledger.deposit.posted")).one()
            assert event.attempt_count == attempt
            assert event.published is False and event.published_at is None
            assert event.dead_lettered == (attempt == 3)
            assert set(event.delivery_signatures_json) == {hooks["primary.webhook.example"]["endpoint_id"]}

    with session_scope(app.state.session_factory, tenant_id=t["live_namespace"]) as s:
        dlq_ev = s.execute(select(OutboxEvent).where(OutboxEvent.dead_lettered.is_(True))).scalar_one()
        dlq_id = dlq_ev.id
        dlq_payload = dlq_ev.payload_json
        unmatched = s.scalars(select(OutboxEvent).where(OutboxEvent.event_type == "unsubscribed")).one()
        assert not unmatched.published and unmatched.attempt_count == 0

    failed_replay = client.post(f"/v1/saas/outbox/{dlq_id}/replay-dlq", headers=new_hdr)
    assert failed_replay.status_code == 502
    assert failed_replay.json()["published"] is False
    with session_scope(app.state.session_factory, tenant_id=t["live_namespace"]) as s:
        event = s.get(OutboxEvent, dlq_id)
        assert event.dead_lettered and event.attempt_count == 4
        assert "503" in event.last_error

    replayed = client.post(f"/v1/saas/outbox/{dlq_id}/replay-dlq", headers=new_hdr)
    assert replayed.status_code == 200
    assert replayed.json()["published"] is True
    assert verify_webhook_signature(
        dlq_payload, replayed.json()["signature_hmac"], hooks["primary.webhook.example"]["hmac_secret"]
    )
    with session_scope(app.state.session_factory, tenant_id=t["live_namespace"]) as s:
        event = s.get(OutboxEvent, dlq_id)
        assert event.published_at and not event.dead_lettered and event.last_error is None
        assert event.attempt_count == 5
    assert [request.headers["Host"] for request in webhook_requests].count("primary.webhook.example") == 1
    assert len(webhook_requests) == 6
    assert {request.headers["X-Webhook-Event-Id"] for request in webhook_requests} == {str(dlq_id)}

    # 4. Verify immutable audit logs captured tenant lifecycle & key rotation/revocation
    logs = client.get("/v1/saas/audit-logs", headers=new_hdr).json()
    actions = {row["action"] for row in logs}
    assert {"tenant.created", "api_key.rotated", "api_key.revoked", "webhook.registered"}.issubset(actions)

    # 5. Run dedicated background worker sweep across all tenant namespaces
    worker_report = run_worker_cycle(pg_config, checkpoint=True)
    assert t["live_namespace"] in worker_report["namespaces"]
    assert worker_report["namespaces"][t["live_namespace"]]["reconciliation_passed"] is True


def test_tenant_key_cannot_onboard_new_tenants_privilege_escalation(pg_config, pg_engine_and_factory) -> None:
    """P0 regression: tenant API keys and non-platform keys MUST get 403 on POST /v1/saas/tenants."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    admin_hdr = {"X-API-Key": "pk_admin_dev"}
    t = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "TenantOne", "plan_tier": "starter"})
    assert t.status_code == 201
    tenant_hdr = {"X-API-Key": t.json()["live_api_key"]["secret"]}

    # Customer tenant key MUST NOT be able to onboard another tenant
    escalate = client.post(
        "/v1/saas/tenants",
        headers=tenant_hdr,
        json={"name": "RogueOrg", "plan_tier": "enterprise"},
    )
    assert escalate.status_code == 403
    assert "platform:admin" in escalate.json()["detail"]

    # Non-admin static keys with ledger:audit (e.g. pk_treasury_dev, pk_risk_ops_dev) also get 403
    for non_admin in ("pk_treasury_dev", "pk_risk_ops_dev"):
        resp = client.post(
            "/v1/saas/tenants",
            headers={"X-API-Key": non_admin},
            json={"name": "UnauthorizedOrg", "plan_tier": "starter"},
        )
        assert resp.status_code == 403


def test_per_tenant_daily_outbound_limit_enforced_for_transfers_and_fx(pg_config, pg_engine_and_factory) -> None:
    """P1 regression: TenantRiskPolicy.daily_outbound_limit_minor MUST actively cap transfers and FX."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    admin_hdr = {"X-API-Key": "pk_admin_dev"}
    t = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "LimitCo", "plan_tier": "starter"}).json()
    hdr = {"X-API-Key": t["live_api_key"]["secret"]}

    # Lower daily outbound limit to $50.00 (5,000 minor units) and allowlist sender so ML doesn't hold
    pol_resp = client.put(
        "/v1/saas/risk-policy",
        headers=hdr,
        json={"daily_outbound_limit_minor": 5_000, "allowlisted_owners_json": ["capped_sender"]},
    )
    assert pol_resp.status_code == 200
    assert pol_resp.json()["daily_outbound_limit_minor"] == 5_000

    src_usd = client.post("/v1/accounts", headers=hdr, json={"owner_id": "capped_sender", "currency": "USD"}).json()["available_account"]["id"]
    dst_usd = client.post("/v1/accounts", headers=hdr, json={"owner_id": "receiver", "currency": "USD"}).json()["available_account"]["id"]
    dst_eur = client.post("/v1/accounts", headers=hdr, json={"owner_id": "receiver", "currency": "EUR"}).json()["available_account"]["id"]

    client.post(
        "/v1/deposits",
        headers={**hdr, "Idempotency-Key": "lim-dep"},
        json={"destination_account_id": src_usd, "amount_minor": 50_000, "currency": "USD"},
    )

    # 1. Single transfer of 6,000 > 5,000 -> rejected with 422
    r_over = client.post(
        "/v1/transfers",
        headers={**hdr, "Idempotency-Key": "lim-tr-over"},
        json={"source_account_id": src_usd, "destination_account_id": dst_usd, "amount_minor": 6_000, "currency": "USD"},
    )
    assert r_over.status_code == 422
    assert "24h outbound limit" in r_over.json()["detail"]

    # 2. Transfer of 4,000 <= 5,000 -> succeeds
    r_ok = client.post(
        "/v1/transfers",
        headers={**hdr, "Idempotency-Key": "lim-tr-ok"},
        json={"source_account_id": src_usd, "destination_account_id": dst_usd, "amount_minor": 4_000, "currency": "USD"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "POSTED"

    # 3. Cumulative transfer of 2,000 (4,000 + 2,000 = 6,000 > 5,000) -> rejected with 422
    r_cum = client.post(
        "/v1/transfers",
        headers={**hdr, "Idempotency-Key": "lim-tr-cum"},
        json={"source_account_id": src_usd, "destination_account_id": dst_usd, "amount_minor": 2_000, "currency": "USD"},
    )
    assert r_cum.status_code == 422

    # 4. FX transfer of 1,500 (4,000 + 1,500 = 5,500 > 5,000) -> rejected with 422
    quote = client.post(
        "/v1/fx-quotes",
        headers=hdr,
        json={"source_currency": "USD", "destination_currency": "EUR"},
    ).json()
    r_fx = client.post(
        "/v1/fx-transfers",
        headers={**hdr, "Idempotency-Key": "lim-fx-over"},
        json={
            "source_account_id": src_usd,
            "destination_account_id": dst_eur,
            "source_amount_minor": 1_500,
            "source_currency": "USD",
            "destination_currency": "EUR",
            "quote_id": quote["quote_id"],
        },
    )
    assert r_fx.status_code == 422
    assert "24h outbound limit" in r_fx.json()["detail"]


def test_custom_lowered_t_low_triggers_lazy_treeshap_reason_codes(pg_config, pg_engine_and_factory) -> None:
    """P1 regression: lowering tenant policy.t_low below model default MUST compute TreeSHAP reason_codes."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    admin_hdr = {"X-API-Key": "pk_admin_dev"}
    t = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "StrictRisk", "plan_tier": "growth"}).json()
    hdr = {"X-API-Key": t["live_api_key"]["secret"]}

    src = client.post("/v1/accounts", headers=hdr, json={"owner_id": "normal_user", "currency": "USD"}).json()["available_account"]["id"]
    dst = client.post("/v1/accounts", headers=hdr, json={"owner_id": "merchant_ok", "currency": "USD"}).json()["available_account"]["id"]
    client.post(
        "/v1/deposits",
        headers={**hdr, "Idempotency-Key": "shap-dep"},
        json={"destination_account_id": src, "amount_minor": 100_000, "currency": "USD"},
    )

    # First observe baseline score under default model threshold (APPROVE -> lazy TreeSHAP skipped)
    base = client.post(
        "/v1/transfers",
        headers={**hdr, "Idempotency-Key": "shap-tr-base"},
        json={"source_account_id": src, "destination_account_id": dst, "amount_minor": 2_500, "currency": "USD"},
    )
    assert base.status_code == 200
    base_body = base.json()
    assert base_body["status"] == "POSTED"
    assert base_body["risk"]["reason_codes"] == []
    base_score = base_body["risk"]["risk_score"]
    model_default_t_low = app.state.scorer.profiles["ledger_v1"].t_low
    assert base_score < model_default_t_low

    # Lower tenant t_low below BOTH model default AND base_score -> next transfer must HOLD WITH TreeSHAP!
    custom_t_low = max(1e-7, base_score * 0.5)
    upd = client.put("/v1/saas/risk-policy", headers=hdr, json={"t_low": custom_t_low, "t_high": 0.99})
    assert upd.status_code == 200

    resp = client.post(
        "/v1/transfers",
        headers={**hdr, "Idempotency-Key": "shap-tr-1"},
        json={"source_account_id": src, "destination_account_id": dst, "amount_minor": 2_500, "currency": "USD"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "HELD"
    assert body["risk"]["decision"] == "HOLD"
    assert body["risk"]["t_low"] == pytest.approx(custom_t_low)
    assert len(body["risk"]["reason_codes"]) == 3
    assert all("feature" in rc and "shap_contribution" in rc for rc in body["risk"]["reason_codes"])


def test_webhook_ssrf_protection_blocks_non_https_private_and_metadata_urls(pg_config, pg_engine_and_factory) -> None:
    """P1 regression: webhook registration MUST enforce HTTPS-only and block loopback/RFC1918/metadata SSRF."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    admin_hdr = {"X-API-Key": "pk_admin_dev"}
    t = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "HookGuard", "plan_tier": "starter"}).json()
    hdr = {"X-API-Key": t["live_api_key"]["secret"]}

    malicious_urls = [
        "http://hooks.payops.example/v1",
        "https://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/hook",
        "https://10.0.0.5/hook",
        "https://172.16.0.1/hook",
        "https://192.168.1.10/hook",
        "https://[::1]/hook",
        "https://[::ffff:169.254.169.254]/latest/meta-data/",
        "https://localhost/hook",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://postgres/hook",
        "https://2130706433/hook",
        "https://user:pass@hooks.payops.example/v1",
    ]
    for bad_url in malicious_urls:
        r = client.post("/v1/saas/webhooks", headers=hdr, json={"url": bad_url})
        assert r.status_code == 400, f"Expected 400 for SSRF URL {bad_url}, got {r.status_code}"

    # Valid public HTTPS endpoint succeeds
    good = client.post("/v1/saas/webhooks", headers=hdr, json={"url": "https://hooks.payops.example/v1"})
    assert good.status_code == 201
    assert good.json()["url"] == "https://hooks.payops.example/v1"
