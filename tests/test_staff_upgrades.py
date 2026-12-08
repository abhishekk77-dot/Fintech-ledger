"""Staff-FinTech upgrade tests: burst velocity, partial capture, hold expiry, 4-leg FX, bitemporal, outbox, rules, PSI, RBAC & chaos."""

from __future__ import annotations

import concurrent.futures
from datetime import UTC, datetime, timedelta

import httpx
from fastapi.testclient import TestClient

from fintech_engine.api.app import create_app
from fintech_engine.db.session import session_scope
from fintech_engine.fraud.drift import evaluate_drift_report
from fintech_engine.ledger.outbox import OutboxRelayWorker, verify_webhook_signature
from fintech_engine.ledger.reconcile import run_reconciliation
from fintech_engine.ledger.service import LedgerService


def test_concurrent_velocity_burst_caught_by_in_flight_reservation(pg_config, pg_engine_and_factory) -> None:
    """15 simultaneous transfers from one account must NOT all see tx_count_1m=0."""
    app = create_app(pg_config)
    client = TestClient(app)

    src = client.post("/v1/accounts", json={"owner_id": "burst_attacker", "currency": "USD"}).json()["available_account"]["id"]
    dst = client.post("/v1/accounts", json={"owner_id": "burst_merchant", "currency": "USD"}).json()["available_account"]["id"]
    client.post(
        "/v1/deposits",
        headers={"Idempotency-Key": "burst-dep"},
        json={"destination_account_id": src, "amount_minor": 5_000_000, "currency": "USD"},
    )

    def fire(idx: int) -> dict:
        r = client.post(
            "/v1/transfers",
            headers={"Idempotency-Key": f"burst-{idx}"},
            json={
                "source_account_id": src,
                "destination_account_id": dst,
                "amount_minor": 5_000,
                "currency": "USD",
                "channel": "web",
            },
        )
        assert r.status_code == 200
        return r.json()

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        responses = list(pool.map(fire, range(15)))

    decisions = [r["risk"]["decision"] for r in responses]
    # Hard velocity ceiling is 10/min -> at least the burst tail (>=5 requests) MUST be caught/declined!
    assert decisions.count("DECLINE") >= 5, f"Velocity burst bypassed! Decisions: {decisions}"
    assert any(
        any(rule["rule_id"] == "HARD_VELOCITY_CEILING" for rule in r["risk"]["triggered_rules"])
        for r in responses
    )
    rec = client.get("/v1/reconcile").json()
    assert rec["passed"] is True


def test_partial_hold_capture_and_automatic_hold_expiration(pg_config, pg_engine_and_factory) -> None:
    app = create_app(pg_config)
    client = TestClient(app)
    ledger: LedgerService = app.state.ledger

    with session_scope(app.state.session_factory) as s:
        src_av, src_held = ledger.create_user_accounts(s, "hotel_guest", "USD")
        dst_av, _ = ledger.create_user_accounts(s, "hotel_merchant", "USD")
        ledger.deposit(s, src_av.id, 50_000, "USD")

        # Hold 1: $100.00 authorized, will partially capture $73.50
        _, h_partial = ledger.place_hold(
            s, src_av.id, src_held.id, dst_av.id, 10_000, "USD", fee_bps_override=225
        )
        # Hold 2: $50.00 already expired 2 hours ago
        _, h_expired = ledger.place_hold(
            s,
            src_av.id,
            src_held.id,
            dst_av.id,
            5_000,
            "USD",
            charge_fee=False,
            expires_at=datetime.now(UTC) - timedelta(hours=2),
        )
        # Hold 3: $30.00 still active (expires in 24h)
        _, h_active = ledger.place_hold(
            s,
            src_av.id,
            src_held.id,
            dst_av.id,
            3_000,
            "USD",
            fee_bps_override=225,
            expires_at=datetime.now(UTC) + timedelta(hours=24),
        )
        src_id, held_id, dst_id = src_av.id, src_held.id, dst_av.id
        h_partial_id, h_expired_id, h_active_id = h_partial.id, h_expired.id, h_active.id
        hold_entry_id = h_partial.hold_entry_id

    expired_capture = client.post(f"/v1/holds/{h_expired_id}/capture")
    assert expired_capture.status_code == 409
    assert "expired" in expired_capture.json()["detail"]
    assert client.post(f"/v1/entries/{hold_entry_id}/chargeback", json={}).status_code == 400

    # 1. Partial capture $73.50 (7350 minor) out of $100.00 -> $26.50 returned to guest!
    cap = client.post(
        f"/v1/holds/{h_partial_id}/capture",
        json={"capture_amount_minor": 7_350, "reason": "Final hotel folio"},
    )
    assert cap.status_code == 200
    body = cap.json()
    assert body["captured_amount_minor"] == 7_350
    assert body["released_remainder_minor"] == 2_650
    # The authorized 2.25% rate charges 165 minor units on the partial capture.
    assert client.get(f"/v1/accounts/{dst_id}").json()["balance_minor"] == 7_185

    # 2. Automatic hold expiration sweeps ONLY h_expired, leaving h_active OPEN
    exp = client.post("/v1/holds/expire")
    assert exp.status_code == 200
    assert exp.json()["expired_hold_ids"] == [h_expired_id]

    # Guest available balance: 50000 - 10000 - 5000 - 3000 + 2650 (partial remainder) + 5000 (expired) = 39650
    assert client.get(f"/v1/accounts/{src_id}").json()["balance_minor"] == 39_650
    assert client.get(f"/v1/accounts/{held_id}").json()["balance_minor"] == 3_000

    # Verify h_active still open
    open_holds = client.get("/v1/holds?status=OPEN").json()
    assert [h["id"] for h in open_holds] == [h_active_id]
    assert client.post(f"/v1/holds/{h_active_id}/capture").status_code == 200
    assert client.get(f"/v1/accounts/{dst_id}").json()["balance_minor"] == 7_185 + 3_000 - 67
    chargeback = client.post(f"/v1/entries/{body['resolution_entry_id']}/chargeback", json={})
    assert chargeback.status_code == 200
    assert client.get(f"/v1/accounts/{src_id}").json()["balance_minor"] == 39_650 + 7_350
    assert client.get(f"/v1/accounts/{held_id}").json()["balance_minor"] == 0
    assert client.get(f"/v1/accounts/{dst_id}").json()["balance_minor"] == 3_000 - 67
    assert client.post(
        f"/v1/entries/{chargeback.json()['chargeback_entry_id']}/chargeback", json={}
    ).status_code == 400
    assert client.get("/v1/reconcile").json()["passed"] is True


def test_4leg_multicurrency_fx_bitemporal_and_hash_chain(pg_config, pg_engine_and_factory) -> None:
    app = create_app(pg_config)
    client = TestClient(app)

    usd_acct = client.post("/v1/accounts", json={"owner_id": "fx_user", "currency": "USD"}).json()["available_account"]["id"]
    eur_acct = client.post("/v1/accounts", json={"owner_id": "fx_euro_merchant", "currency": "EUR"}).json()["available_account"]["id"]

    t1 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 5, 12, 0, tzinfo=UTC)

    dep = client.post(
        "/v1/deposits",
        headers={"Idempotency-Key": "fx-dep-1"},
        json={
            "destination_account_id": usd_acct,
            "amount_minor": 100_000,
            "currency": "USD",
            "effective_at": t1.isoformat(),
        },
    )
    assert dep.status_code == 201

    # Obtain server-authoritative FX quote (USD -> EUR @ 0.91745)
    q = client.post("/v1/fx-quotes", json={"source_currency": "USD", "destination_currency": "EUR"})
    assert q.status_code == 201
    quote_id = q.json()["quote_id"]

    # 4-leg FX transfer: $100.00 USD -> EUR @ 0.91745 (ROUND_HALF_EVEN -> 9174 EUR cents)
    fx = client.post(
        "/v1/fx-transfers",
        headers={"Idempotency-Key": "fx-tr-1"},
        json={
            "source_account_id": usd_acct,
            "destination_account_id": eur_acct,
            "source_amount_minor": 10_000,
            "source_currency": "USD",
            "destination_currency": "EUR",
            "quote_id": quote_id,
            "effective_at": t2.isoformat(),
        },
    )
    assert fx.status_code == 201
    assert fx.json()["destination_amount_minor"] == 9_174
    assert client.get(f"/v1/accounts/{eur_acct}").json()["balance_minor"] == 9_174

    # Bitemporal historical balance reconstruction!
    bal_jan2 = client.get(
        f"/v1/accounts/{usd_acct}/balance-as-of",
        params={"effective_at": datetime(2026, 1, 2, 0, 0, tzinfo=UTC).isoformat()},
    ).json()
    bal_jan6 = client.get(
        f"/v1/accounts/{usd_acct}/balance-as-of",
        params={"effective_at": datetime(2026, 1, 6, 0, 0, tzinfo=UTC).isoformat()},
    ).json()
    assert bal_jan2["balance_minor_as_of"] == 100_000
    assert bal_jan6["balance_minor_as_of"] == 90_000

    # All 4 reconciliation invariants (including per-currency USD=0, EUR=0 & SHA-256 entry hashes)
    rec = client.get("/v1/reconcile").json()
    assert rec["passed"] is True
    assert rec["trial_balance_by_currency"] == {"USD": 0, "EUR": 0}
    assert rec["corrupted_entry_hashes"] == []


def test_outbox_skip_locked_relay_and_hmac_signatures(pg_config, pg_engine_and_factory, monkeypatch) -> None:
    app = create_app(pg_config)
    client = TestClient(app)
    requests = []

    def deliver(_transport, request):
        requests.append(request)
        return httpx.Response(204)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", deliver)
    webhook = client.post("/v1/saas/webhooks", json={"url": "https://93.184.216.34/hooks"})
    assert webhook.status_code == 201
    secret = webhook.json()["hmac_secret"]

    acct = client.post("/v1/accounts", json={"owner_id": "outbox_u", "currency": "USD"}).json()["available_account"]["id"]
    for i in range(6):
        client.post(
            "/v1/deposits",
            headers={"Idempotency-Key": f"ob-dep-{i}"},
            json={"destination_account_id": acct, "amount_minor": 1_000, "currency": "USD"},
        )

    # Concurrent parallel OutboxRelayWorkers using FOR UPDATE SKIP LOCKED -> zero duplicate deliveries!
    worker = OutboxRelayWorker()

    def run_relay(_: int) -> list[dict]:
        with session_scope(app.state.session_factory) as s:
            return worker.relay_batch(s, batch_size=2)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(run_relay, range(6)))

    delivered = [ev for b in batches for ev in b]
    ids = [ev["id"] for ev in delivered]
    assert len(ids) == 6
    assert len(set(ids)) == 6  # Zero duplicates!
    assert sorted(int(request.headers["X-Webhook-Event-Id"]) for request in requests) == sorted(ids)
    for ev in delivered:
        assert verify_webhook_signature(ev["payload"], ev["signature_hmac"], secret)

    # Subsequent relay via API finds 0 unpublished events
    r_empty = client.post("/v1/outbox/relay")
    assert r_empty.status_code == 200
    assert r_empty.json()["relayed_count"] == 0


def test_rules_engine_blocklist_vip_and_mule_ring_fan_in(pg_config, pg_engine_and_factory) -> None:
    app = create_app(pg_config)
    client = TestClient(app)

    blocked = client.post("/v1/accounts", json={"owner_id": "sanctioned_entity", "currency": "USD"}).json()["available_account"]["id"]
    vip = client.post("/v1/accounts", json={"owner_id": "vip_treasury", "currency": "USD"}).json()["available_account"]["id"]
    mule = client.post("/v1/accounts", json={"owner_id": "mule_collector", "currency": "USD"}).json()["available_account"]["id"]

    for idx, aid in enumerate([blocked, vip]):
        client.post(
            "/v1/deposits",
            headers={"Idempotency-Key": f"rule-dep-{idx}"},
            json={"destination_account_id": aid, "amount_minor": 500_000, "currency": "USD"},
        )

    # 1. OFAC blocklist -> instant DECLINE
    r_blk = client.post(
        "/v1/transfers",
        headers={"Idempotency-Key": "rule-blk-1"},
        json={"source_account_id": blocked, "destination_account_id": mule, "amount_minor": 1_000, "currency": "USD"},
    ).json()
    assert r_blk["status"] == "DECLINED"
    assert r_blk["risk"]["triggered_rules"][0]["rule_id"] == "OFAC_SANCTIONS_BLOCKLIST"

    # 2. VIP allowlist bypass -> instant APPROVE
    r_vip = client.post(
        "/v1/transfers",
        headers={"Idempotency-Key": "rule-vip-1"},
        json={"source_account_id": vip, "destination_account_id": mule, "amount_minor": 2_000, "currency": "USD", "channel": "wire"},
    ).json()
    assert r_vip["status"] == "POSTED"
    assert r_vip["risk"]["triggered_rules"][0]["rule_id"] == "VIP_ALLOWLIST_BYPASS"

    # 3. Mule-ring fan-in: 5 distinct senders pay mule_collector -> 6th sender hits MULE_RING_FAN_IN HOLD!
    for i in range(6):
        s_id = client.post("/v1/accounts", json={"owner_id": f"ring_sender_{i}", "currency": "USD"}).json()["available_account"]["id"]
        client.post(
            "/v1/deposits",
            headers={"Idempotency-Key": f"ring-dep-{i}"},
            json={"destination_account_id": s_id, "amount_minor": 500_000, "currency": "USD"},
        )
        res = client.post(
            "/v1/transfers",
            headers={"Idempotency-Key": f"ring-tr-{i}"},
            json={"source_account_id": s_id, "destination_account_id": mule, "amount_minor": 2_000, "currency": "USD", "channel": "ach"},
        ).json()
        if i == 5:
            assert res["status"] == "HELD"
            assert res["risk"]["triggered_rules"][0]["rule_id"] == "MULE_RING_FAN_IN"


def test_psi_drift_monitor_detects_distribution_shift(pg_config, trained_models_dir) -> None:
    app = create_app(pg_config)
    prof = app.state.scorer.profiles["ledger_v1"]
    ref_bins = prof.meta["reference_bins"]

    # Extreme shifted traffic (all huge wire amounts & high drain ratios) -> DRIFT_ALERT (PSI >= 0.25)
    drifted_samples = [
        {
            "amount_log": 10.5,
            "balance_drain_ratio": 0.99,
            "account_age_days": 0.5,
            "hour_sin": 0.0,
            "hour_cos": 1.0,
            "tx_count_1m": 8.0,
            "tx_count_1h": 25.0,
            "tx_amount_sum_1h_log": 12.0,
            "amt_to_avg_ratio": 30.0,
            "is_new_counterparty": 1.0,
            "seconds_since_last_tx": 2.0,
            "is_round_amount": 1.0,
            "channel_risk_code": 1.0,
            "dest_unique_senders_1h": 6.0,
        }
        for _ in range(100)
    ]
    report = evaluate_drift_report(ref_bins, drifted_samples)
    assert report["status"] == "DRIFT_ALERT"
    assert report["max_psi"] >= 0.25


def test_rbac_enforcement_and_chaos_resilience(pg_config, pg_engine_and_factory, monkeypatch) -> None:
    """Verify scoped RBAC (401/403) AND graceful chaos degradation (dead Redis + scorer outage)."""
    pg_config.auth.require_auth = True
    # Chaos: point Redis to dead port so VelocityStore must degrade cleanly to in-memory
    pg_config.velocity.redis_url = "redis://127.0.0.1:6399/0"

    app = create_app(pg_config)
    client = TestClient(app)

    # 1. Missing / invalid API key -> 401
    assert client.get("/v1/reconcile").status_code == 401
    assert client.get("/v1/reconcile", headers={"X-API-Key": "bad_key"}).status_code == 401

    pay_hdr = {"X-API-Key": "pk_payments_dev"}
    treasury_hdr = {"X-API-Key": "pk_treasury_dev"}
    ops_hdr = {"X-API-Key": "pk_risk_ops_dev"}

    # 2. payments:write key CANNOT audit ledger, mint deposits, or review holds (403 Forbidden)
    assert client.get("/v1/reconcile", headers=pay_hdr).status_code == 403
    assert client.post("/v1/holds/expire", headers=pay_hdr).status_code == 403

    # 3. Create accounts & fund via isolated `treasury:funding` key
    src = client.post("/v1/accounts", headers=pay_hdr, json={"owner_id": "chaos_src", "currency": "USD"}).json()["available_account"]["id"]
    dst = client.post("/v1/accounts", headers=pay_hdr, json={"owner_id": "chaos_dst", "currency": "USD"}).json()["available_account"]["id"]
    assert client.post(
        "/v1/deposits",
        headers={**pay_hdr, "Idempotency-Key": "unauth-dep"},
        json={"destination_account_id": src, "amount_minor": 100_000, "currency": "USD"},
    ).status_code == 403
    assert client.post(
        "/v1/deposits",
        headers={**treasury_hdr, "Idempotency-Key": "chaos-dep"},
        json={"destination_account_id": src, "amount_minor": 100_000, "currency": "USD"},
    ).status_code == 201

    # Chaos: inject scorer failure internally via monkeypatch (NEVER via public HTTP field!)
    orig_score = app.state.scorer.score
    monkeypatch.setattr(
        app.state.scorer,
        "score",
        lambda *args, **kwargs: orig_score(*args, **kwargs, simulate_latency_ms=35.0),
    )

    tr = client.post(
        "/v1/transfers",
        headers={**pay_hdr, "Idempotency-Key": "chaos-tr"},
        json={
            "source_account_id": src,
            "destination_account_id": dst,
            "amount_minor": 60_000,  # >= $500 -> FAIL_SAFE_HOLD on timeout
            "currency": "USD",
        },
    )
    assert tr.status_code == 200
    hold_id = tr.json()["hold_id"]
    assert tr.json()["status"] == "HELD"
    assert tr.json()["risk"]["decision"] == "FAIL_SAFE_HOLD"

    # 4. payments:write key gets 403 on hold capture, risk_ops:review key succeeds!
    assert client.post(f"/v1/holds/{hold_id}/capture", headers=pay_hdr).status_code == 403
    cap = client.post(f"/v1/holds/{hold_id}/capture", headers=ops_hdr)
    assert cap.status_code == 200

    # 5. risk_ops / ledger:audit key verifies 5-invariant reconciliation = PASS
    rec = client.get("/v1/reconcile", headers=ops_hdr)
    assert rec.status_code == 200
    assert rec.json()["passed"] is True
    with session_scope(app.state.session_factory) as s:
        assert run_reconciliation(s).passed is True
