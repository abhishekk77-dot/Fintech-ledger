"""PRR hardening tests: double-refund block, insolvent-merchant chargeback, Merkle checkpoints, stateful CB & Prometheus."""

from __future__ import annotations

import concurrent.futures
import time

import pytest
from fastapi.testclient import TestClient

from fintech_engine.api.app import create_app
from fintech_engine.db.models import Account
from fintech_engine.db.session import session_scope
from fintech_engine.fraud.features import build_ledger_feature_vector
from fintech_engine.fraud.scorer import RiskScorer
from fintech_engine.fraud.velocity import VelocitySnapshot
from fintech_engine.ledger.reconcile import create_merkle_checkpoint, run_reconciliation
from fintech_engine.ledger.service import LedgerError, LedgerService


def test_double_refund_blocked_even_concurrently(pg_engine_and_factory) -> None:
    _, factory = pg_engine_and_factory
    ledger = LedgerService()

    with session_scope(factory) as s:
        ledger.bootstrap_system_accounts(s, "USD")
        alice, _ = ledger.create_user_accounts(s, "ref_alice", "USD")
        merch, _ = ledger.create_user_accounts(s, "ref_merch", "USD")
        ledger.deposit(s, alice.id, 50_000, "USD")
        tr = ledger.post_transfer(s, alice.id, merch.id, 10_000, "USD", charge_fee=False)
        tr_id, alice_id, merch_id = tr.id, alice.id, merch.id

    def attempt_refund(_: int) -> str:
        try:
            with session_scope(factory) as s:
                ledger.reverse_or_chargeback(s, tr_id, is_chargeback=False, reason="Duplicate refund race")
            return "REFUNDED"
        except LedgerError:
            return "BLOCKED"

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt_refund, range(10)))

    assert results.count("REFUNDED") == 1
    assert results.count("BLOCKED") == 9

    with session_scope(factory) as s:
        assert s.get(Account, alice_id).balance_minor == 50_000  # type: ignore[union-attr]
        assert s.get(Account, merch_id).balance_minor == 0  # type: ignore[union-attr]
        assert run_reconciliation(s).passed is True


def test_chargeback_succeeds_when_merchant_insolvent_via_loss_receivable(pg_engine_and_factory) -> None:
    """Real card-rail semantics: chargeback MUST refund cardholder even if merchant already withdrew funds."""
    _, factory = pg_engine_and_factory
    ledger = LedgerService()

    with session_scope(factory) as s:
        ledger.bootstrap_system_accounts(s, "USD")
        buyer, _ = ledger.create_user_accounts(s, "cb_buyer", "USD")
        merch, _ = ledger.create_user_accounts(s, "cb_merch", "USD")
        offramp, _ = ledger.create_user_accounts(s, "cb_offramp", "USD")

        ledger.deposit(s, buyer.id, 20_000, "USD")
        tr = ledger.post_transfer(s, buyer.id, merch.id, 10_000, "USD", charge_fee=False)
        # Merchant withdraws $80 of the $100 before the 45-day chargeback arrives, leaving only $20!
        ledger.post_transfer(s, merch.id, offramp.id, 8_000, "USD", charge_fee=False)
        assert merch.balance_minor == 2_000

        # Chargeback MUST succeed: drains merchant's remaining $20, absorbs $80 into SYSTEM:CHARGEBACK_LOSS:USD
        rev = ledger.reverse_or_chargeback(s, tr.id, is_chargeback=True, reason="Visa fraud chargeback")
        assert rev.metadata_json["chargeback_loss_absorbed_minor"] == 8_000
        assert buyer.balance_minor == 20_000  # Buyer 100% refunded
        assert merch.balance_minor == 0       # Merchant drained to 0 (no illegal negative user balance)

        cb_loss_acct = s.get(Account, "acct_cbloss_usd")
        assert cb_loss_acct is not None and cb_loss_acct.balance_minor == -8_000

        # Second chargeback attempt MUST fail
        with pytest.raises(LedgerError):
            ledger.reverse_or_chargeback(s, tr.id, is_chargeback=True, reason="Duplicate chargeback")

        # All 5 reconciliation invariants PASS!
        rec = run_reconciliation(s)
        assert rec.passed is True
        assert rec.trial_balance_by_currency == {"USD": 0}


def test_merkle_checkpoint_creation_verification_and_tamper_detection(pg_config, pg_engine_and_factory) -> None:
    app = create_app(pg_config)
    client = TestClient(app)

    a = client.post("/v1/accounts", json={"owner_id": "mk_a", "currency": "USD"}).json()["available_account"]["id"]
    b = client.post("/v1/accounts", json={"owner_id": "mk_b", "currency": "USD"}).json()["available_account"]["id"]
    client.post("/v1/deposits", headers={"Idempotency-Key": "mk-dep"}, json={"destination_account_id": a, "amount_minor": 50_000, "currency": "USD"})
    client.post("/v1/transfers", headers={"Idempotency-Key": "mk-tr"}, json={"source_account_id": a, "destination_account_id": b, "amount_minor": 1_000, "currency": "USD", "channel": "ach"})

    cp_resp = client.post("/v1/reconcile/checkpoint")
    assert cp_resp.status_code == 200
    cp = cp_resp.json()
    assert cp["entry_count"] == 2
    assert len(cp["merkle_root"]) == 64

    # Reconciliation passes with valid Merkle checkpoint
    rec = client.get("/v1/reconcile").json()
    assert rec["passed"] is True
    assert rec["failed_merkle_checkpoints"] == []

    # Simulate tampering with saved checkpoint root -> reconciliation detects it immediately!
    with session_scope(app.state.session_factory) as s:
        cp_row = create_merkle_checkpoint(s)
        assert cp_row is not None
        cp_row.merkle_root = "0" * 64
        s.flush()

    rec_tampered = client.get("/v1/reconcile").json()
    assert rec_tampered["passed"] is False
    assert len(rec_tampered["failed_merkle_checkpoints"]) == 1


def test_stateful_circuit_breaker_open_failfast_and_half_open_recovery(pg_config) -> None:
    scorer = RiskScorer(pg_config.fraud, cb_failure_threshold=3, cb_cooldown_seconds=0.15)
    feats = build_ledger_feature_vector(
        amount_minor=4_000,
        sender_balance_minor=300_000,
        account_age_days=200.0,
        velocity=VelocitySnapshot(0.0, 1.0, 4_000.0, 1.0, 0.0, 1200.0),
        channel="ach",
    )
    assert scorer.circuit_breaker_state == "CLOSED"

    # Trigger 3 consecutive timeouts -> circuit breaker trips to OPEN
    for _ in range(3):
        r = scorer.score("ledger_v1", feats, amount_minor=60_000, simulate_latency_ms=30.0)
        assert r.decision == "FAIL_SAFE_HOLD"
    assert scorer.circuit_breaker_state == "OPEN"

    # While OPEN: fails fast in < 1ms WITHOUT calling scorer or waiting 30ms!
    t0 = time.perf_counter()
    r_open = scorer.score("ledger_v1", feats, amount_minor=60_000, simulate_latency_ms=30.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r_open.decision == "FAIL_SAFE_HOLD"
    assert elapsed_ms < 5.0
    assert "Circuit breaker OPEN" in r_open.reason_codes[0]["reason"]

    # After cooldown -> transitions to HALF_OPEN, healthy probe restores CLOSED!
    time.sleep(0.18)
    assert scorer.circuit_breaker_state == "HALF_OPEN"
    r_recover = scorer.score("ledger_v1", feats, amount_minor=4_000, simulate_latency_ms=0.0)
    assert r_recover.decision == "APPROVE"
    assert scorer.circuit_breaker_state == "CLOSED"


def test_readiness_probe_and_prometheus_metrics_endpoint(pg_config, pg_engine_and_factory) -> None:
    app = create_app(pg_config)
    client = TestClient(app)

    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "ok"

    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["db_ok"] is True

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    body = metrics.text
    assert "fintech_transfers_total" in body
    assert "fintech_reconciliation_drift_minor 0" in body
    assert "fintech_circuit_breaker_state 0" in body
