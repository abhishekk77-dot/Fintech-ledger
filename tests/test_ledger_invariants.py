"""PostgreSQL ACID tests: zero-sum triggers, immutability, multi-currency, holds, chargebacks & reconciliation."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError

from fintech_engine.db.models import JournalEntry, LedgerLine, OutboxEvent, RiskAssessment
from fintech_engine.db.session import session_scope
from fintech_engine.ledger.reconcile import run_reconciliation
from fintech_engine.ledger.service import (
    AccountStateError,
    HoldStateError,
    InsufficientFundsError,
    LedgerError,
    LedgerService,
    PostingLeg,
)


def test_full_payment_lifecycle_and_reconciliation(pg_engine_and_factory) -> None:
    _, factory = pg_engine_and_factory
    ledger = LedgerService()

    with session_scope(factory) as s:
        ledger.bootstrap_system_accounts(s, "USD")
        alice_av, alice_held = ledger.create_user_accounts(s, "alice", "USD")
        bob_av, _ = ledger.create_user_accounts(s, "bob", "USD")

        # 1. Deposit $500.00 from external clearing (allow_negative=True)
        ledger.deposit(s, alice_av.id, 50_000, "USD", idempotency_key="dep-1")
        assert alice_av.balance_minor == 50_000

        # 2. Approved transfer $100.00 (0.50% = $0.50 fee routed to sharded fee sink)
        tr_entry = ledger.post_transfer(
            s, alice_av.id, bob_av.id, 10_000, "USD", charge_fee=True, idempotency_key="tr-1"
        )
        assert alice_av.balance_minor == 40_000
        assert bob_av.balance_minor == 9_950  # $99.50 net + $0.50 fee

        # Link mock RiskAssessment to test delayed chargeback label backfill
        s.add(
            RiskAssessment(
                id="ra_test_1",
                idempotency_key="tr-1",
                journal_entry_id=tr_entry.id,
                model_profile="ledger_v1",
                model_version="v1",
                threshold_version="t1",
                risk_score=0.12,
                decision="APPROVE",
                latency_ms=0.8,
            )
        )
        s.flush()

        # 3. Hold $150.00 -> Capture -> Double-capture must fail!
        _, hold1 = ledger.place_hold(
            s, alice_av.id, alice_held.id, bob_av.id, 15_000, "USD", charge_fee=True, idempotency_key="h-1"
        )
        assert alice_av.balance_minor == 25_000
        assert alice_held.balance_minor == 15_000

        ledger.capture_hold(s, hold1.id)
        assert alice_held.balance_minor == 0
        assert bob_av.balance_minor == 9_950 + 14_925

        with pytest.raises(HoldStateError):
            ledger.capture_hold(s, hold1.id)

        # 4. Hold $50.00 -> Release back to Alice
        _, hold2 = ledger.place_hold(
            s, alice_av.id, alice_held.id, bob_av.id, 5_000, "USD", charge_fee=False, idempotency_key="h-2"
        )
        assert alice_av.balance_minor == 20_000
        ledger.release_hold(s, hold2.id, confirmed_fraud=True)
        assert alice_av.balance_minor == 25_000
        assert alice_held.balance_minor == 0

        # 5. Delayed chargeback of transfer #1 -> reverses exact legs + sets true_label = 1
        ledger.reverse_or_chargeback(s, tr_entry.id, is_chargeback=True, reason="Cardholder dispute")
        assert alice_av.balance_minor == 35_000
        ra_reloaded = s.get(RiskAssessment, "ra_test_1")
        assert ra_reloaded is not None and ra_reloaded.true_label == 1

        # 6. Verify transactional outbox events created in same commits
        outbox_cnt = int(s.execute(select(func.count(OutboxEvent.id))).scalar_one())
        assert outbox_cnt >= 6

        # 7. Verify ALL 3 reconciliation invariants
        report = run_reconciliation(s)
        assert report.passed is True
        assert report.trial_balance_by_currency == {"USD": 0}
        assert report.mismatched_accounts == []
        assert report.mismatched_holds == []


def test_overdraft_currency_and_float_guards(pg_engine_and_factory) -> None:
    _, factory = pg_engine_and_factory
    ledger = LedgerService()

    with session_scope(factory) as s:
        ledger.bootstrap_system_accounts(s, "USD")
        ledger.bootstrap_system_accounts(s, "EUR")
        alice_usd, _ = ledger.create_user_accounts(s, "alice", "USD")
        carol_usd, _ = ledger.create_user_accounts(s, "carol", "USD")
        bob_eur, _ = ledger.create_user_accounts(s, "bob", "EUR")
        ledger.deposit(s, alice_usd.id, 1_000, "USD")

        with pytest.raises(InsufficientFundsError):
            ledger.post_transfer(s, alice_usd.id, carol_usd.id, 5_000, "USD")

        with pytest.raises(AccountStateError):
            ledger.post_transfer(s, alice_usd.id, bob_eur.id, 500, "USD")

        with pytest.raises(LedgerError):
            ledger.post_journal_entry(
                s,
                entry_type="TRANSFER",
                currency="USD",
                legs=[PostingLeg(alice_usd.id, -10.5, "USD"), PostingLeg(alice_usd.id, 10.5, "USD")],  # type: ignore[arg-type]
            )


def test_postgres_triggers_enforce_zero_sum_and_immutability(pg_engine_and_factory) -> None:
    engine, factory = pg_engine_and_factory
    if engine.dialect.name != "postgresql":
        pytest.skip("PostgreSQL trigger test")

    ledger = LedgerService()
    with session_scope(factory) as s:
        ledger.bootstrap_system_accounts(s, "USD")
        alice, _ = ledger.create_user_accounts(s, "alice_trig", "USD")
        entry = ledger.deposit(s, alice.id, 5_000, "USD")
        entry_id = entry.id
        alice_id = alice.id

    # 1. Attempting raw unbalanced SQL insert must be rejected at COMMIT by deferred trigger
    with pytest.raises(DBAPIError):
        with session_scope(factory) as s:
            s.add(JournalEntry(id="je_bad_unbalanced", entry_type="TRANSFER", currency="USD"))
            s.flush()
            s.add(
                LedgerLine(
                    journal_entry_id="je_bad_unbalanced",
                    account_id=alice_id,
                    currency="USD",
                    signed_amount_minor=100,
                    direction="CREDIT",
                    balance_after_minor=5100,
                )
            )

    # 2. Attempting UPDATE or DELETE on ledger_lines must be blocked by append-only trigger
    with pytest.raises(DBAPIError):
        with session_scope(factory) as s:
            s.execute(text("UPDATE ledger_lines SET signed_amount_minor = 999 WHERE journal_entry_id = :eid"), {"eid": entry_id})

    with pytest.raises(DBAPIError):
        with session_scope(factory) as s:
            s.execute(text("DELETE FROM journal_entries WHERE id = :eid"), {"eid": entry_id})
