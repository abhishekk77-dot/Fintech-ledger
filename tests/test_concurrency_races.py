"""Real PostgreSQL concurrency torture tests: double-spend, circular-transfer deadlocks & double-capture."""

from __future__ import annotations

import concurrent.futures

from sqlalchemy import event

from fintech_engine.db.models import Account
from fintech_engine.db.session import session_scope
from fintech_engine.ledger.reconcile import run_reconciliation
from fintech_engine.ledger.service import HoldStateError, InsufficientFundsError, LedgerService


def test_50_concurrent_double_spend_and_50_circular_transfers_zero_deadlocks(pg_engine_and_factory) -> None:
    _, factory = pg_engine_and_factory
    ledger = LedgerService()

    with session_scope(factory) as s:
        ledger.bootstrap_system_accounts(s, "USD")
        a_av, _ = ledger.create_user_accounts(s, "race_a", "USD")
        b_av, _ = ledger.create_user_accounts(s, "race_b", "USD")
        ds_av, _ = ledger.create_user_accounts(s, "race_ds", "USD")
        ledger.deposit(s, a_av.id, 1_000_000, "USD")
        ledger.deposit(s, b_av.id, 1_000_000, "USD")
        ledger.deposit(s, ds_av.id, 10_000, "USD")  # $100.00 -> exactly five $20 transfers allowed
        a_id, b_id, ds_id = a_av.id, b_av.id, ds_av.id

    def double_spend(i: int) -> str:
        try:
            with session_scope(factory) as s:
                ledger.post_transfer(
                    s, ds_id, b_id, 2_000, "USD", charge_fee=False, idempotency_key=f"ds-{i}"
                )
            return "OK"
        except InsufficientFundsError:
            return "REJECTED"

    def circular(i: int) -> str:
        src, dst = (a_id, b_id) if i % 2 == 0 else (b_id, a_id)
        with session_scope(factory) as s:
            ledger.post_transfer(
                s, src, dst, 1_000, "USD", charge_fee=True, idempotency_key=f"circ-{i}"
            )
        return "OK"

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        ds_futs = [pool.submit(double_spend, i) for i in range(50)]
        circ_futs = [pool.submit(circular, i) for i in range(50)]
        ds_out = [f.result() for f in ds_futs]
        circ_out = [f.result() for f in circ_futs]

    # Exact 5 succeeded, 45 cleanly rejected; ZERO deadlocks on 50 opposing circular transfers!
    assert ds_out.count("OK") == 5
    assert ds_out.count("REJECTED") == 45
    assert circ_out.count("OK") == 50

    with session_scope(factory) as s:
        ds_final = s.get(Account, ds_id)
        assert ds_final is not None and ds_final.balance_minor == 0
        rec = run_reconciliation(s)
        assert rec.passed is True
        assert rec.trial_balance_by_currency == {"USD": 0}


def test_20_concurrent_hold_captures_prevent_double_capture(pg_engine_and_factory) -> None:
    _, factory = pg_engine_and_factory
    ledger = LedgerService()

    with session_scope(factory) as s:
        ledger.bootstrap_system_accounts(s, "USD")
        src_av, src_held = ledger.create_user_accounts(s, "hold_src", "USD")
        dst_av, _ = ledger.create_user_accounts(s, "hold_dst", "USD")
        ledger.deposit(s, src_av.id, 50_000, "USD")
        _, hold = ledger.place_hold(s, src_av.id, src_held.id, dst_av.id, 10_000, "USD", charge_fee=False)
        hold_id, dst_id = hold.id, dst_av.id

    def attempt_capture(_: int) -> str:
        try:
            with session_scope(factory) as s:
                ledger.capture_hold(s, hold_id)
            return "CAPTURED"
        except HoldStateError:
            return "ALREADY_RESOLVED"

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(attempt_capture, range(20)))

    assert results.count("CAPTURED") == 1
    assert results.count("ALREADY_RESOLVED") == 19

    with session_scope(factory) as s:
        dst_final = s.get(Account, dst_id)
        assert dst_final is not None and dst_final.balance_minor == 10_000
        assert run_reconciliation(s).passed is True


def test_reconciliation_does_not_report_drift_for_concurrent_transfer(pg_engine_and_factory) -> None:
    _, factory = pg_engine_and_factory
    ledger = LedgerService()
    with session_scope(factory) as s:
        sender, _ = ledger.create_user_accounts(s, "audit_sender", "USD")
        recipient, _ = ledger.create_user_accounts(s, "audit_recipient", "USD")
        ledger.deposit(s, sender.id, 10_000, "USD")

    committed = False

    def post_after_balance_query(conn, cursor, statement, parameters, context, executemany):
        nonlocal committed
        if not committed and "GROUP BY ledger_lines.account_id" in statement:
            with session_scope(factory) as writer:
                ledger.post_transfer(writer, sender.id, recipient.id, 1_000, "USD", charge_fee=False)
            committed = True

    with session_scope(factory) as reader:
        connection = reader.connection()
        event.listen(connection, "after_cursor_execute", post_after_balance_query)
        try:
            assert run_reconciliation(reader).passed
            assert committed
        finally:
            event.remove(connection, "after_cursor_execute", post_after_balance_query)
