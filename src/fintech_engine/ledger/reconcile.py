"""Ledger reconciliation auditor verifying all 5 accounting & cryptographic tamper-evidence invariants."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fintech_engine.db.models import Account, Hold, JournalEntry, LedgerCheckpoint, LedgerLine
from fintech_engine.ledger.service import compute_entry_hash


def compute_merkle_root(hashes: list[str]) -> str:
    """Compute binary SHA-256 Merkle root over an ordered list of entry hashes."""
    if not hashes:
        return hashlib.sha256(b"EMPTY_LEDGER").hexdigest()
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[str] = []
        for i in range(0, len(level), 2):
            combined = f"{level[i]}:{level[i + 1]}".encode()
            next_level.append(hashlib.sha256(combined).hexdigest())
        level = next_level
    return level[0]


def create_merkle_checkpoint(session: Session, tenant_id: str = "default") -> LedgerCheckpoint | None:
    """Persist a tamper-evident Merkle root checkpoint covering all posted journal entries for tenant."""
    entries = list(
        session.execute(
            select(JournalEntry).order_by(JournalEntry.created_at.asc(), JournalEntry.id.asc())
        )
        .scalars()
        .all()
    )
    if not entries:
        return None
    root = compute_merkle_root([e.entry_hash for e in entries])
    cp = LedgerCheckpoint(
        tenant_id=tenant_id,
        entry_count=len(entries),
        last_entry_id=entries[-1].id,
        merkle_root=root,
    )
    session.add(cp)
    session.flush()
    return cp


@dataclass
class ReconciliationReport:
    passed: bool
    trial_balance_by_currency: dict[str, int]
    mismatched_accounts: list[dict[str, Any]]
    mismatched_holds: list[dict[str, Any]]
    corrupted_entry_hashes: list[str]
    failed_merkle_checkpoints: list[int]
    total_accounts: int
    total_ledger_lines: int
    total_open_holds: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "trial_balance_by_currency": self.trial_balance_by_currency,
            "mismatched_accounts": self.mismatched_accounts,
            "mismatched_holds": self.mismatched_holds,
            "corrupted_entry_hashes": self.corrupted_entry_hashes,
            "failed_merkle_checkpoints": self.failed_merkle_checkpoints,
            "total_accounts": self.total_accounts,
            "total_ledger_lines": self.total_ledger_lines,
            "total_open_holds": self.total_open_holds,
        }


def run_reconciliation(session: Session) -> ReconciliationReport:
    """Verify all 5 production ledger invariants:
    1. Global trial balance: SUM(signed_amount_minor) == 0 per currency.
    2. Materialized balance integrity: accounts.balance_minor == SUM(ledger_lines) for every account.
    3. Hold integrity: held_account.balance_minor == SUM(OPEN holds) for every hold account.
    4. Per-entry cryptographic digest integrity: every journal_entry.entry_hash matches its ledger_lines.
    5. Merkle checkpoint integrity: every saved LedgerCheckpoint Merkle root still matches its prefix.
    """
    tb_rows = session.execute(
        select(LedgerLine.currency, func.coalesce(func.sum(LedgerLine.signed_amount_minor), 0)).group_by(
            LedgerLine.currency
        )
    ).all()
    trial_balance = {str(ccy): int(net) for ccy, net in tb_rows}

    line_sums_rows = session.execute(
        select(LedgerLine.account_id, func.coalesce(func.sum(LedgerLine.signed_amount_minor), 0)).group_by(
            LedgerLine.account_id
        )
    ).all()
    line_sums = {str(aid): int(total) for aid, total in line_sums_rows}

    accounts = list(session.execute(select(Account)).scalars().all())
    mismatched_accounts: list[dict[str, Any]] = []
    for acct in accounts:
        expected = line_sums.get(acct.id, 0)
        if acct.balance_minor != expected:
            mismatched_accounts.append(
                {
                    "account_id": acct.id,
                    "code": acct.code,
                    "materialized_balance_minor": acct.balance_minor,
                    "ledger_lines_sum_minor": expected,
                    "drift_minor": acct.balance_minor - expected,
                }
            )

    open_holds_rows = session.execute(
        select(Hold.held_account_id, func.coalesce(func.sum(Hold.amount_minor), 0))
        .where(Hold.status == "OPEN")
        .group_by(Hold.held_account_id)
    ).all()
    open_hold_sums = {str(aid): int(total) for aid, total in open_holds_rows}

    mismatched_holds: list[dict[str, Any]] = []
    for acct in accounts:
        if acct.account_type == "HOLD":
            expected_held = open_hold_sums.get(acct.id, 0)
            if acct.balance_minor != expected_held:
                mismatched_holds.append(
                    {
                        "held_account_id": acct.id,
                        "balance_minor": acct.balance_minor,
                        "open_holds_sum_minor": expected_held,
                    }
                )

    entries = list(
        session.execute(
            select(JournalEntry).order_by(JournalEntry.created_at.asc(), JournalEntry.id.asc())
        )
        .scalars()
        .all()
    )
    lines_by_entry: dict[str, list[tuple[str, str, int]]] = {}
    for line in session.execute(select(LedgerLine)).scalars().all():
        lines_by_entry.setdefault(line.journal_entry_id, []).append(
            (line.account_id, line.currency, line.signed_amount_minor)
        )

    corrupted_hashes: list[str] = []
    for entry in entries:
        expected_hash = compute_entry_hash(
            entry.id, entry.entry_type, entry.currency, lines_by_entry.get(entry.id, [])
        )
        if entry.entry_hash != expected_hash:
            corrupted_hashes.append(entry.id)

    # 5. Verify Merkle checkpoints (detects whole-entry deletions or historical reordering)
    checkpoints = list(
        session.execute(select(LedgerCheckpoint).order_by(LedgerCheckpoint.id.asc())).scalars().all()
    )
    failed_checkpoints: list[int] = []
    for cp in checkpoints:
        if len(entries) < cp.entry_count:
            failed_checkpoints.append(cp.id)
            continue
        prefix = entries[: cp.entry_count]
        if prefix[-1].id != cp.last_entry_id:
            failed_checkpoints.append(cp.id)
            continue
        actual_root = compute_merkle_root([e.entry_hash for e in prefix])
        if actual_root != cp.merkle_root:
            failed_checkpoints.append(cp.id)

    total_lines = int(session.execute(select(func.count(LedgerLine.id))).scalar_one())
    total_open_holds = int(
        session.execute(select(func.count(Hold.id)).where(Hold.status == "OPEN")).scalar_one()
    )

    tb_ok = all(net == 0 for net in trial_balance.values())
    passed = (
        tb_ok
        and len(mismatched_accounts) == 0
        and len(mismatched_holds) == 0
        and len(corrupted_hashes) == 0
        and len(failed_checkpoints) == 0
    )

    return ReconciliationReport(
        passed=passed,
        trial_balance_by_currency=trial_balance,
        mismatched_accounts=mismatched_accounts,
        mismatched_holds=mismatched_holds,
        corrupted_entry_hashes=corrupted_hashes,
        failed_merkle_checkpoints=failed_checkpoints,
        total_accounts=len(accounts),
        total_ledger_lines=total_lines,
        total_open_holds=total_open_holds,
    )
