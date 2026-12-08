"""Ledger reconciliation auditor verifying all 5 accounting & cryptographic tamper-evidence invariants."""

from __future__ import annotations

import hashlib
import hmac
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


def generate_merkle_proof(hashes: list[str], leaf_index: int) -> list[dict[str, str]]:
    """Generate an O(log N) Merkle inclusion proof (ordered left/right sibling hashes) for leaf_index."""
    if not hashes or leaf_index < 0 or leaf_index >= len(hashes):
        raise ValueError(f"Invalid leaf_index={leaf_index} for tree of size {len(hashes)}.")
    level = list(hashes)
    idx = leaf_index
    siblings: list[dict[str, str]] = []
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        if idx % 2 == 0:
            siblings.append({"position": "right", "hash": level[idx + 1]})
        else:
            siblings.append({"position": "left", "hash": level[idx - 1]})
        next_level: list[str] = []
        for i in range(0, len(level), 2):
            combined = f"{level[i]}:{level[i + 1]}".encode()
            next_level.append(hashlib.sha256(combined).hexdigest())
        level = next_level
        idx //= 2
    return siblings


def verify_merkle_inclusion_proof(
    entry_hash: str,
    siblings: list[dict[str, str]],
    expected_merkle_root: str,
) -> bool:
    """Standalone zero-DB cryptographic verifier: proves `entry_hash` is sealed in `expected_merkle_root`."""
    current = entry_hash
    for step in siblings:
        pos = step.get("position")
        sib = step.get("hash", "")
        if pos == "left":
            combined = f"{sib}:{current}".encode()
        elif pos == "right":
            combined = f"{current}:{sib}".encode()
        else:
            return False
        current = hashlib.sha256(combined).hexdigest()
    return hmac.compare_digest(current, expected_merkle_root)


def _checkpoint_entries(
    checkpoint: LedgerCheckpoint,
    entries: list[JournalEntry],
    entries_by_id: dict[str, JournalEntry],
) -> list[JournalEntry]:
    if checkpoint.entry_ids_json is None:
        members = entries[: checkpoint.entry_count]
    else:
        members = [entries_by_id[entry_id] for entry_id in checkpoint.entry_ids_json if entry_id in entries_by_id]
    if (
        not members
        or len(members) != checkpoint.entry_count
        or len({member.id for member in members}) != len(members)
        or members[-1].id != checkpoint.last_entry_id
        or any(member.tenant_id != checkpoint.tenant_id for member in members)
    ):
        raise ValueError(f"Checkpoint {checkpoint.id} membership does not match ledger history.")
    return members


def build_merkle_inclusion_proof(
    session: Session,
    entry_id: str,
    checkpoint_id: int | None = None,
) -> dict[str, Any]:
    """Build a verifiable Merkle inclusion receipt for a sealed JournalEntry in the current RLS namespace."""
    entry = session.get(JournalEntry, entry_id)
    if entry is None:
        raise LookupError(f"Journal entry '{entry_id}' not found.")

    query = select(LedgerCheckpoint).where(LedgerCheckpoint.tenant_id == entry.tenant_id)
    if checkpoint_id is not None:
        query = query.where(LedgerCheckpoint.id == checkpoint_id)
    checkpoints = session.scalars(query.order_by(LedgerCheckpoint.id.desc())).all()
    if checkpoint_id is not None and not checkpoints:
        raise LookupError(f"Merkle checkpoint {checkpoint_id} not found.")

    entries = list(
        session.execute(
            select(JournalEntry)
            .where(JournalEntry.tenant_id == entry.tenant_id)
            .order_by(JournalEntry.created_at.asc(), JournalEntry.id.asc())
        )
        .scalars()
        .all()
    )
    entries_by_id = {entry.id: entry for entry in entries}
    legacy_index = next(index for index, member in enumerate(entries) if member.id == entry.id)
    for cp in checkpoints:
        if cp.entry_ids_json is None:
            included = legacy_index < cp.entry_count
        else:
            included = entry_id in cp.entry_ids_json
        if included:
            members = _checkpoint_entries(cp, entries, entries_by_id)
            break
    else:
        if checkpoint_id is not None:
            raise LookupError(f"Journal entry '{entry_id}' is not included in checkpoint {checkpoint_id}.")
        raise LookupError(f"Journal entry '{entry_id}' has not yet been sealed into a Merkle checkpoint.")

    leaf_index = next(index for index, member in enumerate(members) if member.id == entry_id)
    siblings = generate_merkle_proof([member.entry_hash for member in members], leaf_index)

    # Also independently verify entry_hash against its immutable ledger_lines
    lines = list(
        session.execute(select(LedgerLine).where(LedgerLine.journal_entry_id == entry.id)).scalars().all()
    )
    expected_entry_hash = compute_entry_hash(
        entry.id,
        entry.entry_type,
        entry.currency,
        [(ln.account_id, ln.currency, ln.signed_amount_minor) for ln in lines],
    )
    entry_hash_valid = hmac.compare_digest(entry.entry_hash, expected_entry_hash)
    merkle_valid = verify_merkle_inclusion_proof(entry.entry_hash, siblings, cp.merkle_root)

    return {
        "entry_id": entry.id,
        "entry_type": entry.entry_type,
        "currency": entry.currency,
        "entry_hash": entry.entry_hash,
        "entry_hash_valid": entry_hash_valid,
        "checkpoint_id": cp.id,
        "checkpoint_entry_count": cp.entry_count,
        "leaf_index": leaf_index,
        "merkle_root": cp.merkle_root,
        "siblings": siblings,
        "verified": bool(entry_hash_valid and merkle_valid),
        "algorithm": "SHA-256(left:right)",
    }


def create_merkle_checkpoint(session: Session, tenant_id: str = "default") -> LedgerCheckpoint | None:
    """Persist a tamper-evident Merkle root checkpoint covering all posted journal entries for tenant."""
    entries = list(
        session.execute(
            select(JournalEntry)
            .where(JournalEntry.tenant_id == tenant_id)
            .order_by(JournalEntry.created_at.asc(), JournalEntry.id.asc())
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
        entry_ids_json=[entry.id for entry in entries],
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
    5. Merkle checkpoint integrity: every saved root still matches its checkpoint membership.
    """
    tb_rows = session.execute(
        select(LedgerLine.currency, func.coalesce(func.sum(LedgerLine.signed_amount_minor), 0)).group_by(
            LedgerLine.currency
        )
    ).all()
    trial_balance = {str(ccy): int(net) for ccy, net in tb_rows}

    line_sums = (
        select(LedgerLine.account_id, func.sum(LedgerLine.signed_amount_minor).label("net_minor")).group_by(
            LedgerLine.account_id
        )
    ).subquery()
    open_hold_sums = (
        select(Hold.held_account_id, func.sum(Hold.amount_minor).label("open_minor"))
        .where(Hold.status == "OPEN")
        .group_by(Hold.held_account_id)
    ).subquery()
    # Compare balances and their supporting rows in one statement snapshot.
    balances = session.execute(
        select(
            Account.id,
            Account.code,
            Account.balance_minor,
            Account.account_type,
            func.coalesce(line_sums.c.net_minor, 0),
            func.coalesce(open_hold_sums.c.open_minor, 0),
        )
        .outerjoin(line_sums, line_sums.c.account_id == Account.id)
        .outerjoin(open_hold_sums, open_hold_sums.c.held_account_id == Account.id)
    ).all()

    mismatched_accounts: list[dict[str, Any]] = []
    mismatched_holds: list[dict[str, Any]] = []
    for account_id, code, balance, account_type, expected_balance, expected_held in balances:
        if balance != expected_balance:
            mismatched_accounts.append(
                {
                    "account_id": account_id,
                    "code": code,
                    "materialized_balance_minor": balance,
                    "ledger_lines_sum_minor": int(expected_balance),
                    "drift_minor": balance - int(expected_balance),
                }
            )
        if account_type == "HOLD" and balance != expected_held:
            mismatched_holds.append(
                {
                    "held_account_id": account_id,
                    "balance_minor": balance,
                    "open_holds_sum_minor": int(expected_held),
                }
            )

    checkpoints = session.scalars(select(LedgerCheckpoint).order_by(LedgerCheckpoint.id.asc())).all()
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
    entries_by_id = {entry.id: entry for entry in entries}
    entries_by_tenant: dict[str, list[JournalEntry]] = {}
    for entry in entries:
        entries_by_tenant.setdefault(entry.tenant_id, []).append(entry)
    failed_checkpoints: list[int] = []
    for cp in checkpoints:
        try:
            members = _checkpoint_entries(cp, entries_by_tenant.get(cp.tenant_id, []), entries_by_id)
        except ValueError:
            failed_checkpoints.append(cp.id)
            continue
        actual_root = compute_merkle_root([entry.entry_hash for entry in members])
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
        total_accounts=len(balances),
        total_ledger_lines=total_lines,
        total_open_holds=total_open_holds,
    )
