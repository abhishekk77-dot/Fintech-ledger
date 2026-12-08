"""Core ACID Double-Entry Ledger Engine: bitemporal, hash-chained, partial holds, expiration & 4-leg FX."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fintech_engine.config import LedgerConfig
from fintech_engine.db.models import (
    Account,
    Dispute,
    Hold,
    JournalEntry,
    LedgerLine,
    OutboxEvent,
    RiskAssessment,
    SpendingMandate,
)


class LedgerError(Exception):
    """Base domain exception for ledger violations."""


class InsufficientFundsError(LedgerError):
    """Raised when an account with allow_negative=False lacks sufficient balance."""


class AccountStateError(LedgerError):
    """Raised when an account is missing, frozen/closed, or has mismatched currency."""


class DailyLimitExceededError(LedgerError):
    """Raised when outbound 24h transfer volume exceeds account daily limit."""


class HoldStateError(LedgerError):
    """Raised when attempting to capture/release a non-existent or already-resolved hold."""


class MandateViolationError(LedgerError):
    """Raised when an AI-agent transfer violates a SpendingMandate's budget, recipient, expiry, or status."""


@dataclass(frozen=True)
class PostingLeg:
    """A single debit (signed_amount_minor < 0) or credit (> 0) leg."""

    account_id: str
    signed_amount_minor: int
    currency: str = "USD"


def system_funding_code(currency: str = "USD") -> str:
    return f"SYSTEM:EXTERNAL_FUNDING:{currency.upper()}"


def system_fx_clearing_code(currency: str = "USD") -> str:
    return f"SYSTEM:FX_CLEARING:{currency.upper()}"


def system_chargeback_loss_code(currency: str = "USD") -> str:
    return f"SYSTEM:CHARGEBACK_LOSS:{currency.upper()}"


def system_fee_shard_code(currency: str, shard_idx: int) -> str:
    return f"SYSTEM:PLATFORM_FEE:{currency.upper()}:{shard_idx:02d}"


def user_available_code(owner_id: str, currency: str = "USD") -> str:
    return f"USER:{owner_id}:AVAILABLE:{currency.upper()}"


def user_held_code(owner_id: str, currency: str = "USD") -> str:
    return f"USER:{owner_id}:HELD:{currency.upper()}"


def pick_fee_shard(entry_id: str, shard_count: int) -> int:
    digest = hashlib.blake2b(entry_id.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % max(1, shard_count)


def compute_entry_hash(
    entry_id: str,
    entry_type: str,
    currency: str,
    legs: list[tuple[str, str, int]],
) -> str:
    """Tamper-evident SHA-256 digest over canonical journal entry & sorted legs."""
    canonical = json.dumps(
        {
            "id": entry_id,
            "entry_type": entry_type,
            "currency": currency.upper(),
            "legs": sorted((aid, ccy.upper(), int(amt)) for aid, ccy, amt in legs),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _tenant_id_prefix(tenant_id: str) -> str:
    if not tenant_id or tenant_id == "default":
        return ""
    return hashlib.blake2b(tenant_id.encode("utf-8"), digest_size=4).hexdigest() + "_"


def make_system_account_id(kind: str, currency: str, tenant_id: str = "default", shard: int | None = None) -> str:
    pfx = _tenant_id_prefix(tenant_id)
    if shard is not None:
        return f"acct_{pfx}{kind}_{currency.lower()}_{shard:02d}"
    return f"acct_{pfx}{kind}_{currency.lower()}"


def make_user_account_id(owner_id: str, kind: str, currency: str, tenant_id: str = "default") -> str:
    pfx = _tenant_id_prefix(tenant_id)
    return f"acct_{pfx}{owner_id}_{kind}_{currency.lower()}"


class LedgerService:
    """Production multi-tenant double-entry ledger service (PostgreSQL RLS compatible)."""

    def __init__(self, config: LedgerConfig | None = None) -> None:
        self.config = config or LedgerConfig()

    def bootstrap_system_accounts(
        self, session: Session, currency: str | None = None, tenant_id: str = "default"
    ) -> dict[str, Account]:
        """Ensure external funding, FX clearing, chargeback loss, and 16-way sharded fee sinks exist for tenant."""
        ccy = (currency or self.config.default_currency).upper()
        created: dict[str, Account] = {}

        for kind, code, acct_type, allow_neg in [
            ("funding", system_funding_code(ccy), "CLEARING", True),
            ("fx", system_fx_clearing_code(ccy), "FX_CLEARING", True),
            ("cbloss", system_chargeback_loss_code(ccy), "ASSET", True),
        ]:
            acct_id = make_system_account_id(kind, ccy, tenant_id)
            acct = session.execute(
                select(Account).where(Account.tenant_id == tenant_id, Account.code == code)
            ).scalar_one_or_none()
            if acct is None:
                acct = Account(
                    id=acct_id,
                    tenant_id=tenant_id,
                    code=code,
                    owner_id="SYSTEM",
                    account_type=acct_type,
                    currency=ccy,
                    allow_negative=allow_neg,
                    is_hot_sink=True,
                    status="ACTIVE",
                    balance_minor=0,
                )
                session.add(acct)
            created[code] = acct

        for shard in range(self.config.fee_shard_count):
            code = system_fee_shard_code(ccy, shard)
            acct = session.execute(
                select(Account).where(Account.tenant_id == tenant_id, Account.code == code)
            ).scalar_one_or_none()
            if acct is None:
                acct = Account(
                    id=make_system_account_id("fee", ccy, tenant_id, shard=shard),
                    tenant_id=tenant_id,
                    code=code,
                    owner_id="SYSTEM",
                    account_type="REVENUE",
                    currency=ccy,
                    allow_negative=False,
                    is_hot_sink=True,
                    status="ACTIVE",
                    balance_minor=0,
                )
                session.add(acct)
            created[code] = acct

        session.flush()
        return created

    def create_user_accounts(
        self,
        session: Session,
        owner_id: str,
        currency: str | None = None,
        tenant_id: str = "default",
    ) -> tuple[Account, Account]:
        """Create deterministic AVAILABLE and HELD sub-accounts for a user/merchant inside tenant."""
        ccy = (currency or self.config.default_currency).upper()
        avail_code = user_available_code(owner_id, ccy)
        held_code = user_held_code(owner_id, ccy)

        avail = session.execute(
            select(Account).where(Account.tenant_id == tenant_id, Account.code == avail_code)
        ).scalar_one_or_none()
        if avail is None:
            avail = Account(
                id=make_user_account_id(owner_id, "avail", ccy, tenant_id),
                tenant_id=tenant_id,
                code=avail_code,
                owner_id=owner_id,
                account_type="LIABILITY",
                currency=ccy,
                allow_negative=False,
                is_hot_sink=False,
                status="ACTIVE",
                balance_minor=0,
            )
            session.add(avail)

        held = session.execute(
            select(Account).where(Account.tenant_id == tenant_id, Account.code == held_code)
        ).scalar_one_or_none()
        if held is None:
            held = Account(
                id=make_user_account_id(owner_id, "held", ccy, tenant_id),
                tenant_id=tenant_id,
                code=held_code,
                owner_id=owner_id,
                account_type="HOLD",
                currency=ccy,
                allow_negative=False,
                is_hot_sink=False,
                status="ACTIVE",
                balance_minor=0,
            )
            session.add(held)

        session.flush()
        return avail, held

    def get_balance_as_of(self, session: Session, account_id: str, effective_at: datetime) -> int:
        """Bitemporal point-in-time balance reconstruction as of economic timestamp `effective_at`."""
        ts = effective_at if effective_at.tzinfo is not None else effective_at.replace(tzinfo=UTC)
        stmt = select(func.coalesce(func.sum(LedgerLine.signed_amount_minor), 0)).where(
            LedgerLine.account_id == account_id,
            LedgerLine.effective_at <= ts,
        )
        return int(session.execute(stmt).scalar_one())

    def _lock_accounts_ordered(self, session: Session, account_ids: list[str]) -> dict[str, Account]:
        """Lock accounts in strictly ascending account_id order with populate_existing=True."""
        unique_sorted = sorted(set(account_ids))
        q = (
            select(Account)
            .where(Account.id.in_(unique_sorted))
            .order_by(Account.id.asc())
            .execution_options(populate_existing=True)
        )
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            q = q.with_for_update()
        rows = list(session.execute(q).scalars().all())
        by_id = {a.id: a for a in rows}
        missing = [aid for aid in unique_sorted if aid not in by_id]
        if missing:
            raise AccountStateError(f"Accounts not found: {missing}")
        return by_id

    def create_mandate(
        self,
        session: Session,
        *,
        agent_id: str,
        source_account_id: str,
        currency: str,
        max_per_tx_minor: int,
        max_daily_minor: int,
        max_total_minor: int,
        allowed_recipient_owners: list[str] | None = None,
        expires_in_hours: int = 24,
        tenant_id: str = "default",
    ) -> SpendingMandate:
        """Create a scoped AI-agent spending mandate bound to a source account."""
        acct = session.get(Account, source_account_id)
        if acct is None or acct.status != "ACTIVE":
            raise AccountStateError(f"Source account '{source_account_id}' not found or not ACTIVE.")
        ccy = currency.upper()
        if acct.currency.upper() != ccy:
            raise AccountStateError(
                f"Mandate currency '{ccy}' does not match source account currency '{acct.currency}'."
            )
        if not (0 < max_per_tx_minor <= max_daily_minor <= max_total_minor):
            raise MandateViolationError(
                "Invalid mandate caps: require 0 < max_per_tx_minor <= max_daily_minor <= max_total_minor."
            )
        mandate = SpendingMandate(
            id=f"mnd_{uuid.uuid4().hex[:20]}",
            tenant_id=tenant_id,
            agent_id=agent_id,
            source_account_id=source_account_id,
            currency=ccy,
            max_per_tx_minor=int(max_per_tx_minor),
            max_daily_minor=int(max_daily_minor),
            max_total_minor=int(max_total_minor),
            spent_total_minor=0,
            allowed_recipient_owners_json=list(allowed_recipient_owners or []),
            status="ACTIVE",
            expires_at=datetime.now(UTC) + timedelta(hours=max(1, int(expires_in_hours))),
        )
        session.add(mandate)
        session.flush()
        return mandate

    def _lock_mandate(self, session: Session, mandate_id: str) -> SpendingMandate:
        q = (
            select(SpendingMandate)
            .where(SpendingMandate.id == mandate_id)
            .execution_options(populate_existing=True)
        )
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            q = q.with_for_update()
        mandate = session.execute(q).scalar_one_or_none()
        if mandate is None:
            raise MandateViolationError(f"Spending mandate '{mandate_id}' not found.")
        return mandate

    def revoke_mandate(self, session: Session, mandate_id: str) -> SpendingMandate:
        mandate = self._lock_mandate(session, mandate_id)
        mandate.status = "REVOKED"
        mandate.revoked_at = datetime.now(UTC)
        session.flush()
        return mandate

    def _lock_and_consume_mandate(
        self,
        session: Session,
        *,
        mandate_id: str,
        source_account_id: str,
        destination_account_id: str,
        currency: str,
        amount_minor: int,
    ) -> SpendingMandate:
        """Atomically validate & reserve mandate budget under FOR UPDATE (lock order: Mandate -> Accounts)."""
        mandate = self._lock_mandate(session, mandate_id)
        now = datetime.now(UTC)
        if mandate.status != "ACTIVE":
            raise MandateViolationError(f"Spending mandate '{mandate_id}' is {mandate.status}, not ACTIVE.")
        exp = mandate.expires_at if mandate.expires_at.tzinfo else mandate.expires_at.replace(tzinfo=UTC)
        if exp <= now:
            raise MandateViolationError(f"Spending mandate '{mandate_id}' expired at {exp.isoformat()}.")
        if mandate.source_account_id != source_account_id:
            raise MandateViolationError(
                f"Mandate '{mandate_id}' is bound to account '{mandate.source_account_id}', not '{source_account_id}'."
            )
        if mandate.currency.upper() != currency.upper():
            raise MandateViolationError(
                f"Mandate '{mandate_id}' currency is {mandate.currency}, got {currency.upper()}."
            )
        if mandate.allowed_recipient_owners_json:
            dest_acct = session.get(Account, destination_account_id)
            if dest_acct is None or dest_acct.owner_id not in mandate.allowed_recipient_owners_json:
                raise MandateViolationError(
                    f"Destination owner '{dest_acct.owner_id if dest_acct else 'unknown'}' "
                    f"is not in mandate '{mandate_id}' recipient allowlist."
                )
        if amount_minor > mandate.max_per_tx_minor:
            raise MandateViolationError(
                f"Amount {amount_minor} exceeds mandate per-tx limit ({mandate.max_per_tx_minor})."
            )
        if mandate.spent_total_minor + amount_minor > mandate.max_total_minor:
            raise MandateViolationError(
                f"Mandate '{mandate_id}' total budget exceeded "
                f"({mandate.spent_total_minor + amount_minor} > {mandate.max_total_minor})."
            )

        # Credit a hold resolution only while its original debit is in the same window.
        since = now - timedelta(hours=24)
        authorization_in_window = (
            select(LedgerLine.id)
            .where(
                LedgerLine.journal_entry_id == Hold.hold_entry_id,
                LedgerLine.account_id == mandate.source_account_id,
                LedgerLine.signed_amount_minor < 0,
                LedgerLine.created_at >= since,
            )
            .exists()
        )
        debits = (
            select(func.coalesce(func.sum(-LedgerLine.signed_amount_minor), 0))
            .join(JournalEntry, JournalEntry.id == LedgerLine.journal_entry_id)
            .where(
                JournalEntry.mandate_id == mandate.id,
                LedgerLine.account_id == mandate.source_account_id,
                LedgerLine.created_at >= since,
                JournalEntry.entry_type.in_(["TRANSFER", "HOLD_PLACE"]),
                LedgerLine.signed_amount_minor < 0,
            )
        )
        refunds = select(func.coalesce(func.sum(Hold.amount_minor - Hold.captured_amount_minor), 0)).where(
            Hold.mandate_id == mandate.id,
            Hold.status.in_(["CAPTURED", "RELEASED", "EXPIRED"]),
            authorization_in_window,
        )
        net_spend = select(debits.scalar_subquery() - refunds.scalar_subquery())
        spent_24h = max(0, int(session.execute(net_spend).scalar_one()))
        if spent_24h + amount_minor > mandate.max_daily_minor:
            raise MandateViolationError(
                f"Mandate '{mandate_id}' 24h daily limit exceeded "
                f"({spent_24h + amount_minor} > {mandate.max_daily_minor})."
            )

        mandate.spent_total_minor += amount_minor
        if mandate.spent_total_minor >= mandate.max_total_minor:
            mandate.status = "EXHAUSTED"
        session.flush()
        return mandate

    def _refund_mandate_spend(self, session: Session, mandate_id: str, refund_minor: int) -> None:
        """Credit back unreleased/expired hold amount to a mandate (called BEFORE locking Accounts)."""
        if refund_minor <= 0:
            return
        mandate = self._lock_mandate(session, mandate_id)
        mandate.spent_total_minor = max(0, mandate.spent_total_minor - int(refund_minor))
        if (
            mandate.status == "EXHAUSTED"
            and mandate.revoked_at is None
            and mandate.spent_total_minor < mandate.max_total_minor
        ):
            mandate.status = "ACTIVE"
        session.flush()

    def _check_daily_outbound_limit(
        self,
        session: Session,
        account_id: str,
        new_debit_minor: int,
        daily_limit_override: int | None = None,
    ) -> None:
        """Linearizable 24h outbound spend check (called AFTER locking sender account row)."""
        limit = (
            self.config.daily_outbound_limit_minor
            if daily_limit_override is None
            else int(daily_limit_override)
        )
        if limit <= 0:
            return
        since = datetime.now(UTC) - timedelta(hours=24)
        stmt = select(func.coalesce(func.sum(-LedgerLine.signed_amount_minor), 0)).where(
            LedgerLine.account_id == account_id,
            LedgerLine.signed_amount_minor < 0,
            LedgerLine.created_at >= since,
        )
        spent_24h = int(session.execute(stmt).scalar_one())
        if spent_24h + new_debit_minor > limit:
            raise DailyLimitExceededError(
                f"Account {account_id} would exceed 24h outbound limit ({spent_24h + new_debit_minor} > {limit} minor units)."
            )

    def post_journal_entry(
        self,
        session: Session,
        entry_type: str,
        legs: list[PostingLeg],
        currency: str,
        entry_id: str | None = None,
        idempotency_key: str | None = None,
        parent_entry_id: str | None = None,
        mandate_id: str | None = None,
        description: str = "",
        metadata: dict[str, Any] | None = None,
        effective_at: datetime | None = None,
        enforce_daily_limit_for: str | None = None,
        daily_limit_override: int | None = None,
        outbox_event_type: str | None = None,
        tenant_id: str = "default",
    ) -> JournalEntry:
        """Atomically validate, lock accounts in sorted order, post balanced lines, hash, and write outbox."""
        if len(legs) < 2:
            raise LedgerError("Double-entry journal requires at least 2 legs.")
        ccy = currency.upper()
        eff_ts = effective_at or datetime.now(UTC)
        if eff_ts.tzinfo is None:
            eff_ts = eff_ts.replace(tzinfo=UTC)

        # Verify strict integer minor units and zero-sum PER CURRENCY
        net_by_ccy: dict[str, int] = {}
        count_by_ccy: dict[str, int] = {}
        for leg in legs:
            if not isinstance(leg.signed_amount_minor, int) or isinstance(leg.signed_amount_minor, bool):
                raise LedgerError("Amounts must be strict integer minor units (no floats).")
            if leg.signed_amount_minor == 0:
                raise LedgerError("Ledger leg amount cannot be zero.")
            leg_ccy = leg.currency.upper()
            net_by_ccy[leg_ccy] = net_by_ccy.get(leg_ccy, 0) + leg.signed_amount_minor
            count_by_ccy[leg_ccy] = count_by_ccy.get(leg_ccy, 0) + 1
        if any(net != 0 for net in net_by_ccy.values()) or any(cnt < 2 for cnt in count_by_ccy.values()):
            raise LedgerError(f"Unbalanced journal entry: net={net_by_ccy}, counts={count_by_ccy}")

        # Deadlock-free ordered row locking
        accounts = self._lock_accounts_ordered(session, [leg.account_id for leg in legs])

        for leg in legs:
            acct = accounts[leg.account_id]
            if acct.status != "ACTIVE":
                raise AccountStateError(f"Account {acct.id} is {acct.status}, not ACTIVE.")
            if acct.currency.upper() != leg.currency.upper():
                raise AccountStateError(
                    f"Currency mismatch for account {acct.id}: expected {acct.currency}, got {leg.currency}."
                )

        if enforce_daily_limit_for is not None:
            total_debit = sum(
                -leg.signed_amount_minor
                for leg in legs
                if leg.account_id == enforce_daily_limit_for and leg.signed_amount_minor < 0
            )
            if total_debit > 0:
                self._check_daily_outbound_limit(
                    session,
                    enforce_daily_limit_for,
                    total_debit,
                    daily_limit_override=daily_limit_override,
                )

        deltas: dict[str, int] = {}
        for leg in legs:
            deltas[leg.account_id] = deltas.get(leg.account_id, 0) + leg.signed_amount_minor

        for acct_id, delta in deltas.items():
            acct = accounts[acct_id]
            projected = acct.balance_minor + delta
            if not acct.allow_negative and projected < 0:
                raise InsufficientFundsError(
                    f"Insufficient funds in {acct.id}: balance={acct.balance_minor}, delta={delta}."
                )

        eid = entry_id or f"je_{uuid.uuid4().hex}"
        entry_hash = compute_entry_hash(
            eid, entry_type, ccy, [(leg.account_id, leg.currency, leg.signed_amount_minor) for leg in legs]
        )
        entry = JournalEntry(
            id=eid,
            tenant_id=tenant_id,
            idempotency_key=idempotency_key,
            entry_type=entry_type,
            status="POSTED",
            currency=ccy,
            parent_entry_id=parent_entry_id,
            mandate_id=mandate_id,
            description=description,
            metadata_json=metadata or {},
            entry_hash=entry_hash,
            effective_at=eff_ts,
        )
        session.add(entry)
        session.flush()

        for leg in legs:
            acct = accounts[leg.account_id]
            acct.balance_minor += leg.signed_amount_minor
            line = LedgerLine(
                tenant_id=tenant_id,
                journal_entry_id=eid,
                account_id=acct.id,
                currency=leg.currency.upper(),
                signed_amount_minor=leg.signed_amount_minor,
                direction="DEBIT" if leg.signed_amount_minor < 0 else "CREDIT",
                balance_after_minor=acct.balance_minor,
                effective_at=eff_ts,
            )
            session.add(line)

        ev_type = outbox_event_type or f"ledger.{entry_type.lower()}.posted"
        session.add(
            OutboxEvent(
                tenant_id=tenant_id,
                event_type=ev_type,
                aggregate_id=eid,
                payload_json={
                    "tenant_id": tenant_id,
                    "journal_entry_id": eid,
                    "entry_type": entry_type,
                    "currency": ccy,
                    "effective_at": eff_ts.isoformat(),
                    "entry_hash": entry_hash,
                    "idempotency_key": idempotency_key,
                    "legs": [
                        {"account_id": leg.account_id, "currency": leg.currency.upper(), "signed_amount_minor": leg.signed_amount_minor}
                        for leg in legs
                    ],
                },
                published=False,
            )
        )
        session.flush()
        return entry

    def deposit(
        self,
        session: Session,
        destination_account_id: str,
        amount_minor: int,
        currency: str | None = None,
        idempotency_key: str | None = None,
        effective_at: datetime | None = None,
        description: str = "External deposit",
        tenant_id: str = "default",
    ) -> JournalEntry:
        if amount_minor <= 0:
            raise LedgerError("Deposit amount must be positive.")
        ccy = (currency or self.config.default_currency).upper()
        self.bootstrap_system_accounts(session, ccy, tenant_id=tenant_id)
        funding_acct_id = make_system_account_id("funding", ccy, tenant_id)
        return self.post_journal_entry(
            session=session,
            entry_type="DEPOSIT",
            currency=ccy,
            idempotency_key=idempotency_key,
            effective_at=effective_at,
            description=description,
            tenant_id=tenant_id,
            legs=[
                PostingLeg(funding_acct_id, -amount_minor, ccy),
                PostingLeg(destination_account_id, +amount_minor, ccy),
            ],
        )

    def compute_fee_minor(
        self, amount_minor: int, charge_fee: bool = True, fee_bps_override: int | None = None
    ) -> int:
        bps = self.config.platform_fee_bps if fee_bps_override is None else int(fee_bps_override)
        if not charge_fee or bps <= 0:
            return 0
        return (amount_minor * bps) // 10_000

    def post_transfer(
        self,
        session: Session,
        source_account_id: str,
        destination_account_id: str,
        amount_minor: int,
        currency: str | None = None,
        charge_fee: bool = True,
        fee_bps_override: int | None = None,
        daily_limit_override: int | None = None,
        mandate_id: str | None = None,
        idempotency_key: str | None = None,
        effective_at: datetime | None = None,
        description: str = "Transfer",
        metadata: dict[str, Any] | None = None,
        tenant_id: str = "default",
    ) -> JournalEntry:
        if source_account_id == destination_account_id:
            raise LedgerError("Source and destination accounts must differ.")
        if amount_minor <= 0:
            raise LedgerError("Transfer amount must be positive.")

        ccy = (currency or self.config.default_currency).upper()
        if mandate_id is not None:
            self._lock_and_consume_mandate(
                session,
                mandate_id=mandate_id,
                source_account_id=source_account_id,
                destination_account_id=destination_account_id,
                currency=ccy,
                amount_minor=amount_minor,
            )
        eid = f"je_{uuid.uuid4().hex}"
        fee_minor = self.compute_fee_minor(amount_minor, charge_fee=charge_fee, fee_bps_override=fee_bps_override)
        net_to_dest = amount_minor - fee_minor

        legs = [
            PostingLeg(source_account_id, -amount_minor, ccy),
            PostingLeg(destination_account_id, +net_to_dest, ccy),
        ]
        if fee_minor > 0:
            shard = pick_fee_shard(eid, self.config.fee_shard_count)
            fee_acct_id = make_system_account_id("fee", ccy, tenant_id, shard=shard)
            legs.append(PostingLeg(fee_acct_id, +fee_minor, ccy))

        return self.post_journal_entry(
            session=session,
            entry_id=eid,
            entry_type="TRANSFER",
            currency=ccy,
            idempotency_key=idempotency_key,
            mandate_id=mandate_id,
            effective_at=effective_at,
            description=description,
            metadata={**(metadata or {}), "fee_minor": fee_minor, "gross_amount_minor": amount_minor},
            enforce_daily_limit_for=source_account_id,
            daily_limit_override=daily_limit_override,
            tenant_id=tenant_id,
            legs=legs,
        )

    def post_fx_transfer(
        self,
        session: Session,
        source_account_id: str,
        destination_account_id: str,
        source_amount_minor: int,
        source_currency: str,
        destination_currency: str,
        fx_rate: str | Decimal,
        daily_limit_override: int | None = None,
        mandate_id: str | None = None,
        idempotency_key: str | None = None,
        effective_at: datetime | None = None,
        description: str = "Multi-currency FX transfer",
        tenant_id: str = "default",
    ) -> tuple[JournalEntry, int]:
        src_ccy = source_currency.upper()
        dst_ccy = destination_currency.upper()
        if src_ccy == dst_ccy:
            raise LedgerError("FX transfer requires distinct source and destination currencies.")
        if source_amount_minor <= 0:
            raise LedgerError("FX source amount must be positive.")

        rate = Decimal(str(fx_rate))
        if rate <= 0:
            raise LedgerError("FX rate must be strictly positive.")

        dest_amount_minor = int(
            (Decimal(source_amount_minor) * rate).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN)
        )
        if dest_amount_minor <= 0:
            raise LedgerError("Converted destination amount rounds to zero minor units.")

        if mandate_id is not None:
            self._lock_and_consume_mandate(
                session,
                mandate_id=mandate_id,
                source_account_id=source_account_id,
                destination_account_id=destination_account_id,
                currency=src_ccy,
                amount_minor=source_amount_minor,
            )

        self.bootstrap_system_accounts(session, src_ccy, tenant_id=tenant_id)
        self.bootstrap_system_accounts(session, dst_ccy, tenant_id=tenant_id)
        fx_src_id = make_system_account_id("fx", src_ccy, tenant_id)
        fx_dst_id = make_system_account_id("fx", dst_ccy, tenant_id)

        entry = self.post_journal_entry(
            session=session,
            entry_type="FX_TRANSFER",
            currency=src_ccy,
            idempotency_key=idempotency_key,
            mandate_id=mandate_id,
            effective_at=effective_at,
            description=description,
            tenant_id=tenant_id,
            metadata={
                "source_currency": src_ccy,
                "destination_currency": dst_ccy,
                "source_amount_minor": source_amount_minor,
                "destination_amount_minor": dest_amount_minor,
                "fx_rate": str(rate),
                "rounding": "ROUND_HALF_EVEN",
            },
            enforce_daily_limit_for=source_account_id,
            daily_limit_override=daily_limit_override,
            legs=[
                PostingLeg(source_account_id, -source_amount_minor, src_ccy),
                PostingLeg(fx_src_id, +source_amount_minor, src_ccy),
                PostingLeg(fx_dst_id, -dest_amount_minor, dst_ccy),
                PostingLeg(destination_account_id, +dest_amount_minor, dst_ccy),
            ],
        )
        return entry, dest_amount_minor

    def place_hold(
        self,
        session: Session,
        source_account_id: str,
        held_account_id: str,
        destination_account_id: str,
        amount_minor: int,
        currency: str | None = None,
        charge_fee: bool = True,
        fee_bps_override: int | None = None,
        daily_limit_override: int | None = None,
        mandate_id: str | None = None,
        idempotency_key: str | None = None,
        expires_at: datetime | None = None,
        effective_at: datetime | None = None,
        description: str = "Risk review hold",
        metadata: dict[str, Any] | None = None,
        tenant_id: str = "default",
    ) -> tuple[JournalEntry, Hold]:
        if amount_minor <= 0:
            raise LedgerError("Hold amount must be positive.")
        ccy = (currency or self.config.default_currency).upper()
        if mandate_id is not None:
            self._lock_and_consume_mandate(
                session,
                mandate_id=mandate_id,
                source_account_id=source_account_id,
                destination_account_id=destination_account_id,
                currency=ccy,
                amount_minor=amount_minor,
            )
        fee_bps = self.config.platform_fee_bps if fee_bps_override is None else int(fee_bps_override)
        authorized_fee_bps = max(0, fee_bps) if charge_fee else 0
        fee_minor = self.compute_fee_minor(amount_minor, fee_bps_override=authorized_fee_bps)
        exp_ts = expires_at or (datetime.now(UTC) + timedelta(hours=self.config.default_hold_ttl_hours))
        if exp_ts.tzinfo is None:
            exp_ts = exp_ts.replace(tzinfo=UTC)

        entry = self.post_journal_entry(
            session=session,
            entry_type="HOLD_PLACE",
            currency=ccy,
            idempotency_key=idempotency_key,
            mandate_id=mandate_id,
            effective_at=effective_at,
            description=description,
            tenant_id=tenant_id,
            metadata={
                **(metadata or {}),
                "destination_account_id": destination_account_id,
                "fee_minor": fee_minor,
                "gross_amount_minor": amount_minor,
            },
            enforce_daily_limit_for=source_account_id,
            daily_limit_override=daily_limit_override,
            legs=[
                PostingLeg(source_account_id, -amount_minor, ccy),
                PostingLeg(held_account_id, +amount_minor, ccy),
            ],
        )
        hold = Hold(
            id=f"hold_{uuid.uuid4().hex}",
            tenant_id=tenant_id,
            hold_entry_id=entry.id,
            source_account_id=source_account_id,
            held_account_id=held_account_id,
            destination_account_id=destination_account_id,
            currency=ccy,
            amount_minor=amount_minor,
            captured_amount_minor=0,
            fee_minor=fee_minor,
            fee_bps=authorized_fee_bps,
            status="OPEN",
            mandate_id=mandate_id,
            expires_at=exp_ts,
        )
        session.add(hold)
        session.flush()
        return entry, hold

    def _lock_open_hold(self, session: Session, hold_id: str) -> Hold:
        q = select(Hold).where(Hold.id == hold_id).execution_options(populate_existing=True)
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            q = q.with_for_update()
        hold = session.execute(q).scalar_one_or_none()
        if hold is None:
            raise HoldStateError(f"Hold {hold_id} not found.")
        if hold.status != "OPEN":
            raise HoldStateError(f"Hold {hold_id} is already {hold.status}.")
        return hold

    def capture_hold(
        self,
        session: Session,
        hold_id: str,
        capture_amount_minor: int | None = None,
        idempotency_key: str | None = None,
        description: str = "Hold captured after risk approval",
    ) -> tuple[JournalEntry, Hold]:
        """Atomically settle an OPEN hold (full OR partial capture, returning unused remainder to sender)."""
        hold = self._lock_open_hold(session, hold_id)
        expires_at = hold.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at <= datetime.now(UTC):
            raise HoldStateError(f"Hold {hold_id} has expired.")

        cap_amt = hold.amount_minor if capture_amount_minor is None else int(capture_amount_minor)
        if cap_amt <= 0 or cap_amt > hold.amount_minor:
            raise HoldStateError(
                f"Invalid capture_amount_minor={cap_amt}; must be in [1, {hold.amount_minor}]."
            )

        remainder = hold.amount_minor - cap_amt
        if remainder > 0 and hold.mandate_id is not None:
            self._refund_mandate_spend(session, hold.mandate_id, remainder)
        if cap_amt == hold.amount_minor:
            eff_fee = hold.fee_minor
        elif hold.fee_bps is not None:
            eff_fee = self.compute_fee_minor(cap_amt, fee_bps_override=hold.fee_bps)
        else:
            eff_fee = hold.fee_minor * cap_amt // hold.amount_minor
        net_to_dest = cap_amt - eff_fee

        eid = f"je_{uuid.uuid4().hex}"
        legs = [
            PostingLeg(hold.held_account_id, -hold.amount_minor, hold.currency),
            PostingLeg(hold.destination_account_id, +net_to_dest, hold.currency),
        ]
        if eff_fee > 0:
            shard = pick_fee_shard(eid, self.config.fee_shard_count)
            fee_acct_id = make_system_account_id("fee", hold.currency, hold.tenant_id, shard=shard)
            legs.append(PostingLeg(fee_acct_id, +eff_fee, hold.currency))
        if remainder > 0:
            legs.append(PostingLeg(hold.source_account_id, +remainder, hold.currency))

        entry = self.post_journal_entry(
            session=session,
            entry_id=eid,
            entry_type="HOLD_CAPTURE",
            currency=hold.currency,
            idempotency_key=idempotency_key,
            parent_entry_id=hold.hold_entry_id,
            mandate_id=hold.mandate_id,
            description=description,
            tenant_id=hold.tenant_id,
            metadata={
                "hold_id": hold.id,
                "captured_amount_minor": cap_amt,
                "released_remainder_minor": remainder,
                "fee_minor": eff_fee,
            },
            legs=legs,
        )
        hold.status = "CAPTURED"
        hold.captured_amount_minor = cap_amt
        hold.resolution_entry_id = entry.id
        hold.resolved_at = datetime.now(UTC)

        ra = session.execute(
            select(RiskAssessment).where(RiskAssessment.journal_entry_id == hold.hold_entry_id)
        ).scalar_one_or_none()
        if ra is not None and ra.true_label is None:
            ra.true_label = 0
        session.flush()
        return entry, hold

    def release_hold(
        self,
        session: Session,
        hold_id: str,
        idempotency_key: str | None = None,
        confirmed_fraud: bool = False,
        description: str = "Hold released back to sender",
    ) -> tuple[JournalEntry, Hold]:
        hold = self._lock_open_hold(session, hold_id)
        if hold.mandate_id is not None:
            self._refund_mandate_spend(session, hold.mandate_id, hold.amount_minor)
        entry = self.post_journal_entry(
            session=session,
            entry_type="HOLD_RELEASE",
            currency=hold.currency,
            idempotency_key=idempotency_key,
            parent_entry_id=hold.hold_entry_id,
            mandate_id=hold.mandate_id,
            description=description,
            tenant_id=hold.tenant_id,
            metadata={"hold_id": hold.id, "confirmed_fraud": confirmed_fraud},
            legs=[
                PostingLeg(hold.held_account_id, -hold.amount_minor, hold.currency),
                PostingLeg(hold.source_account_id, +hold.amount_minor, hold.currency),
            ],
        )
        hold.status = "RELEASED"
        hold.resolution_entry_id = entry.id
        hold.resolved_at = datetime.now(UTC)
        if confirmed_fraud:
            ra = session.execute(
                select(RiskAssessment).where(RiskAssessment.journal_entry_id == hold.hold_entry_id)
            ).scalar_one_or_none()
            if ra is not None:
                ra.true_label = 1
        session.flush()
        return entry, hold

    def expire_stale_holds(self, session: Session, now: datetime | None = None, limit: int = 100) -> list[str]:
        """Idempotent sweeper releasing expired OPEN holds using FOR UPDATE SKIP LOCKED."""
        ts = now or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)

        q = (
            select(Hold)
            .where(Hold.status == "OPEN", Hold.expires_at <= ts)
            .order_by(Hold.expires_at.asc())
            .limit(limit)
            .execution_options(populate_existing=True)
        )
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            q = q.with_for_update(skip_locked=True)

        expired_holds = list(session.execute(q).scalars().all())
        expired_ids: list[str] = []
        for hold in expired_holds:
            if hold.mandate_id is not None:
                self._refund_mandate_spend(session, hold.mandate_id, hold.amount_minor)
            entry = self.post_journal_entry(
                session=session,
                entry_type="HOLD_EXPIRE",
                currency=hold.currency,
                parent_entry_id=hold.hold_entry_id,
                mandate_id=hold.mandate_id,
                description="Authorization hold expired automatically",
                tenant_id=hold.tenant_id,
                metadata={"hold_id": hold.id, "expired_at": ts.isoformat()},
                legs=[
                    PostingLeg(hold.held_account_id, -hold.amount_minor, hold.currency),
                    PostingLeg(hold.source_account_id, +hold.amount_minor, hold.currency),
                ],
            )
            hold.status = "EXPIRED"
            hold.resolution_entry_id = entry.id
            hold.resolved_at = ts
            expired_ids.append(hold.id)

        session.flush()
        return expired_ids

    def reverse_or_chargeback(
        self,
        session: Session,
        original_entry_id: str,
        is_chargeback: bool = False,
        reason: str = "Customer refund",
        idempotency_key: str | None = None,
    ) -> JournalEntry:
        """Post an exact immutable compensating entry (blocks double-refund & handles merchant insolvency).

        If `is_chargeback=True` and the merchant has already withdrawn funds, debits the merchant
        down to 0 and absorbs the exact unrecovered shortfall into `SYSTEM:CHARGEBACK_LOSS:{ccy}`
        so the cardholder is always refunded without breaking zero-sum double-entry accounting.
        """
        q_orig = select(JournalEntry).where(JournalEntry.id == original_entry_id).execution_options(populate_existing=True)
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            q_orig = q_orig.with_for_update()
        orig = session.execute(q_orig).scalar_one_or_none()
        if orig is None:
            raise LedgerError(f"Original journal entry {original_entry_id} not found.")
        if orig.entry_type not in {"DEPOSIT", "TRANSFER", "FX_TRANSFER", "HOLD_CAPTURE"}:
            raise LedgerError(f"Entry type {orig.entry_type} cannot be reversed.")

        existing_rev = session.execute(
            select(JournalEntry).where(
                JournalEntry.parent_entry_id == original_entry_id,
                JournalEntry.entry_type.in_(["REFUND", "CHARGEBACK"]),
            )
        ).scalar_one_or_none()
        if existing_rev is not None:
            raise LedgerError(
                f"Entry {original_entry_id} was already reversed by {existing_rev.id} ({existing_rev.entry_type})."
            )

        orig_lines = list(
            session.execute(select(LedgerLine).where(LedgerLine.journal_entry_id == original_entry_id))
            .scalars()
            .all()
        )
        if not orig_lines:
            raise LedgerError(f"Original journal entry {original_entry_id} has no lines.")

        original_deltas: dict[tuple[str, str], int] = {}
        for line in orig_lines:
            key = (line.account_id, line.currency)
            original_deltas[key] = original_deltas.get(key, 0) + line.signed_amount_minor

        risk_entry_id = original_entry_id
        if orig.entry_type == "HOLD_CAPTURE":
            hold = session.scalars(select(Hold).where(Hold.resolution_entry_id == orig.id)).one_or_none()
            if hold is None or hold.status != "CAPTURED":
                raise LedgerError(f"Capture entry {orig.id} has no resolved hold.")
            # Remove the reserve movement. The reversal refunds the payer's available account.
            held_key = (hold.held_account_id, hold.currency)
            source_key = (hold.source_account_id, hold.currency)
            original_deltas[held_key] += hold.amount_minor
            original_deltas[source_key] = original_deltas.get(source_key, 0) - hold.amount_minor
            risk_entry_id = hold.hold_entry_id

        # Lock accounts in sorted order BEFORE checking whether chargeback needs loss-receivable absorption
        acct_ids = [account_id for account_id, _ in original_deltas]
        if is_chargeback:
            for ccy in {line.currency.upper() for line in orig_lines}:
                self.bootstrap_system_accounts(session, ccy, tenant_id=orig.tenant_id)
                acct_ids.append(make_system_account_id("cbloss", ccy, orig.tenant_id))
        locked_accts = self._lock_accounts_ordered(session, acct_ids)

        reversed_legs: list[PostingLeg] = []
        absorbed_shortfall_minor = 0

        for (account_id, currency), original_delta in original_deltas.items():
            if original_delta == 0:
                continue
            rev_amt = -original_delta
            acct = locked_accts[account_id]
            if is_chargeback and rev_amt < 0 and not acct.allow_negative:
                needed = -rev_amt
                available = max(acct.balance_minor, 0)
                if available < needed:
                    shortfall = needed - available
                    absorbed_shortfall_minor += shortfall
                    if available > 0:
                        reversed_legs.append(PostingLeg(account_id, -available, currency))
                    reversed_legs.append(
                        PostingLeg(
                            make_system_account_id("cbloss", currency, orig.tenant_id),
                            -shortfall,
                            currency,
                        )
                    )
                    continue
            reversed_legs.append(PostingLeg(account_id, rev_amt, currency))

        rev_entry = self.post_journal_entry(
            session=session,
            entry_type="CHARGEBACK" if is_chargeback else "REFUND",
            currency=orig.currency,
            idempotency_key=idempotency_key,
            parent_entry_id=original_entry_id,
            description=reason,
            tenant_id=orig.tenant_id,
            metadata={
                "reversed_entry_id": original_entry_id,
                "is_chargeback": is_chargeback,
                "chargeback_loss_absorbed_minor": absorbed_shortfall_minor,
            },
            legs=reversed_legs,
        )

        if is_chargeback:
            session.add(
                Dispute(
                    id=f"disp_{uuid.uuid4().hex}",
                    tenant_id=orig.tenant_id,
                    original_entry_id=original_entry_id,
                    chargeback_entry_id=rev_entry.id,
                    reason=reason,
                    status="CONFIRMED_FRAUD",
                )
            )
            ra = session.execute(
                select(RiskAssessment).where(RiskAssessment.journal_entry_id == risk_entry_id)
            ).scalar_one_or_none()
            if ra is not None:
                ra.true_label = 1
            session.flush()

        return rev_entry
