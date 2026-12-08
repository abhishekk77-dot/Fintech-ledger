"""SQLAlchemy 2.0 ORM models + PostgreSQL ACID triggers + Row-Level Security (RLS) for B2B SaaS."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# B2B SaaS Control Plane Tables
# ---------------------------------------------------------------------------


class Tenant(Base):
    """B2B SaaS organization (customer) record."""

    __tablename__ = "tenants"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    plan_tier: Mapped[str] = mapped_column(String(32), nullable=False, default="starter")
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="ACTIVE")
    rate_limit_rpm: Mapped[int] = mapped_column(Integer, nullable=False, default=600)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class APIKeyRecord(Base):
    """DB-backed hashed API key supporting Sandbox (`test`) vs Live (`live`) & dual-key rotation."""

    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), ForeignKey("tenants.id"), nullable=False, index=True)
    # sandbox | live -> combined namespace "{tenant_id}:{mode}" drives PostgreSQL RLS!
    mode: Mapped[str] = mapped_column(String(16), nullable=False, default="sandbox")
    key_prefix: Mapped[str] = mapped_column(String(24), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False, default="*")
    scopes_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    mandate_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    __table_args__ = (CheckConstraint("mode IN ('sandbox', 'live')", name="ck_api_keys_valid_mode"),)


class TenantRiskPolicy(Base):
    """Self-serve per-tenant, per-mode risk thresholds, rules & Shadow Mode toggle."""

    __tablename__ = "tenant_risk_policies"

    tenant_ns: Mapped[str] = mapped_column(String(96), primary_key=True)  # e.g., "org_acme:live"
    tenant_id: Mapped[str] = mapped_column(String(64), ForeignKey("tenants.id"), nullable=False, index=True)
    mode: Mapped[str] = mapped_column(String(16), nullable=False, default="sandbox")
    # Shadow Mode: runs rules+ML and logs would-have-been decisions while approving all checkout traffic
    shadow_mode: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    t_low: Mapped[float] = mapped_column(Float, nullable=False, default=0.056)
    t_high: Mapped[float] = mapped_column(Float, nullable=False, default=0.14)
    fee_bps: Mapped[int] = mapped_column(Integer, nullable=False, default=50)
    daily_outbound_limit_minor: Mapped[int] = mapped_column(BigInteger, nullable=False, default=10_000_000)
    hard_velocity_1m_limit: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    mule_ring_unique_senders_1h_limit: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    blocklisted_owners_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    allowlisted_owners_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class WebhookEndpoint(Base):
    """Per-tenant webhook subscription with dedicated HMAC secret (RLS-isolated)."""

    __tablename__ = "webhook_endpoints"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    url: Mapped[str] = mapped_column(String(512), nullable=False)
    hmac_secret: Mapped[str] = mapped_column(String(128), nullable=False)
    subscribed_events_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    consecutive_failures: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class AuditLog(Base):
    """Immutable SIEM-exportable compliance audit trail (RLS-isolated)."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    actor_key_id: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(32), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(64), nullable=False)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class UsageEvent(Base):
    """Usage-based SaaS metering record (synced to Stripe Billing / Orb; RLS-isolated)."""

    __tablename__ = "usage_events"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    metric_name: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    idempotency_key: Mapped[str | None] = mapped_column(String(192), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


# ---------------------------------------------------------------------------
# Tenant-Scoped Double-Entry Ledger & Risk Domain Tables (Protected by PG RLS)
# ---------------------------------------------------------------------------


class Account(Base):
    """Ledger account storing integer minor units only (isolated per tenant_id via PG RLS)."""

    __tablename__ = "accounts"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    code: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    account_type: Mapped[str] = mapped_column(String(24), nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="USD")
    allow_negative: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_hot_sink: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="ACTIVE")
    balance_minor: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    __table_args__ = (
        UniqueConstraint("tenant_id", "code", name="uq_accounts_tenant_code"),
        CheckConstraint("allow_negative OR balance_minor >= 0", name="ck_accounts_no_unauthorized_overdraft"),
        CheckConstraint("length(currency) = 3", name="ck_accounts_currency_iso3"),
        CheckConstraint("status IN ('ACTIVE', 'FROZEN', 'CLOSED')", name="ck_accounts_valid_status"),
    )


class JournalEntry(Base):
    """Immutable, bitemporal, tamper-evident double-entry journal header (RLS-isolated)."""

    __tablename__ = "journal_entries"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(192), unique=True, nullable=True)
    entry_type: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="POSTED")
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="USD")
    parent_entry_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("journal_entries.id"), nullable=True
    )
    mandate_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    entry_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    effective_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    lines: Mapped[list[LedgerLine]] = relationship(back_populates="entry", cascade="all, delete-orphan")


class LedgerLine(Base):
    """Immutable append-only debit/credit line (RLS-isolated)."""

    __tablename__ = "ledger_lines"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    journal_entry_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("journal_entries.id"), nullable=False, index=True
    )
    account_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("accounts.id"), nullable=False, index=True
    )
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="USD")
    signed_amount_minor: Mapped[int] = mapped_column(BigInteger, nullable=False)
    direction: Mapped[str] = mapped_column(String(8), nullable=False)
    balance_after_minor: Mapped[int] = mapped_column(BigInteger, nullable=False)
    effective_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    entry: Mapped[JournalEntry] = relationship(back_populates="lines")

    __table_args__ = (
        CheckConstraint("signed_amount_minor != 0", name="ck_ledger_lines_nonzero"),
        CheckConstraint(
            "(direction = 'DEBIT' AND signed_amount_minor < 0) OR (direction = 'CREDIT' AND signed_amount_minor > 0)",
            name="ck_ledger_lines_direction_sign",
        ),
        Index("ix_ledger_lines_acct_created", "account_id", "created_at"),
        Index("ix_ledger_lines_acct_effective", "account_id", "effective_at"),
    )


class Hold(Base):
    """Hold state machine supporting partial captures & expiration (RLS-isolated)."""

    __tablename__ = "holds"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    hold_entry_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("journal_entries.id"), unique=True, nullable=False
    )
    source_account_id: Mapped[str] = mapped_column(String(128), ForeignKey("accounts.id"), nullable=False)
    held_account_id: Mapped[str] = mapped_column(String(128), ForeignKey("accounts.id"), nullable=False, index=True)
    destination_account_id: Mapped[str] = mapped_column(String(128), ForeignKey("accounts.id"), nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="USD")
    amount_minor: Mapped[int] = mapped_column(BigInteger, nullable=False)
    captured_amount_minor: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    fee_minor: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    fee_bps: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="OPEN", index=True)
    mandate_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    resolution_entry_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("journal_entries.id"), nullable=True
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint("amount_minor > 0", name="ck_holds_positive_amount"),
        CheckConstraint("captured_amount_minor >= 0 AND captured_amount_minor <= amount_minor", name="ck_holds_valid_capture"),
        CheckConstraint("status IN ('OPEN', 'CAPTURED', 'RELEASED', 'EXPIRED')", name="ck_holds_valid_status"),
    )


class IdempotencyKey(Base):
    """Tenant-scoped Stripe-style idempotency lock + response cache."""

    __tablename__ = "idempotency_keys"

    tenant_id: Mapped[str] = mapped_column(String(96), primary_key=True, default="default")
    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="IN_PROGRESS")
    recovery_point: Mapped[str] = mapped_column(String(24), nullable=False, default="STARTED")
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    response_body: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    locked_until: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class FXQuote(Base):
    """Server-side authoritative single-use FX quote (RLS-isolated)."""

    __tablename__ = "fx_quotes"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    source_currency: Mapped[str] = mapped_column(String(3), nullable=False)
    destination_currency: Mapped[str] = mapped_column(String(3), nullable=False)
    rate_str: Mapped[str] = mapped_column(String(32), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    used_by_entry_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("journal_entries.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class RiskAssessment(Base):
    """Audit log for hybrid rules + ONNX ML score, Shadow Mode, and delayed label backfill (RLS-isolated)."""

    __tablename__ = "risk_assessments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(192), nullable=True, index=True)
    journal_entry_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("journal_entries.id"), nullable=True, index=True
    )
    model_profile: Mapped[str] = mapped_column(String(32), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    threshold_version: Mapped[str] = mapped_column(String(64), nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    shadow_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    decision: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    features_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    reason_codes_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    triggered_rules_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    policy_context_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    true_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class OutboxEvent(Base):
    """Transactional outbox event with DLQ support (RLS-isolated)."""

    __tablename__ = "outbox_events"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    aggregate_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    published: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dead_lettered: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    signature_hmac: Mapped[str | None] = mapped_column(String(64), nullable=True)
    delivery_signatures_json: Mapped[dict[str, str] | None] = mapped_column(JSON, nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class Dispute(Base):
    """Chargeback / dispute record (RLS-isolated)."""

    __tablename__ = "disputes"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    original_entry_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("journal_entries.id"), unique=True, nullable=False
    )
    chargeback_entry_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("journal_entries.id"), nullable=True
    )
    reason: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="CONFIRMED_FRAUD")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class LedgerCheckpoint(Base):
    """Periodic cryptographic Merkle root over immutable journal entries (RLS-isolated)."""

    __tablename__ = "ledger_checkpoints"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    entry_count: Mapped[int] = mapped_column(Integer, nullable=False)
    last_entry_id: Mapped[str] = mapped_column(String(64), ForeignKey("journal_entries.id"), nullable=False)
    merkle_root: Mapped[str] = mapped_column(String(64), nullable=False)
    entry_ids_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class SpendingMandate(Base):
    """Scoped AI-agent / programmatic spending budget enforced atomically inside FOR UPDATE locks (RLS-isolated)."""

    __tablename__ = "spending_mandates"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(96), nullable=False, default="default", index=True)
    agent_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    source_account_id: Mapped[str] = mapped_column(String(128), ForeignKey("accounts.id"), nullable=False, index=True)
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="USD")
    max_per_tx_minor: Mapped[int] = mapped_column(BigInteger, nullable=False)
    max_daily_minor: Mapped[int] = mapped_column(BigInteger, nullable=False)
    max_total_minor: Mapped[int] = mapped_column(BigInteger, nullable=False)
    spent_total_minor: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    allowed_recipient_owners_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="ACTIVE", index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    __table_args__ = (
        CheckConstraint("length(currency) = 3", name="ck_mandates_currency_iso3"),
        CheckConstraint("max_per_tx_minor > 0", name="ck_mandates_pos_per_tx"),
        CheckConstraint("max_daily_minor >= max_per_tx_minor", name="ck_mandates_daily_ge_per_tx"),
        CheckConstraint("max_total_minor >= max_daily_minor", name="ck_mandates_total_ge_daily"),
        CheckConstraint(
            "spent_total_minor >= 0 AND spent_total_minor <= max_total_minor",
            name="ck_mandates_valid_spent",
        ),
        CheckConstraint("status IN ('ACTIVE', 'REVOKED', 'EXHAUSTED')", name="ck_mandates_valid_status"),
    )


RLS_TABLES: tuple[str, ...] = (
    "accounts",
    "journal_entries",
    "ledger_lines",
    "holds",
    "fx_quotes",
    "risk_assessments",
    "outbox_events",
    "disputes",
    "ledger_checkpoints",
    "spending_mandates",
    "webhook_endpoints",
    "audit_logs",
    "usage_events",
)


def _build_rls_sql() -> str:
    blocks = []
    for tbl in RLS_TABLES:
        blocks.append(
            f"""
ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY;
ALTER TABLE {tbl} FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON {tbl};
CREATE POLICY tenant_isolation ON {tbl}
USING (
    current_setting('app.current_tenant_id', true) = '__system__'
    OR tenant_id = COALESCE(NULLIF(current_setting('app.current_tenant_id', true), ''), 'default')
)
WITH CHECK (
    current_setting('app.current_tenant_id', true) = '__system__'
    OR tenant_id = COALESCE(NULLIF(current_setting('app.current_tenant_id', true), ''), 'default')
);
"""
        )
    return "\n".join(blocks)


POSTGRES_TRIGGERS_SQL = (
    """
-- 1. Deferred double-entry zero-sum (PER CURRENCY) & currency-consistency invariant trigger
CREATE OR REPLACE FUNCTION enforce_journal_entry_balanced()
RETURNS TRIGGER AS $$
DECLARE
    unbalanced_count INTEGER;
    currency_mismatch_count INTEGER;
BEGIN
    SELECT COUNT(*) INTO currency_mismatch_count
    FROM ledger_lines ll
    JOIN accounts a ON a.id = ll.account_id
    WHERE ll.journal_entry_id = NEW.journal_entry_id
      AND ll.currency <> a.currency;

    IF currency_mismatch_count > 0 THEN
        RAISE EXCEPTION 'Currency mismatch between ledger line and account for entry %', NEW.journal_entry_id;
    END IF;

    SELECT COUNT(*) INTO unbalanced_count
    FROM (
        SELECT currency, SUM(signed_amount_minor) AS net, COUNT(*) AS line_cnt
        FROM ledger_lines
        WHERE journal_entry_id = NEW.journal_entry_id
        GROUP BY currency
        HAVING SUM(signed_amount_minor) <> 0 OR COUNT(*) < 2
    ) t;

    IF unbalanced_count > 0 THEN
        RAISE EXCEPTION 'Unbalanced double-entry journal % (sum of debits and credits must equal 0 per currency)', NEW.journal_entry_id;
    END IF;

    RETURN NULL;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_enforce_journal_balanced ON ledger_lines;
CREATE CONSTRAINT TRIGGER trg_enforce_journal_balanced
AFTER INSERT ON ledger_lines
DEFERRABLE INITIALLY DEFERRED
FOR EACH ROW
EXECUTE FUNCTION enforce_journal_entry_balanced();

-- 2. Append-only immutability trigger on ledger_lines and journal_entries
CREATE OR REPLACE FUNCTION prevent_ledger_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'Table % is append-only; use compensating journal entries instead of %', TG_TABLE_NAME, TG_OP;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_immutable_ledger_lines ON ledger_lines;
CREATE TRIGGER trg_immutable_ledger_lines
BEFORE UPDATE OR DELETE ON ledger_lines
FOR EACH ROW EXECUTE FUNCTION prevent_ledger_mutation();

DROP TRIGGER IF EXISTS trg_immutable_journal_entries ON journal_entries;
CREATE TRIGGER trg_immutable_journal_entries
BEFORE UPDATE OR DELETE ON journal_entries
FOR EACH ROW EXECUTE FUNCTION prevent_ledger_mutation();

-- 3. Prevent double-refund / double-chargeback of the same parent journal entry
CREATE UNIQUE INDEX IF NOT EXISTS uq_journal_single_reversal
ON journal_entries (parent_entry_id)
WHERE entry_type IN ('REFUND', 'CHARGEBACK') AND parent_entry_id IS NOT NULL;
"""
    + _build_rls_sql()
)


def init_database(engine: Engine) -> None:
    """Create all tables and install PostgreSQL ACID triggers + FORCE Row-Level Security."""
    Base.metadata.create_all(engine)
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text(POSTGRES_TRIGGERS_SQL))


def configure_sqlite_pragmas(engine: Engine) -> None:
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_conn: Any, _: Any) -> None:
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.close()
