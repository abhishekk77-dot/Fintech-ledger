"""Add AI-agent scoped spending mandates table, mandate_id references, and FORCE RLS policy.

Revision ID: 0002_spending_mandates
Revises: 0001_initial_schema
Create Date: 2026-12-08
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

from fintech_engine.db.models import POSTGRES_TRIGGERS_SQL, SpendingMandate

revision = "0002_spending_mandates"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    # Idempotently create spending_mandates table (works on both existing 0001 DBs and fresh installs)
    SpendingMandate.__table__.create(bind=bind, checkfirst=True)
    if bind.dialect.name == "postgresql":
        bind.execute(
            text(
                """
                ALTER TABLE journal_entries ADD COLUMN IF NOT EXISTS mandate_id VARCHAR(64);
                CREATE INDEX IF NOT EXISTS ix_journal_entries_mandate_id ON journal_entries (mandate_id);
                ALTER TABLE holds ADD COLUMN IF NOT EXISTS mandate_id VARCHAR(64);
                CREATE INDEX IF NOT EXISTS ix_holds_mandate_id ON holds (mandate_id);
                """
            )
        )
        # Re-apply RLS & triggers idempotently so spending_mandates gets FORCE ROW LEVEL SECURITY
        bind.execute(text(POSTGRES_TRIGGERS_SQL))


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        bind.execute(text("ALTER TABLE holds DROP COLUMN IF EXISTS mandate_id;"))
        bind.execute(text("ALTER TABLE journal_entries DROP COLUMN IF EXISTS mandate_id;"))
    SpendingMandate.__table__.drop(bind=bind, checkfirst=True)
