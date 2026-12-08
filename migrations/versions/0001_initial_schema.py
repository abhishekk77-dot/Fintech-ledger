"""Initial production schema + PostgreSQL ACID double-entry & immutability triggers.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-08
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

from fintech_engine.db.models import POSTGRES_TRIGGERS_SQL, Base

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)
    if bind.dialect.name == "postgresql":
        bind.execute(text(POSTGRES_TRIGGERS_SQL))


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        bind.execute(text("DROP INDEX IF EXISTS uq_journal_single_reversal;"))
        bind.execute(text("DROP TRIGGER IF EXISTS trg_immutable_journal_entries ON journal_entries;"))
        bind.execute(text("DROP TRIGGER IF EXISTS trg_immutable_ledger_lines ON ledger_lines;"))
        bind.execute(text("DROP TRIGGER IF EXISTS trg_enforce_journal_balanced ON ledger_lines;"))
        bind.execute(text("DROP FUNCTION IF EXISTS prevent_ledger_mutation();"))
        bind.execute(text("DROP FUNCTION IF EXISTS enforce_journal_entry_balanced();"))
    Base.metadata.drop_all(bind=bind)
