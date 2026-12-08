"""Store mandate key bindings, checkpoint membership, hold fees, and policy replay context."""

from __future__ import annotations

from itertools import groupby

import sqlalchemy as sa
from alembic import op

from fintech_engine.ledger.reconcile import compute_merkle_root

revision = "0003_ledger_review_fixes"
down_revision = "0002_spending_mandates"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    for table, column in (
        ("api_keys", sa.Column("mandate_id", sa.String(64), nullable=True)),
        ("ledger_checkpoints", sa.Column("entry_ids_json", sa.JSON(), nullable=True)),
        ("holds", sa.Column("fee_bps", sa.Integer(), nullable=True)),
        ("risk_assessments", sa.Column("policy_context_json", sa.JSON(), nullable=True)),
    ):
        # The initial migration also supports fresh installs using current model metadata.
        if column.name not in {existing["name"] for existing in sa.inspect(bind).get_columns(table)}:
            op.add_column(table, column)

    if bind.dialect.name == "postgresql":
        bind.execute(sa.text("SELECT set_config('app.current_tenant_id', '__system__', true)"))

    checkpoints = sa.table(
        "ledger_checkpoints",
        sa.column("id", sa.BigInteger()),
        sa.column("tenant_id", sa.String()),
        sa.column("entry_count", sa.Integer()),
        sa.column("last_entry_id", sa.String()),
        sa.column("merkle_root", sa.String()),
        sa.column("entry_ids_json", sa.JSON()),
    )
    journal = sa.table(
        "journal_entries",
        sa.column("id", sa.String()),
        sa.column("tenant_id", sa.String()),
        sa.column("created_at", sa.DateTime(timezone=True)),
        sa.column("entry_hash", sa.String()),
    )
    old_checkpoints = bind.execute(
        sa.select(checkpoints)
        .where(checkpoints.c.entry_ids_json.is_(None))
        .order_by(checkpoints.c.tenant_id)
    ).all()
    for tenant_id, group in groupby(old_checkpoints, key=lambda row: row.tenant_id):
        tenant_checkpoints = list(group)
        entries = bind.execute(
            sa.select(journal.c.id, journal.c.entry_hash)
            .where(journal.c.tenant_id == tenant_id)
            .order_by(journal.c.created_at, journal.c.id)
            .limit(max(row.entry_count for row in tenant_checkpoints))
        ).all()
        for checkpoint in tenant_checkpoints:
            prefix = entries[: checkpoint.entry_count]
            if (
                prefix
                and len(prefix) == checkpoint.entry_count
                and prefix[-1].id == checkpoint.last_entry_id
                and compute_merkle_root([entry.entry_hash for entry in prefix]) == checkpoint.merkle_root
            ):
                bind.execute(
                    sa.update(checkpoints)
                    .where(checkpoints.c.id == checkpoint.id)
                    .values(entry_ids_json=[entry.id for entry in prefix])
                )


def downgrade() -> None:
    op.drop_column("risk_assessments", "policy_context_json")
    op.drop_column("holds", "fee_bps")
    op.drop_column("ledger_checkpoints", "entry_ids_json")
    op.drop_column("api_keys", "mandate_id")
