"""Record webhook delivery acknowledgments per subscribed endpoint."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004_webhook_delivery"
down_revision = "0003_ledger_review_fixes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if "delivery_signatures_json" not in {
        column["name"] for column in sa.inspect(op.get_bind()).get_columns("outbox_events")
    }:
        op.add_column("outbox_events", sa.Column("delivery_signatures_json", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("outbox_events", "delivery_signatures_json")
