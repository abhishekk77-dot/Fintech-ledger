"""Server-side authoritative FX quote service (prevents client-supplied FX rate manipulation)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from fintech_engine.config import LedgerConfig
from fintech_engine.db.models import FXQuote
from fintech_engine.ledger.service import LedgerError


class FXQuoteError(LedgerError):
    """Raised when an FX quote is unsupported, missing, expired, or already consumed."""


class FXQuoteService:
    """Issues short-lived, single-use, server-authoritative FX quotes."""

    def __init__(self, config: LedgerConfig | None = None) -> None:
        self.config = config or LedgerConfig()

    def create_quote(
        self,
        session: Session,
        source_currency: str,
        destination_currency: str,
        ttl_seconds: int | None = None,
        tenant_id: str = "default",
    ) -> FXQuote:
        src = source_currency.upper()
        dst = destination_currency.upper()
        pair = f"{src}:{dst}"
        rate_str = self.config.authoritative_fx_rates.get(pair)
        if rate_str is None:
            raise FXQuoteError(f"Unsupported FX currency pair '{pair}'.")
        ttl = int(ttl_seconds if ttl_seconds is not None else self.config.fx_quote_ttl_seconds)
        quote = FXQuote(
            id=f"fxq_{uuid.uuid4().hex}",
            tenant_id=tenant_id,
            source_currency=src,
            destination_currency=dst,
            rate_str=rate_str,
            expires_at=datetime.now(UTC) + timedelta(seconds=ttl),
        )
        session.add(quote)
        session.flush()
        return quote

    def lock_and_validate_quote(
        self,
        session: Session,
        quote_id: str,
        source_currency: str,
        destination_currency: str,
    ) -> FXQuote:
        """Atomically lock an FXQuote FOR UPDATE and verify single-use + TTL + pair match."""
        q = select(FXQuote).where(FXQuote.id == quote_id).execution_options(populate_existing=True)
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            q = q.with_for_update()
        quote = session.execute(q).scalar_one_or_none()
        if quote is None:
            raise FXQuoteError(f"FX quote '{quote_id}' not found.")
        if quote.used_by_entry_id is not None:
            raise FXQuoteError(f"FX quote '{quote_id}' was already consumed.")
        exp = quote.expires_at if quote.expires_at.tzinfo else quote.expires_at.replace(tzinfo=UTC)
        if exp <= datetime.now(UTC):
            raise FXQuoteError(f"FX quote '{quote_id}' has expired.")
        if quote.source_currency != source_currency.upper() or quote.destination_currency != destination_currency.upper():
            raise FXQuoteError(
                f"FX quote '{quote_id}' pair ({quote.source_currency}->{quote.destination_currency}) "
                f"does not match requested ({source_currency.upper()}->{destination_currency.upper()})."
            )
        return quote
