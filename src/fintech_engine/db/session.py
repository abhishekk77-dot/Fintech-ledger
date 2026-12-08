"""SQLAlchemy engine and RLS-aware transactional session factory."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from fintech_engine.config import DatabaseConfig
from fintech_engine.db.models import configure_sqlite_pragmas, init_database


def create_db_engine(db_cfg: DatabaseConfig) -> Engine:
    kwargs: dict = {"echo": db_cfg.echo, "future": True}
    if db_cfg.url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_size"] = db_cfg.pool_size
        kwargs["max_overflow"] = db_cfg.max_overflow
        kwargs["pool_pre_ping"] = True

    engine = create_engine(db_cfg.url, **kwargs)
    configure_sqlite_pragmas(engine)
    init_database(engine)
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@contextmanager
def session_scope(
    factory: sessionmaker[Session],
    tenant_id: str = "default",
) -> Generator[Session, None, None]:
    """Open a transaction and bind PostgreSQL RLS `app.current_tenant_id` locally to this transaction."""
    session = factory()
    try:
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            session.execute(
                text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                {"tid": tenant_id},
            )
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
