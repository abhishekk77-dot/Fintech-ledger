"""Shared PostgreSQL test fixtures for fintech_engine."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import text

from fintech_engine.config import EngineConfig
from fintech_engine.db.models import Base
from fintech_engine.db.session import create_db_engine, create_session_factory
from fintech_engine.fraud.train import train_all_models

TEST_DB_URL = os.getenv(
    "FINTECH_TEST_DATABASE_URL",
    "postgresql+psycopg://fintech:fintech@localhost:5432/fintech_test",
)


@pytest.fixture(scope="session")
def trained_models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    model_dir = tmp_path_factory.mktemp("models")
    cfg = EngineConfig()
    cfg.fraud.model_dir = model_dir
    train_all_models(config=cfg.fraud, n_ledger_samples=12_000, n_card_synthetic=15_000)
    return model_dir


@pytest.fixture()
def pg_config(trained_models_dir: Path) -> EngineConfig:
    cfg = EngineConfig()
    cfg.database.url = TEST_DB_URL
    cfg.fraud.model_dir = trained_models_dir
    return cfg


@pytest.fixture()
def pg_engine_and_factory(pg_config: EngineConfig):
    engine = create_db_engine(pg_config.database)
    # Clean all tables between tests (temporarily drop immutability triggers to truncate cleanly)
    with engine.begin() as conn:
        if engine.dialect.name == "postgresql":
            conn.execute(
                text(
                    "TRUNCATE TABLE usage_events, audit_logs, webhook_endpoints, tenant_risk_policies, "
                    "api_keys, tenants, spending_mandates, ledger_checkpoints, fx_quotes, disputes, outbox_events, "
                    "risk_assessments, holds, ledger_lines, journal_entries, idempotency_keys, accounts "
                    "RESTART IDENTITY CASCADE;"
                )
            )
        else:
            for tbl in reversed(Base.metadata.sorted_tables):
                conn.execute(tbl.delete())
    factory = create_session_factory(engine)
    yield engine, factory
    engine.dispose()
