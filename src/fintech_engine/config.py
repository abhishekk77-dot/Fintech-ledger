"""Typed Pydantic configuration loader with fail-closed production security validation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

DEFAULT_DEV_WEBHOOK_SECRET = "fintech_outbox_hmac_secret_dev"
DEFAULT_DEV_DB_PASS = "fintech:fintech@"


class DatabaseConfig(BaseModel):
    url: str = "postgresql+psycopg://fintech:fintech@localhost:5432/fintech_ledger"
    pool_size: int = 20
    max_overflow: int = 30
    echo: bool = False


class LedgerConfig(BaseModel):
    default_currency: str = "USD"
    platform_fee_bps: int = 50
    fee_shard_count: int = 16
    idempotency_lock_ttl_seconds: int = 30
    default_hold_ttl_hours: int = 168
    fx_quote_ttl_seconds: int = 30
    daily_outbound_limit_minor: int = 10_000_000
    # Server-side authoritative FX rates (replace with live market feed in prod)
    authoritative_fx_rates: dict[str, str] = Field(
        default_factory=lambda: {
            "USD:EUR": "0.91745",
            "EUR:USD": "1.09000",
            "USD:GBP": "0.78850",
            "GBP:USD": "1.26820",
        }
    )


class VelocityConfig(BaseModel):
    redis_url: str | None = None
    short_window_seconds: int = 60
    long_window_seconds: int = 3600


class RulesConfig(BaseModel):
    version: str = "rules_v1"
    blocklisted_owners: list[str] = Field(default_factory=lambda: ["sanctioned_entity", "ofac_blocked"])
    allowlisted_owners: list[str] = Field(default_factory=lambda: ["vip_treasury"])
    hard_velocity_1m_limit: int = 10
    mule_ring_unique_senders_1h_limit: int = 5


class APIKeySpec(BaseModel):
    key_id: str
    owner_id: str  # "*" for platform/internal roles, or specific owner_id for BOLA tenant isolation
    scopes: list[str]


class AuthConfig(BaseModel):
    require_auth: bool = False
    webhook_secret: str = DEFAULT_DEV_WEBHOOK_SECRET
    rate_limit_rpm: int = 600
    # Pre-configured dev/test keys; production MUST override via env/Vault (enforced by boot guard)
    api_keys: dict[str, APIKeySpec] = Field(
        default_factory=lambda: {
            "pk_payments_dev": APIKeySpec(
                key_id="key_payments_dev",
                owner_id="*",
                scopes=["payments:write", "payments:read"],
            ),
            "pk_treasury_dev": APIKeySpec(
                key_id="key_treasury_dev",
                owner_id="*",
                scopes=["treasury:funding", "payments:read", "ledger:audit", "platform:backdate"],
            ),
            "pk_risk_ops_dev": APIKeySpec(
                key_id="key_risk_ops_dev",
                owner_id="*",
                scopes=["risk_ops:review", "payments:read", "ledger:audit"],
            ),
            "pk_admin_dev": APIKeySpec(
                key_id="key_admin_dev",
                owner_id="*",
                scopes=[
                    "payments:write",
                    "payments:read",
                    "treasury:funding",
                    "risk_ops:review",
                    "ledger:audit",
                    "platform:backdate",
                    "platform:admin",
                ],
            ),
            "pk_alice_dev": APIKeySpec(
                key_id="key_alice_dev",
                owner_id="alice",
                scopes=["payments:write", "payments:read"],
            ),
            "pk_bob_dev": APIKeySpec(
                key_id="key_bob_dev",
                owner_id="bob",
                scopes=["payments:write", "payments:read"],
            ),
        }
    )


class FraudConfig(BaseModel):
    model_dir: Path = Path("data/models")
    ledger_model_name: str = "ledger_v1"
    card_model_name: str = "card_v1"
    t_low: float = 0.25
    t_high: float = 0.70
    scoring_timeout_ms: float = 25.0
    fail_safe_hold_threshold_minor: int = 50_000
    false_positive_friction_minor: int = 1_500
    random_state: int = 42
    lgbm_params: dict[str, Any] = Field(
        default_factory=lambda: {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 1.0,
        }
    )


class EngineConfig(BaseModel):
    environment: str = "development"  # development | production
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    ledger: LedgerConfig = Field(default_factory=LedgerConfig)
    velocity: VelocityConfig = Field(default_factory=VelocityConfig)
    rules: RulesConfig = Field(default_factory=RulesConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    fraud: FraudConfig = Field(default_factory=FraudConfig)

    def assert_production_safe(self) -> None:
        """Fail-closed boot guard: refuses to start in production with insecure defaults or dev secrets."""
        if self.environment.lower() != "production":
            return
        errors: list[str] = []
        if not self.auth.require_auth:
            errors.append("auth.require_auth MUST be true in production")
        if self.auth.webhook_secret == DEFAULT_DEV_WEBHOOK_SECRET or len(self.auth.webhook_secret) < 24:
            errors.append("auth.webhook_secret must be a strong non-default secret (>=24 chars)")
        if DEFAULT_DEV_DB_PASS in self.database.url:
            errors.append("database.url must not use default dev credentials in production")
        if any(k.endswith("_dev") for k in self.auth.api_keys):
            errors.append("auth.api_keys must not contain default *_dev keys in production")
        if errors:
            raise RuntimeError("Production security boot check failed: " + "; ".join(errors))


def load_config(config_path: str | Path | None = None) -> EngineConfig:
    """Load YAML config with environment variable overrides."""
    if config_path is None:
        default_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
        raw = yaml.safe_load(default_path.read_text(encoding="utf-8")) if default_path.exists() else {}
    else:
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}

    cfg = EngineConfig.model_validate(raw or {})
    if env_mode := os.getenv("FINTECH_ENV"):
        cfg.environment = env_mode
    if env_db := os.getenv("FINTECH_DATABASE_URL"):
        cfg.database.url = env_db
    if env_redis := os.getenv("FINTECH_REDIS_URL"):
        cfg.velocity.redis_url = env_redis
    if env_webhook := os.getenv("FINTECH_WEBHOOK_SECRET"):
        cfg.auth.webhook_secret = env_webhook
    return cfg
