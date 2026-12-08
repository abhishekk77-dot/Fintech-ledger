"""Hardened integer-minor-unit Pydantic v2 API schemas (extra='forbid', server-issued FX quotes, no test hooks)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator


class CreateAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str = Field(..., min_length=1, max_length=64)
    currency: str = Field(default="USD", min_length=3, max_length=3)

    @field_validator("currency")
    @classmethod
    def _upper_ccy(cls, v: str) -> str:
        return v.upper()


class AccountResponse(BaseModel):
    id: str
    code: str
    owner_id: str
    account_type: str
    currency: str
    allow_negative: bool
    status: str
    balance_minor: int


class CreateUserAccountsResponse(BaseModel):
    available_account: AccountResponse
    held_account: AccountResponse


class DepositRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    destination_account_id: str
    amount_minor: StrictInt = Field(..., gt=0, description="Strict integer minor units (e.g., 1000 = $10.00)")
    currency: str = Field(default="USD", min_length=3, max_length=3)
    effective_at: datetime | None = None
    description: str = "External funding deposit"


class TransferRequest(BaseModel):
    # extra="forbid" rejects injected debug/test fields (e.g., simulate_scorer_delay_ms) with 422!
    model_config = ConfigDict(extra="forbid")

    source_account_id: str
    destination_account_id: str
    amount_minor: StrictInt = Field(..., gt=0, description="Strict integer minor units (no floats)")
    currency: str = Field(default="USD", min_length=3, max_length=3)
    channel: str = Field(default="web", description="ach | internal | card_present | web | mobile_api | wire")
    charge_fee: bool = True
    mandate_id: str | None = Field(default=None, min_length=4, max_length=64)
    effective_at: datetime | None = None
    description: str = "Payment transfer"


class CreateFXQuoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_currency: str = Field(..., min_length=3, max_length=3)
    destination_currency: str = Field(..., min_length=3, max_length=3)


class FXTransferRequest(BaseModel):
    # Strictly requires server-issued quote_id; client-supplied fx_rate is forbidden (422)!
    model_config = ConfigDict(extra="forbid")

    source_account_id: str
    destination_account_id: str
    source_amount_minor: StrictInt = Field(..., gt=0)
    source_currency: str = Field(..., min_length=3, max_length=3)
    destination_currency: str = Field(..., min_length=3, max_length=3)
    quote_id: str = Field(..., min_length=4, max_length=64)
    mandate_id: str | None = Field(default=None, min_length=4, max_length=64)
    effective_at: datetime | None = None
    description: str = "Cross-currency FX transfer"


class RiskSummaryResponse(BaseModel):
    assessment_id: str
    model_profile: str
    model_version: str
    risk_score: float
    shadow_score: float | None = None
    decision: str
    latency_ms: float
    t_low: float
    t_high: float
    reason_codes: list[dict[str, Any]] = Field(default_factory=list)
    triggered_rules: list[dict[str, Any]] = Field(default_factory=list)


class TransferResponse(BaseModel):
    status: str  # POSTED | HELD | DECLINED
    journal_entry_id: str | None = None
    hold_id: str | None = None
    currency: str
    amount_minor: int
    idempotency_key: str
    risk: RiskSummaryResponse


class HoldCaptureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capture_amount_minor: StrictInt | None = Field(
        default=None, gt=0, description="Optional partial capture amount (<= hold amount)"
    )
    reason: str = "Operator review approval"


class HoldReleaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmed_fraud: bool = False
    reason: str = "Operator review release"


class ChargebackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = "Confirmed fraudulent transaction (delayed chargeback)"


class CardScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_seconds: float = Field(..., ge=0.0)
    amount: float = Field(..., ge=0.0)
    v_features: dict[str, float] = Field(default_factory=dict)
    force_explain: bool = False


class CreateTenantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=2, max_length=128)
    plan_tier: str = Field(default="starter", pattern="^(starter|growth|enterprise)$")


class RotateAPIKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    old_key_id: str = Field(..., min_length=4, max_length=64)
    grace_hours: int = Field(default=24, ge=1, le=168)


class UpdateRiskPolicyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shadow_mode: bool | None = None
    t_low: float | None = Field(default=None, gt=0.0, lt=1.0)
    t_high: float | None = Field(default=None, gt=0.0, lt=1.0)
    fee_bps: int | None = Field(default=None, ge=0, le=1000)
    daily_outbound_limit_minor: int | None = Field(default=None, gt=0)
    hard_velocity_1m_limit: int | None = Field(default=None, ge=1, le=1000)
    mule_ring_unique_senders_1h_limit: int | None = Field(default=None, ge=1, le=1000)
    blocklisted_owners_json: list[str] | None = None
    allowlisted_owners_json: list[str] | None = None


class RegisterWebhookRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(..., min_length=8, max_length=512)
    subscribed_events: list[str] = Field(default_factory=lambda: ["*"])


class SimulateRiskPolicyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_low: float = Field(..., gt=0.0, lt=1.0)
    t_high: float = Field(..., gt=0.0, lt=1.0)
    hard_velocity_1m_limit: int | None = Field(default=None, ge=1, le=1000)
    mule_ring_unique_senders_1h_limit: int | None = Field(default=None, ge=1, le=1000)
    lookback_days: int = Field(default=30, ge=1, le=365)
    limit: int = Field(default=5000, ge=1, le=50000)
    false_positive_friction_minor: int | None = Field(default=None, ge=0)


class CreateMandateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(..., min_length=2, max_length=128)
    source_account_id: str = Field(..., min_length=4, max_length=128)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    max_per_tx_minor: StrictInt = Field(..., gt=0)
    max_daily_minor: StrictInt = Field(..., gt=0)
    max_total_minor: StrictInt = Field(..., gt=0)
    allowed_recipient_owners: list[str] = Field(default_factory=list)
    expires_in_hours: int = Field(default=24, ge=1, le=8760)
