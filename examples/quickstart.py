"""End-to-end 60-second runnable B2B SaaS demo against the FastAPI app and PostgreSQL.

Usage:
    uv run python examples/quickstart.py
"""

from __future__ import annotations

import json
import uuid

from fastapi.testclient import TestClient

from fintech_engine.api.app import create_app
from fintech_engine.config import load_config


def main() -> None:
    cfg = load_config()
    cfg.auth.require_auth = True
    app = create_app(cfg)
    client = TestClient(app)

    run_id = uuid.uuid4().hex[:8]
    admin_hdr = {"X-API-Key": "pk_admin_dev"}

    print("\n=== 1. Platform Admin Onboards a New B2B SaaS Customer ===")
    tenant = client.post(
        "/v1/saas/tenants",
        headers=admin_hdr,
        json={"name": f"Acme Payments ({run_id})", "plan_tier": "growth"},
    ).json()
    tenant_hdr = {"X-API-Key": tenant["live_api_key"]["secret"]}
    print(f"Tenant ID:      {tenant['tenant_id']}")
    print(f"Live Namespace: {tenant['live_namespace']} (PostgreSQL FORCE RLS isolated)")
    print(f"Live API Key:   {tenant['live_api_key']['prefix']}... (rate limit: {tenant['rate_limit_rpm']} rpm)")

    print("\n=== 2. Create User & Merchant Accounts + Deposit $1,000.00 ===")
    alice_usd = client.post(
        "/v1/accounts", headers=tenant_hdr, json={"owner_id": "alice", "currency": "USD"}
    ).json()["available_account"]["id"]
    merchant_usd = client.post(
        "/v1/accounts", headers=tenant_hdr, json={"owner_id": "acme_merchant", "currency": "USD"}
    ).json()["available_account"]["id"]
    merchant_eur = client.post(
        "/v1/accounts", headers=tenant_hdr, json={"owner_id": "acme_merchant", "currency": "EUR"}
    ).json()["available_account"]["id"]

    dep = client.post(
        "/v1/deposits",
        headers={**tenant_hdr, "Idempotency-Key": f"dep-{run_id}"},
        json={"destination_account_id": alice_usd, "amount_minor": 100_000, "currency": "USD"},
    ).json()
    print(f"Deposited $1,000.00 into {alice_usd} -> entry {dep['journal_entry_id']}")

    print("\n=== 3. Normal Payment ($50.00) -> Sub-ms ONNX APPROVE (No TreeSHAP overhead) ===")
    normal = client.post(
        "/v1/transfers",
        headers={**tenant_hdr, "Idempotency-Key": f"pay-normal-{run_id}"},
        json={
            "source_account_id": alice_usd,
            "destination_account_id": merchant_usd,
            "amount_minor": 5_000,
            "currency": "USD",
            "channel": "web",
        },
    ).json()
    print(
        f"Status: {normal['status']} | Risk Score: {normal['risk']['risk_score']:.5f} "
        f"| Latency: {normal['risk']['latency_ms']:.3f} ms | Reason Codes: {normal['risk']['reason_codes']}"
    )

    print("\n=== 4. High-Risk Payment ($850.00 Wire Drain) -> HOLD + Lazy C++ TreeSHAP ===")
    # Tighten tenant risk policy slightly to guarantee a HOLD with TreeSHAP explanation
    client.put("/v1/saas/risk-policy", headers=tenant_hdr, json={"t_low": 0.0001, "t_high": 0.99})
    flagged = client.post(
        "/v1/transfers",
        headers={**tenant_hdr, "Idempotency-Key": f"pay-risky-{run_id}"},
        json={
            "source_account_id": alice_usd,
            "destination_account_id": merchant_usd,
            "amount_minor": 85_000,
            "currency": "USD",
            "channel": "wire",
        },
    ).json()
    print(
        f"Status: {flagged['status']} | Hold ID: {flagged['hold_id']} | "
        f"Risk Score: {flagged['risk']['risk_score']:.5f} | Latency: {flagged['risk']['latency_ms']:.3f} ms"
    )
    print("Top TreeSHAP Reason Codes:")
    for rc in flagged["risk"]["reason_codes"]:
        print(f"  - {rc['feature']}: shap={rc['shap_contribution']:+.4f} ({rc['direction']})")

    print("\n=== 5. Risk Ops Reviews & Partially Captures $400.00 (Auto-Returns $450.00 to Alice) ===")
    cap = client.post(
        f"/v1/holds/{flagged['hold_id']}/capture",
        headers=tenant_hdr,
        json={"capture_amount_minor": 40_000, "reason": "Verified partial shipment"},
    ).json()
    print(json.dumps(cap, indent=2))

    print("\n=== 6. Server-Authoritative 4-Leg Multi-Currency FX (USD -> EUR) ===")
    quote = client.post(
        "/v1/fx-quotes",
        headers=tenant_hdr,
        json={"source_currency": "USD", "destination_currency": "EUR"},
    ).json()
    fx = client.post(
        "/v1/fx-transfers",
        headers={**tenant_hdr, "Idempotency-Key": f"fx-{run_id}"},
        json={
            "source_account_id": alice_usd,
            "destination_account_id": merchant_eur,
            "source_amount_minor": 10_000,
            "source_currency": "USD",
            "destination_currency": "EUR",
            "quote_id": quote["quote_id"],
        },
    ).json()
    print(
        f"Converted $100.00 USD -> {fx['destination_amount_minor'] / 100:.2f} EUR "
        f"@ rate {fx['fx_rate']} (entry {fx['journal_entry_id']})"
    )

    print("\n=== 7. 5-Invariant Cryptographic Reconciliation & Usage Metering ===")
    rec = client.get("/v1/reconcile", headers=tenant_hdr).json()
    usage = client.get("/v1/saas/usage", headers=tenant_hdr).json()
    print(f"Reconciliation Passed: {rec['passed']} | Trial Balance: {rec['trial_balance_by_currency']}")
    print(f"Usage Metrics:         {usage['metrics']}")


if __name__ == "__main__":
    main()
