"""Red-Team AppSec verification tests proving every P0/P1 vulnerability is closed."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fintech_engine.api.app import create_app
from fintech_engine.config import APIKeySpec, EngineConfig
from fintech_engine.fraud.scorer import LoadedModelProfile, ModelIntegrityError


def test_p0_1_public_api_rejects_injected_circuit_breaker_delay(pg_config, pg_engine_and_factory) -> None:
    """Attacker MUST NOT be able to inject simulate_scorer_delay_ms to trip circuit breaker."""
    app = create_app(pg_config)
    client = TestClient(app)

    a = client.post("/v1/accounts", json={"owner_id": "rt_a", "currency": "USD"}).json()["available_account"]["id"]
    b = client.post("/v1/accounts", json={"owner_id": "rt_b", "currency": "USD"}).json()["available_account"]["id"]

    r = client.post(
        "/v1/transfers",
        headers={"Idempotency-Key": "evil-delay-1"},
        json={
            "source_account_id": a,
            "destination_account_id": b,
            "amount_minor": 49_999,
            "currency": "USD",
            "simulate_scorer_delay_ms": 50.0,
        },
    )
    assert r.status_code == 422  # Rejected by extra="forbid"!
    assert app.state.scorer.circuit_breaker_state == "CLOSED"


def test_p0_2_fx_rejects_client_supplied_rate_and_quote_replay(pg_config, pg_engine_and_factory) -> None:
    """Attacker MUST NOT be able to supply fx_rate='1000000' or reuse a consumed quote."""
    app = create_app(pg_config)
    client = TestClient(app)

    usd = client.post("/v1/accounts", json={"owner_id": "fx_rt", "currency": "USD"}).json()["available_account"]["id"]
    eur = client.post("/v1/accounts", json={"owner_id": "fx_rt_eur", "currency": "EUR"}).json()["available_account"]["id"]
    client.post("/v1/deposits", headers={"Idempotency-Key": "fx-rt-dep"}, json={"destination_account_id": usd, "amount_minor": 50_000, "currency": "USD"})

    # Attempt to supply client fx_rate -> 422 rejected!
    evil = client.post(
        "/v1/fx-transfers",
        headers={"Idempotency-Key": "fx-evil-1"},
        json={
            "source_account_id": usd,
            "destination_account_id": eur,
            "source_amount_minor": 100,
            "source_currency": "USD",
            "destination_currency": "EUR",
            "fx_rate": "1000000",
        },
    )
    assert evil.status_code == 422

    # Valid server quote succeeds ONCE, second use with new idempotency key is rejected (single-use quote)!
    q_id = client.post("/v1/fx-quotes", json={"source_currency": "USD", "destination_currency": "EUR"}).json()["quote_id"]
    ok = client.post(
        "/v1/fx-transfers",
        headers={"Idempotency-Key": "fx-ok-1"},
        json={
            "source_account_id": usd,
            "destination_account_id": eur,
            "source_amount_minor": 10_000,
            "source_currency": "USD",
            "destination_currency": "EUR",
            "quote_id": q_id,
        },
    )
    assert ok.status_code == 201
    replay_quote = client.post(
        "/v1/fx-transfers",
        headers={"Idempotency-Key": "fx-ok-2"},
        json={
            "source_account_id": usd,
            "destination_account_id": eur,
            "source_amount_minor": 10_000,
            "source_currency": "USD",
            "destination_currency": "EUR",
            "quote_id": q_id,
        },
    )
    assert replay_quote.status_code == 422


def test_p0_3_bola_ownership_treasury_isolation_and_tenant_idempotency(pg_config, pg_engine_and_factory) -> None:
    """Alice cannot read/debit Bob's accounts, mint deposits, backdate, or collide with Bob's idempotency keys."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    alice_hdr = {"X-API-Key": "pk_alice_dev"}
    bob_hdr = {"X-API-Key": "pk_bob_dev"}
    treasury_hdr = {"X-API-Key": "pk_treasury_dev"}
    ops_hdr = {"X-API-Key": "pk_risk_ops_dev"}

    # Alice creates her own account, cannot create Bob's
    alice_id = client.post("/v1/accounts", headers=alice_hdr, json={"owner_id": "alice", "currency": "USD"}).json()["available_account"]["id"]
    assert client.post("/v1/accounts", headers=alice_hdr, json={"owner_id": "bob", "currency": "USD"}).status_code == 403
    bob_id = client.post("/v1/accounts", headers=bob_hdr, json={"owner_id": "bob", "currency": "USD"}).json()["available_account"]["id"]

    # Alice CANNOT mint deposits (403); only treasury:funding can!
    assert client.post("/v1/deposits", headers={**alice_hdr, "Idempotency-Key": "d1"}, json={"destination_account_id": alice_id, "amount_minor": 100_000, "currency": "USD"}).status_code == 403
    assert client.post("/v1/deposits", headers={**treasury_hdr, "Idempotency-Key": "d1"}, json={"destination_account_id": alice_id, "amount_minor": 100_000, "currency": "USD"}).status_code == 201
    assert client.post("/v1/deposits", headers={**treasury_hdr, "Idempotency-Key": "d2"}, json={"destination_account_id": bob_id, "amount_minor": 100_000, "currency": "USD"}).status_code == 201

    # BOLA: Alice CANNOT read Bob's balance or debit Bob's account!
    assert client.get(f"/v1/accounts/{bob_id}", headers=alice_hdr).status_code == 403
    assert client.post(
        "/v1/transfers",
        headers={**alice_hdr, "Idempotency-Key": "steal-bob"},
        json={"source_account_id": bob_id, "destination_account_id": alice_id, "amount_minor": 5_000, "currency": "USD"},
    ).status_code == 403

    # Alice CANNOT backdate `effective_at` (requires platform:backdate)
    assert client.post(
        "/v1/transfers",
        headers={**alice_hdr, "Idempotency-Key": "backdate-attempt"},
        json={
            "source_account_id": alice_id,
            "destination_account_id": bob_id,
            "amount_minor": 1_000,
            "currency": "USD",
            "effective_at": datetime(2020, 1, 1, tzinfo=UTC).isoformat(),
        },
    ).status_code == 403

    # Cross-tenant idempotency isolation: BOTH Alice and Bob can use `"order-001"` with different amounts!
    r_a = client.post(
        "/v1/transfers",
        headers={**alice_hdr, "Idempotency-Key": "order-001"},
        json={"source_account_id": alice_id, "destination_account_id": bob_id, "amount_minor": 1_200, "currency": "USD", "channel": "ach"},
    )
    r_b = client.post(
        "/v1/transfers",
        headers={**bob_hdr, "Idempotency-Key": "order-001"},
        json={"source_account_id": bob_id, "destination_account_id": alice_id, "amount_minor": 2_300, "currency": "USD", "channel": "ach"},
    )
    assert r_a.status_code == 200
    assert r_b.status_code == 200
    assert r_a.json()["amount_minor"] == 1_200
    assert r_b.json()["amount_minor"] == 2_300

    # P0 #5: /metrics enforces ledger:audit scope (Alice gets 403, ops gets 200 O(1))
    assert client.get("/metrics", headers=alice_hdr).status_code == 403
    assert client.get("/metrics", headers=ops_hdr).status_code == 200


def test_p0_4_production_fail_closed_boot_guard() -> None:
    """Production mode MUST refuse to start with require_auth=False or dev secrets."""
    bad_cfg = EngineConfig(environment="production")
    with pytest.raises(RuntimeError, match="Production security boot check failed"):
        bad_cfg.assert_production_safe()

    good_cfg = EngineConfig(environment="production")
    good_cfg.auth.require_auth = True
    good_cfg.auth.webhook_secret = "prod_super_secret_rotated_via_kms_987654321"
    good_cfg.database.url = "postgresql+psycopg://produser:StrongKmsPass99@pg.internal:5432/ledger"
    good_cfg.auth.api_keys = {
        "pk_live_prod_123456": APIKeySpec(key_id="k1", owner_id="*", scopes=["payments:write"])
    }
    good_cfg.assert_production_safe()


def test_p1_1_zero_pickle_and_model_sha256_tamper_detection(trained_models_dir: Path, tmp_path: Path) -> None:
    """Zero .joblib/.pkl files exist AND tampering 1 byte in ONNX/LightGBM artifact raises ModelIntegrityError."""
    assert list(trained_models_dir.glob("*.joblib")) == []
    assert list(trained_models_dir.glob("*.pkl")) == []

    # Copy trained artifacts to tmp_path and corrupt 1 byte of the ONNX model
    for p in trained_models_dir.glob("ledger_v1.*"):
        shutil.copy2(p, tmp_path / p.name)

    onnx_file = tmp_path / "ledger_v1.onnx"
    raw = bytearray(onnx_file.read_bytes())
    raw[0] ^= 0xFF
    onnx_file.write_bytes(bytes(raw))

    with pytest.raises(ModelIntegrityError, match="SHA-256 integrity mismatch"):
        LoadedModelProfile(tmp_path / "ledger_v1.meta.json")
