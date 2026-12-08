"""Fraud ML pipeline tests: chronological calibration, <5ms ONNX SLA, lazy TreeSHAP & circuit breaker."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from fintech_engine.api.app import create_app
from fintech_engine.fraud.features import build_ledger_feature_vector
from fintech_engine.fraud.scorer import RiskScorer
from fintech_engine.fraud.velocity import VelocitySnapshot, VelocityStore


def test_trained_models_quality_and_onnx_latency_sla(pg_config, trained_models_dir: Path) -> None:
    ledger_meta = json.loads((trained_models_dir / "ledger_v1.meta.json").read_text(encoding="utf-8"))
    card_meta = json.loads((trained_models_dir / "card_v1.meta.json").read_text(encoding="utf-8"))

    # Verify strong chronological generalization & dollar-weighted recall on harder overlapping dataset
    assert ledger_meta["test_pr_auc"] > 0.78
    assert ledger_meta["recall_at_1pct_fpr"] > 0.80
    assert ledger_meta["dollar_recall_at_1pct_fpr"] > 0.80
    assert card_meta["test_pr_auc"] > 0.70

    scorer = RiskScorer(pg_config.fraud)
    assert "ledger_v1" in scorer.profiles
    assert "card_v1" in scorer.profiles

    # 1. Happy-path APPROVE: < 5ms p99 AND skips TreeSHAP (empty reason_codes)
    safe_feats = build_ledger_feature_vector(
        amount_minor=3_500,
        sender_balance_minor=300_000,
        account_age_days=400.0,
        velocity=VelocitySnapshot(0.0, 1.0, 3_500.0, 1.0, 0.0, 2400.0),
        channel="ach",
    )
    latencies = []
    for _ in range(150):
        res = scorer.score("ledger_v1", safe_feats, amount_minor=3_500)
        latencies.append(res.latency_ms)
        assert res.decision == "APPROVE"
        assert res.reason_codes == []  # P1 #6 fix verified: no TreeSHAP on happy path
    assert float(np.percentile(latencies, 99)) < 5.0

    # 2. High-risk ATO / velocity burst: flagged HOLD or DECLINE with top-3 TreeSHAP reason codes!
    risky_feats = build_ledger_feature_vector(
        amount_minor=950_000,
        sender_balance_minor=960_000,
        account_age_days=1.0,
        velocity=VelocitySnapshot(6.0, 14.0, 1_800_000.0, 25.0, 1.0, 3.0),
        channel="wire",
    )
    risky_res = scorer.score("ledger_v1", risky_feats, amount_minor=950_000)
    assert risky_res.decision in ("HOLD", "DECLINE")
    assert len(risky_res.reason_codes) == 3

    # 3. Circuit breaker fail-safe routing on timeout (> 25ms)
    fs_high = scorer.score("ledger_v1", safe_feats, amount_minor=80_000, simulate_latency_ms=30.0)
    assert fs_high.decision == "FAIL_SAFE_HOLD"
    fs_low = scorer.score("ledger_v1", safe_feats, amount_minor=5_000, simulate_latency_ms=30.0)
    assert fs_low.decision == "FAIL_SAFE_APPROVE"


def test_velocity_store_idempotency_on_retries() -> None:
    store = VelocityStore()
    store.record_event("acct_1", "acct_2", 5_000, idempotency_key="k1", now_ts=1000.0)
    # Replaying identical idempotency key must NOT double-count!
    store.record_event("acct_1", "acct_2", 5_000, idempotency_key="k1", now_ts=1001.0)
    snap = store.get_snapshot("acct_1", "acct_2", 5_000, now_ts=1002.0)
    assert snap.tx_count_1m == 1.0
    assert snap.tx_amount_sum_1h == 5_000.0
    assert snap.is_new_counterparty == 0.0


def test_standalone_card_scoring_endpoint(pg_config, pg_engine_and_factory) -> None:
    app = create_app(pg_config)
    client = TestClient(app)
    resp = client.post(
        "/v1/score/card",
        json={
            "time_seconds": 43200.0,
            "amount": 189.50,
            "v_features": {"V4": 4.2, "V10": -5.1, "V12": -5.4, "V14": -6.2, "V17": -4.8},
            "force_explain": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_profile"] == "card_v1"
    assert body["latency_ms"] < 15.0
    assert body["risk_score"] > 0.5
    assert len(body["reason_codes"]) == 3
