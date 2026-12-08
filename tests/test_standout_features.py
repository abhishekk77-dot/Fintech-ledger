"""Real-PostgreSQL tests for standout differentiator features:
1. Counterfactual Risk Policy Simulator (POST /v1/saas/risk-policy/simulate)
2. Verifiable Merkle Inclusion Proofs (GET /v1/entries/{entry_id}/proof)
3. AI-Agent Scoped Spending Mandates (POST /v1/mandates + atomic FOR UPDATE enforcement)
"""

from __future__ import annotations

import concurrent.futures
import math
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from fintech_engine.api.app import create_app
from fintech_engine.db import models
from fintech_engine.db.models import RiskAssessment, SpendingMandate
from fintech_engine.db.session import session_scope
from fintech_engine.ledger.reconcile import (
    build_merkle_inclusion_proof,
    create_merkle_checkpoint,
    run_reconciliation,
    verify_merkle_inclusion_proof,
)
from fintech_engine.ledger.service import LedgerService, MandateViolationError


def test_counterfactual_risk_policy_simulator_exact_flips_savings_and_rls(pg_config, pg_engine_and_factory) -> None:
    """Counterfactual replay computes exact transitions, fraud savings, friction cost, and enforces tenant RLS."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    admin_hdr = {"X-API-Key": "pk_admin_dev"}
    t1 = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "SimAlpha", "plan_tier": "growth"}).json()
    t2 = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "SimBeta", "plan_tier": "growth"}).json()
    t1_hdr = {"X-API-Key": t1["live_api_key"]["secret"]}
    t2_hdr = {"X-API-Key": t2["live_api_key"]["secret"]}

    # Seed realistic historical labeled RiskAssessments for Tenant 1 (and 1 assessment for Tenant 2 to prove RLS)
    with session_scope(app.state.session_factory, tenant_id=t1["live_namespace"]) as s:
        s.add_all(
            [
                # Fraud tx ($500) that previously slipped through (APPROVE at score 0.08)
                RiskAssessment(
                    id="ra_sim_fraud_miss",
                    tenant_id=t1["live_namespace"],
                    idempotency_key="sim-1",
                    model_profile="ledger_v1",
                    model_version="v1",
                    threshold_version="v1",
                    risk_score=0.08,
                    decision="APPROVE",
                    latency_ms=0.2,
                    features_json={"amount_log": math.log1p(500.0), "tx_count_1m": 1.0, "dest_unique_senders_1h": 1.0},
                    true_label=1,
                ),
                # Legit tx ($20) with score 0.06 -> becomes a false positive if t_low lowered to 0.05
                RiskAssessment(
                    id="ra_sim_legit_fp",
                    tenant_id=t1["live_namespace"],
                    idempotency_key="sim-2",
                    model_profile="ledger_v1",
                    model_version="v1",
                    threshold_version="v1",
                    risk_score=0.06,
                    decision="APPROVE",
                    latency_ms=0.2,
                    features_json={"amount_log": math.log1p(20.0), "tx_count_1m": 1.0, "dest_unique_senders_1h": 1.0},
                    true_label=0,
                ),
                # High-velocity tx (tx_count_1m=6, low ML score 0.01) -> flipped to DECLINE when hard_velocity_1m_limit=5
                RiskAssessment(
                    id="ra_sim_vel_burst",
                    tenant_id=t1["live_namespace"],
                    idempotency_key="sim-3",
                    model_profile="ledger_v1",
                    model_version="v1",
                    threshold_version="v1",
                    risk_score=0.01,
                    decision="APPROVE",
                    latency_ms=0.2,
                    features_json={"amount_log": math.log1p(250.0), "tx_count_1m": 6.0, "dest_unique_senders_1h": 1.0},
                    true_label=1,
                ),
                # Already HELD high-score fraud ($300) at score 0.30 -> upgraded to DECLINE at t_high=0.20
                RiskAssessment(
                    id="ra_sim_held_to_decline",
                    tenant_id=t1["live_namespace"],
                    idempotency_key="sim-4",
                    model_profile="ledger_v1",
                    model_version="v1",
                    threshold_version="v1",
                    risk_score=0.30,
                    decision="HOLD",
                    latency_ms=1.5,
                    features_json={"amount_log": math.log1p(300.0), "tx_count_1m": 1.0, "dest_unique_senders_1h": 1.0},
                    true_label=1,
                ),
            ]
        )

    with session_scope(app.state.session_factory, tenant_id=t2["live_namespace"]) as s:
        s.add(
            RiskAssessment(
                id="ra_sim_other_tenant",
                tenant_id=t2["live_namespace"],
                idempotency_key="sim-t2",
                model_profile="ledger_v1",
                model_version="v1",
                threshold_version="v1",
                risk_score=0.95,
                decision="APPROVE",
                latency_ms=0.2,
                features_json={"amount_log": math.log1p(9999.0), "tx_count_1m": 1.0, "dest_unique_senders_1h": 1.0},
                true_label=1,
            )
        )

    # Active policy before simulation
    before_pol = client.get("/v1/saas/risk-policy", headers=t1_hdr).json()

    # Run counterfactual simulation: t_low=0.05, t_high=0.20, hard_velocity_1m_limit=5, friction=$15.00
    sim_resp = client.post(
        "/v1/saas/risk-policy/simulate",
        headers=t1_hdr,
        json={
            "t_low": 0.05,
            "t_high": 0.20,
            "hard_velocity_1m_limit": 5,
            "false_positive_friction_minor": 1_500,
        },
    )
    assert sim_resp.status_code == 200
    sim = sim_resp.json()

    # Strictly RLS-scoped: Tenant 1 sees ONLY its 4 rows (never Tenant 2's $9,999 row)
    assert sim["total_evaluated"] == 4
    assert sim["total_changed"] == 4
    assert sim["baseline_counts"] == {"APPROVE": 3, "HOLD": 1, "DECLINE": 0}
    assert sim["simulated_counts"] == {"APPROVE": 0, "HOLD": 2, "DECLINE": 2}
    assert sim["transitions"] == {"APPROVE->HOLD": 2, "APPROVE->DECLINE": 1, "HOLD->DECLINE": 1}

    # Labeled business impact:
    # - Baseline caught: $300 (30_000 minor)
    # - Simulated caught: $300 + $500 + $250 = $1,050 (105_000 minor) -> +$750 (+75_000 minor)
    # - False positives: 0 -> 1 (+1 * $15.00 = $15.00 friction)
    # - Net savings: +$750 - $15 = +$735 (+73_500 minor)
    impact = sim["labeled_impact"]
    assert impact["labeled_count"] == 4
    assert impact["labeled_fraud_count"] == 3
    assert impact["baseline_fraud_caught_minor"] == 30_000
    assert impact["simulated_fraud_caught_minor"] == 105_000
    assert impact["fraud_caught_delta_minor"] == 75_000
    assert impact["false_positive_delta"] == 1
    assert impact["estimated_friction_delta_minor"] == 1_500
    assert impact["estimated_net_savings_minor"] == 73_500
    assert len(sim["sample_flips"]) == 4

    # Read-only guarantee: Tenant 1's active policy was NOT mutated
    after_pol = client.get("/v1/saas/risk-policy", headers=t1_hdr).json()
    assert after_pol["t_low"] == before_pol["t_low"]
    assert after_pol["t_high"] == before_pol["t_high"]

    # Invalid thresholds (t_low >= t_high) rejected with 400
    bad = client.post("/v1/saas/risk-policy/simulate", headers=t1_hdr, json={"t_low": 0.50, "t_high": 0.40})
    assert bad.status_code == 400

    # Bidirectional RLS proof: Tenant 2 sees ONLY its single row
    sim_t2 = client.post(
        "/v1/saas/risk-policy/simulate", headers=t2_hdr, json={"t_low": 0.10, "t_high": 0.50}
    ).json()
    assert sim_t2["total_evaluated"] == 1
    assert sim_t2["simulated_counts"] == {"APPROVE": 0, "HOLD": 0, "DECLINE": 1}


def test_merkle_inclusion_proof_endpoint_offline_verification_and_rls(pg_config, pg_engine_and_factory) -> None:
    """GET /v1/entries/{id}/proof yields O(log N) Merkle proofs verifiable offline across odd/even trees & RLS."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    admin_hdr = {"X-API-Key": "pk_admin_dev"}
    t1 = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "ProofOrg", "plan_tier": "growth"}).json()
    t2 = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "OtherOrg", "plan_tier": "starter"}).json()
    hdr1 = {"X-API-Key": t1["live_api_key"]["secret"]}
    hdr2 = {"X-API-Key": t2["live_api_key"]["secret"]}

    a = client.post("/v1/accounts", headers=hdr1, json={"owner_id": "alice", "currency": "USD"}).json()["available_account"]["id"]
    b = client.post("/v1/accounts", headers=hdr1, json={"owner_id": "bob", "currency": "USD"}).json()["available_account"]["id"]

    # Post 1st entry (deposit) -> unsealed proof MUST return 404 before checkpointing
    e0 = client.post(
        "/v1/deposits",
        headers={**hdr1, "Idempotency-Key": "mp-dep-0"},
        json={"destination_account_id": a, "amount_minor": 100_000, "currency": "USD"},
    ).json()["journal_entry_id"]
    assert client.get(f"/v1/entries/{e0}/proof", headers=hdr1).status_code == 404

    # Checkpoint #1 covers single entry (size 1 edge case -> 0 siblings, hash == root)
    cp1 = client.post("/v1/reconcile/checkpoint", headers=hdr1).json()
    p_single = client.get(f"/v1/entries/{e0}/proof", headers=hdr1)
    assert p_single.status_code == 200
    body_single = p_single.json()
    assert body_single["verified"] is True
    assert body_single["checkpoint_entry_count"] == 1
    assert body_single["siblings"] == []
    assert verify_merkle_inclusion_proof(body_single["entry_hash"], body_single["siblings"], cp1["merkle_root"])

    # Post 4 more entries (total = 5 entries -> odd-leaf duplication across multiple tree levels)
    client.put("/v1/saas/risk-policy", headers=hdr1, json={"allowlisted_owners_json": ["alice"]})
    entry_ids = [e0]
    for i in range(1, 5):
        eid = client.post(
            "/v1/transfers",
            headers={**hdr1, "Idempotency-Key": f"mp-tr-{i}"},
            json={"source_account_id": a, "destination_account_id": b, "amount_minor": 1_000 * i, "currency": "USD"},
        ).json()["journal_entry_id"]
        entry_ids.append(eid)

    cp2 = client.post("/v1/reconcile/checkpoint", headers=hdr1).json()
    assert cp2["entry_count"] == 5

    # Every single leaf (0..4) MUST produce a valid O(log2(5))=3 sibling proof verifiable completely offline!
    for idx, eid in enumerate(entry_ids):
        r = client.get(f"/v1/entries/{eid}/proof", headers=hdr1)
        assert r.status_code == 200
        proof = r.json()
        assert proof["leaf_index"] == idx
        assert proof["checkpoint_id"] == cp2["checkpoint_id"]
        assert proof["verified"] is True
        assert proof["entry_hash_valid"] is True
        assert len(proof["siblings"]) == 3
        assert verify_merkle_inclusion_proof(proof["entry_hash"], proof["siblings"], cp2["merkle_root"])

        # Tampering with entry_hash, merkle_root, or any sibling MUST fail offline verification
        assert not verify_merkle_inclusion_proof("0" * 64, proof["siblings"], cp2["merkle_root"])
        assert not verify_merkle_inclusion_proof(proof["entry_hash"], proof["siblings"], "f" * 64)
        bad_siblings = [dict(s) for s in proof["siblings"]]
        bad_siblings[0]["hash"] = "a" * 64
        assert not verify_merkle_inclusion_proof(proof["entry_hash"], bad_siblings, cp2["merkle_root"])

    # Cross-tenant PostgreSQL FORCE RLS proof: Tenant 2 CANNOT read Tenant 1's proof (404)
    assert client.get(f"/v1/entries/{e0}/proof", headers=hdr2).status_code == 404


def test_ai_agent_spending_mandates_lifecycle_allowlist_partial_hold_refund_revoke_and_rls(
    pg_config, pg_engine_and_factory
) -> None:
    """AI-agent mandates enforce per-tx, 24h daily, total, recipient allowlist, hold-refunds, revocation & RLS."""
    pg_config.auth.require_auth = True
    app = create_app(pg_config)
    client = TestClient(app)

    admin_hdr = {"X-API-Key": "pk_admin_dev"}
    t1 = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "AgentCo", "plan_tier": "growth"}).json()
    t2 = client.post("/v1/saas/tenants", headers=admin_hdr, json={"name": "RivalCo", "plan_tier": "starter"}).json()
    hdr1 = {"X-API-Key": t1["live_api_key"]["secret"]}
    hdr2 = {"X-API-Key": t2["live_api_key"]["secret"]}

    # Allowlist treasury_agent so ML doesn't hold normal transfers until we explicitly lower t_low
    client.put("/v1/saas/risk-policy", headers=hdr1, json={"allowlisted_owners_json": ["treasury_agent"]})

    src = client.post("/v1/accounts", headers=hdr1, json={"owner_id": "treasury_agent", "currency": "USD"}).json()["available_account"]["id"]
    aws = client.post("/v1/accounts", headers=hdr1, json={"owner_id": "aws_cloud", "currency": "USD"}).json()["available_account"]["id"]
    evil = client.post("/v1/accounts", headers=hdr1, json={"owner_id": "evil_vendor", "currency": "USD"}).json()["available_account"]["id"]
    client.post(
        "/v1/deposits",
        headers={**hdr1, "Idempotency-Key": "mnd-dep"},
        json={"destination_account_id": src, "amount_minor": 100_000, "currency": "USD"},
    )

    # Create scoped AI-agent spending mandate
    m_resp = client.post(
        "/v1/mandates",
        headers=hdr1,
        json={
            "agent_id": "procurement_bot_v1",
            "source_account_id": src,
            "currency": "USD",
            "max_per_tx_minor": 1_500,
            "max_daily_minor": 2_500,
            "max_total_minor": 4_000,
            "allowed_recipient_owners": ["aws_cloud"],
            "expires_in_hours": 24,
        },
    )
    assert m_resp.status_code == 201
    mid = m_resp.json()["mandate_id"]
    assert m_resp.json()["status"] == "ACTIVE"
    assert client.post(f"/v1/mandates/{mid}/api-key", headers=hdr2).status_code == 404
    issued = client.post(f"/v1/mandates/{mid}/api-key", headers=hdr1)
    assert issued.status_code == 201
    agent_headers = {"X-API-Key": issued.json()["secret"]}
    transfer = {"source_account_id": src, "destination_account_id": aws, "amount_minor": 500}
    assert client.post(
        "/v1/transfers",
        headers={**agent_headers, "Idempotency-Key": "agent-scope-check"},
        json=transfer,
    ).status_code == 403
    assert client.post(
        "/v1/transfers",
        headers={**agent_headers, "Idempotency-Key": "agent-scope-check"},
        json={**transfer, "mandate_id": "another_mandate"},
    ).status_code == 403
    assert client.post(
        "/v1/transfers",
        headers={**agent_headers, "Idempotency-Key": "agent-scope-check"},
        json={**transfer, "mandate_id": mid, "source_account_id": evil},
    ).status_code == 403
    assert client.post(
        "/v1/fx-quotes", headers=agent_headers, json={"source_currency": "USD", "destination_currency": "EUR"}
    ).status_code == 403

    # 1. Recipient NOT in allowlist -> 422, zero budget consumed
    r_evil = client.post(
        "/v1/transfers",
        headers={**hdr1, "Idempotency-Key": "mnd-tr-evil"},
        json={"source_account_id": src, "destination_account_id": evil, "amount_minor": 500, "currency": "USD", "mandate_id": mid},
    )
    assert r_evil.status_code == 422
    assert "allowlist" in r_evil.json()["detail"]

    # 2. Exceeds per-tx cap (2_000 > 1_500) -> 422
    r_pertx = client.post(
        "/v1/transfers",
        headers={**hdr1, "Idempotency-Key": "mnd-tr-pertx"},
        json={"source_account_id": src, "destination_account_id": aws, "amount_minor": 2_000, "currency": "USD", "mandate_id": mid},
    )
    assert r_pertx.status_code == 422
    assert "per-tx" in r_pertx.json()["detail"]
    assert client.get(f"/v1/mandates/{mid}", headers=hdr1).json()["spent_total_minor"] == 0

    # 3. Valid $15.00 transfer -> POSTED, spent_total_minor == 1_500
    r_ok = client.post(
        "/v1/transfers",
        headers={**agent_headers, "Idempotency-Key": "mnd-tr-ok1"},
        json={"source_account_id": src, "destination_account_id": aws, "amount_minor": 1_500, "currency": "USD", "mandate_id": mid},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "POSTED"
    assert client.get(f"/v1/mandates/{mid}", headers=hdr1).json()["spent_total_minor"] == 1_500

    # 4. Second transfer of 1_200 -> 1_500 + 1_200 = 2_700 > max_daily_minor (2_500) -> 422
    r_daily = client.post(
        "/v1/transfers",
        headers={**hdr1, "Idempotency-Key": "mnd-tr-daily"},
        json={"source_account_id": src, "destination_account_id": aws, "amount_minor": 1_200, "currency": "USD", "mandate_id": mid},
    )
    assert r_daily.status_code == 422
    assert "24h daily limit" in r_daily.json()["detail"]

    # 5. Mandate-backed HOLD (1_000) + partial capture (400) automatically credits back 600 remainder to mandate!
    client.put("/v1/saas/risk-policy", headers=hdr1, json={"allowlisted_owners_json": [], "t_low": 1e-7, "t_high": 0.9999})
    r_hold = client.post(
        "/v1/transfers",
        headers={**hdr1, "Idempotency-Key": "mnd-tr-hold"},
        json={"source_account_id": src, "destination_account_id": aws, "amount_minor": 1_000, "currency": "USD", "mandate_id": mid},
    )
    assert r_hold.status_code == 200
    assert r_hold.json()["status"] == "HELD"
    assert client.get(f"/v1/mandates/{mid}", headers=hdr1).json()["spent_total_minor"] == 2_500

    cap = client.post(
        f"/v1/holds/{r_hold.json()['hold_id']}/capture",
        headers=hdr1,
        json={"capture_amount_minor": 400, "reason": "Partial metered API billing"},
    )
    assert cap.status_code == 200
    # 2_500 reserved - 600 uncaptured remainder = 1_900 exact net spent!
    assert client.get(f"/v1/mandates/{mid}", headers=hdr1).json()["spent_total_minor"] == 1_900

    # 6. Cross-tenant FORCE RLS: Tenant 2 CANNOT read or revoke Tenant 1's mandate (404)
    assert client.get(f"/v1/mandates/{mid}", headers=hdr2).status_code == 404
    assert client.post(f"/v1/mandates/{mid}/revoke", headers=hdr2).status_code == 404

    # 7. Revoke mandate -> immediately blocks any further spend (422)
    rev = client.post(f"/v1/mandates/{mid}/revoke", headers=hdr1)
    assert rev.status_code == 200
    assert rev.json()["status"] == "REVOKED"
    assert client.post(
        "/v1/transfers",
        headers={**agent_headers, "Idempotency-Key": "agent-revoked"},
        json={**transfer, "mandate_id": mid},
    ).status_code == 403
    client.put("/v1/saas/risk-policy", headers=hdr1, json={"allowlisted_owners_json": ["treasury_agent"]})
    r_after_rev = client.post(
        "/v1/transfers",
        headers={**hdr1, "Idempotency-Key": "mnd-tr-revoked"},
        json={"source_account_id": src, "destination_account_id": aws, "amount_minor": 100, "currency": "USD", "mandate_id": mid},
    )
    assert r_after_rev.status_code == 422
    assert "REVOKED" in r_after_rev.json()["detail"]


def test_ai_agent_mandate_20_concurrent_requests_exact_budget_zero_overspend(pg_engine_and_factory) -> None:
    """Concurrency torture: 20 simultaneous $10 agent calls on a $30 mandate -> exact 3 succeed, 17 fail, 0 deadlocks."""
    _, factory = pg_engine_and_factory
    ledger = LedgerService()

    with session_scope(factory) as s:
        ledger.bootstrap_system_accounts(s, "USD")
        src, _ = ledger.create_user_accounts(s, "ai_treasury", "USD")
        dst, _ = ledger.create_user_accounts(s, "api_provider", "USD")
        ledger.deposit(s, src.id, 100_000, "USD")
        m = ledger.create_mandate(
            s,
            agent_id="swarm_agent_9",
            source_account_id=src.id,
            currency="USD",
            max_per_tx_minor=1_000,
            max_daily_minor=3_000,
            max_total_minor=3_000,
            allowed_recipient_owners=["api_provider"],
        )
        src_id, dst_id, mid = src.id, dst.id, m.id

    def worker(idx: int) -> str:
        try:
            with session_scope(factory) as s:
                ledger.post_transfer(
                    s,
                    source_account_id=src_id,
                    destination_account_id=dst_id,
                    amount_minor=1_000,
                    currency="USD",
                    charge_fee=False,
                    mandate_id=mid,
                    idempotency_key=f"mnd-race-{idx}",
                )
            return "POSTED"
        except MandateViolationError:
            return "MANDATE_BLOCKED"

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(worker, range(20)))

    assert results.count("POSTED") == 3
    assert results.count("MANDATE_BLOCKED") == 17

    with session_scope(factory) as s:
        m_after = s.get(SpendingMandate, mid)
        assert m_after is not None
        assert m_after.spent_total_minor == 3_000
        assert m_after.status == "EXHAUSTED"
        rec = run_reconciliation(s)
        assert rec.passed is True
        assert rec.trial_balance_by_currency == {"USD": 0}


def test_old_hold_refund_cannot_offset_recent_mandate_debit(pg_engine_and_factory, monkeypatch) -> None:
    _, factory = pg_engine_and_factory
    ledger = LedgerService()
    past = datetime.now(UTC) - timedelta(hours=25)

    class PastDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return past.astimezone(tz)

    with session_scope(factory) as s:
        sender, held = ledger.create_user_accounts(s, "mandate_sender", "USD")
        recipient, _ = ledger.create_user_accounts(s, "mandate_recipient", "USD")
        ledger.deposit(s, sender.id, 10_000, "USD")
        mandate = ledger.create_mandate(
            s,
            agent_id="daily_limit_agent",
            source_account_id=sender.id,
            currency="USD",
            max_per_tx_minor=1_000,
            max_daily_minor=1_000,
            max_total_minor=3_000,
        )
        with monkeypatch.context() as clock:
            clock.setattr(models, "datetime", PastDatetime)
            _, hold = ledger.place_hold(
                s, sender.id, held.id, recipient.id, 900, "USD", charge_fee=False, mandate_id=mandate.id
            )

    with session_scope(factory) as s:
        ledger.post_transfer(s, sender.id, recipient.id, 900, "USD", charge_fee=False, mandate_id=mandate.id)
        ledger.release_hold(s, hold.id)

    with pytest.raises(MandateViolationError, match="24h daily limit"), session_scope(factory) as s:
        ledger.post_transfer(s, sender.id, recipient.id, 200, "USD", charge_fee=False, mandate_id=mandate.id)


def test_merkle_checkpoint_excludes_earlier_entry_that_commits_late(pg_engine_and_factory) -> None:
    _, factory = pg_engine_and_factory
    ledger = LedgerService()
    with session_scope(factory) as s:
        senders = [ledger.create_user_accounts(s, f"proof_sender_{i}", "USD")[0] for i in range(2)]
        recipients = [ledger.create_user_accounts(s, f"proof_recipient_{i}", "USD")[0] for i in range(2)]
        for sender in senders:
            ledger.deposit(s, sender.id, 10_000, "USD")

    with session_scope(factory) as late_session:
        late = ledger.post_transfer(
            late_session, senders[0].id, recipients[0].id, 1_000, "USD", charge_fee=False
        )
        with session_scope(factory) as s:
            early = ledger.post_transfer(s, senders[1].id, recipients[1].id, 1_000, "USD", charge_fee=False)
            assert late.created_at < early.created_at
        with session_scope(factory) as s:
            checkpoint = create_merkle_checkpoint(s)

    with session_scope(factory) as s:
        assert build_merkle_inclusion_proof(s, early.id, checkpoint.id)["verified"]
        with pytest.raises(LookupError, match="not included"):
            build_merkle_inclusion_proof(s, late.id, checkpoint.id)
        assert run_reconciliation(s).passed
        new_checkpoint = create_merkle_checkpoint(s)
        assert build_merkle_inclusion_proof(s, late.id)["checkpoint_id"] == new_checkpoint.id


def test_policy_replay_uses_live_rule_priority_and_real_model_scores(pg_config, pg_engine_and_factory, monkeypatch):
    pg_config.rules.hard_velocity_1m_limit = 1
    app = create_app(pg_config)
    client = TestClient(app)
    ledger = app.state.ledger
    monkeypatch.setattr(app.state.scorer, "score_for_replay", lambda profile, features: 0.03)

    with session_scope(app.state.session_factory) as s:
        vip, _ = ledger.create_user_accounts(s, "vip_treasury", "USD")
        sender, _ = ledger.create_user_accounts(s, "regular_sender", "USD")
        blocked, _ = ledger.create_user_accounts(s, "sanctioned_entity", "USD")
        recipient, _ = ledger.create_user_accounts(s, "replay_recipient", "USD")
        ledger.deposit(s, vip.id, 10_000, "USD")
        s.add(
            RiskAssessment(
                id="ra_legacy_velocity",
                model_profile="rules_engine",
                model_version="rules_v1",
                threshold_version="rules_v1",
                risk_score=1.0,
                decision="DECLINE",
                latency_ms=0.1,
                features_json={"tx_count_1m": 1.0},
                triggered_rules_json=[{"rule_id": "HARD_VELOCITY_CEILING"}],
            )
        )

    app.state.velocity.record_event(sender.id, recipient.id, 1_000, "seed-prior-transfer")
    for source, expected in (
        (vip, "VIP_ALLOWLIST_BYPASS"),
        (sender, "HARD_VELOCITY_CEILING"),
        (blocked, "OFAC_SANCTIONS_BLOCKLIST"),
    ):
        response = client.post(
            "/v1/transfers",
            headers={"Idempotency-Key": source.id},
            json={"source_account_id": source.id, "destination_account_id": recipient.id, "amount_minor": 1_000},
        )
        assert response.status_code == 200
        assert response.json()["risk"]["triggered_rules"][0]["rule_id"] == expected

    replay = client.post(
        "/v1/saas/risk-policy/simulate",
        json={"t_low": 0.1, "t_high": 0.5, "hard_velocity_1m_limit": 5},
    ).json()
    assert replay["total_evaluated"] == 4
    assert replay["total_unreplayable"] == 1
    assert replay["transitions"] == {"DECLINE->APPROVE": 1}
    assert replay["simulated_counts"] == {"APPROVE": 2, "HOLD": 0, "DECLINE": 1}
