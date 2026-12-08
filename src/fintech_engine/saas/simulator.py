"""Counterfactual Risk Policy Simulator ('What-If' replay over historical tenant RiskAssessments)."""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from fintech_engine.db.models import JournalEntry, RiskAssessment


def _normalize_decision(decision: str) -> str:
    if decision.startswith("SHADOW_"):
        return decision.removeprefix("SHADOW_")
    if decision == "FAIL_SAFE_HOLD":
        return "HOLD"
    if decision == "FAIL_SAFE_APPROVE":
        return "APPROVE"
    return decision


def _infer_amount_minor(
    assessment: RiskAssessment,
    entry_amounts: dict[str, int],
) -> int:
    if assessment.journal_entry_id and assessment.journal_entry_id in entry_amounts:
        return entry_amounts[assessment.journal_entry_id]
    feats = assessment.features_json or {}
    if "amount_log" in feats:
        try:
            amt_major = math.expm1(float(feats["amount_log"]))
            return max(0, int(round(amt_major * 100.0)))
        except (TypeError, ValueError, OverflowError):
            return 0
    return 0


def _evaluate_counterfactual(
    assessment: RiskAssessment,
    t_low: float,
    t_high: float,
    hard_velocity_1m_limit: int | None,
    mule_ring_unique_senders_1h_limit: int | None,
) -> str | None:
    triggered = {
        rule.get("rule_id") or rule.get("rule")
        for rule in assessment.triggered_rules_json or []
        if isinstance(rule, dict)
    }
    if "OFAC_SANCTIONS_BLOCKLIST" in triggered:
        return "DECLINE"

    feats = assessment.features_json or {}
    if hard_velocity_1m_limit is not None and float(feats.get("tx_count_1m", 0.0)) >= float(hard_velocity_1m_limit):
        return "DECLINE"

    context = assessment.policy_context_json or {}
    if "VIP_ALLOWLIST_BYPASS" in triggered or context.get("sender_allowlisted"):
        return "APPROVE"
    if "HARD_VELOCITY_CEILING" in triggered and "sender_allowlisted" not in context:
        return None

    if mule_ring_unique_senders_1h_limit is not None and float(feats.get("dest_unique_senders_1h", 0.0)) >= float(
        mule_ring_unique_senders_1h_limit
    ):
        return "HOLD"

    if assessment.model_profile == "rules_engine":
        score = context.get("model_score")
    elif assessment.decision.startswith("FAIL_SAFE_"):
        score = None
    else:
        score = assessment.risk_score
    if score is None:
        return None
    if score >= t_high:
        return "DECLINE"
    if score >= t_low:
        return "HOLD"
    return "APPROVE"


def simulate_risk_policy(
    session: Session,
    *,
    t_low: float,
    t_high: float,
    hard_velocity_1m_limit: int | None = None,
    mule_ring_unique_senders_1h_limit: int | None = None,
    lookback_days: int = 30,
    limit: int = 5000,
    false_positive_friction_minor: int = 1_500,
    model_profile: str = "ledger_v1",
    tenant_id: str | None = None,
) -> dict[str, Any]:
    """Replay historical RLS-scoped RiskAssessments against a candidate policy without mutating state."""
    if not (0.0 < t_low < t_high < 1.0):
        raise ValueError(f"Invalid thresholds: require 0 < t_low ({t_low}) < t_high ({t_high}) < 1.")

    t0 = time.perf_counter()
    since = datetime.now(UTC) - timedelta(days=max(1, int(lookback_days)))

    query = select(RiskAssessment).where(
        RiskAssessment.created_at >= since,
        RiskAssessment.model_profile.in_([model_profile, "rules_engine"]),
    )
    if tenant_id is not None:
        query = query.where(RiskAssessment.tenant_id == tenant_id)
    rows = session.scalars(
        query.order_by(RiskAssessment.created_at.desc(), RiskAssessment.id.desc()).limit(max(1, int(limit)))
    ).all()

    # Bulk-load linked JournalEntry gross amounts in one query (zero N+1)
    entry_ids = [r.journal_entry_id for r in rows if r.journal_entry_id]
    entry_amounts: dict[str, int] = {}
    if entry_ids:
        entries = session.execute(select(JournalEntry).where(JournalEntry.id.in_(entry_ids))).scalars().all()
        for e in entries:
            meta = e.metadata_json or {}
            if "gross_amount_minor" in meta:
                entry_amounts[e.id] = int(meta["gross_amount_minor"])

    baseline_counts = {"APPROVE": 0, "HOLD": 0, "DECLINE": 0}
    simulated_counts = {"APPROVE": 0, "HOLD": 0, "DECLINE": 0}
    transitions: dict[str, int] = {}
    sample_flips: list[dict[str, Any]] = []

    labeled_count = 0
    labeled_fraud_count = 0
    baseline_fraud_caught_minor = 0
    simulated_fraud_caught_minor = 0
    baseline_false_positives = 0
    simulated_false_positives = 0
    total_changed = 0
    total_unreplayable = 0

    for r in rows:
        base_dec = _normalize_decision(r.decision)
        sim_dec = _evaluate_counterfactual(
            r,
            t_low=t_low,
            t_high=t_high,
            hard_velocity_1m_limit=hard_velocity_1m_limit,
            mule_ring_unique_senders_1h_limit=mule_ring_unique_senders_1h_limit,
        )
        if sim_dec is None:
            total_unreplayable += 1
            continue
        amt = _infer_amount_minor(r, entry_amounts)

        baseline_counts[base_dec] = baseline_counts.get(base_dec, 0) + 1
        simulated_counts[sim_dec] = simulated_counts.get(sim_dec, 0) + 1

        if base_dec != sim_dec:
            total_changed += 1
            key = f"{base_dec}->{sim_dec}"
            transitions[key] = transitions.get(key, 0) + 1
            if len(sample_flips) < 10:
                sample_flips.append(
                    {
                        "assessment_id": r.id,
                        "risk_score": round(float(r.risk_score), 6),
                        "amount_minor": amt,
                        "from_decision": base_dec,
                        "to_decision": sim_dec,
                        "true_label": r.true_label,
                    }
                )

        if r.true_label is not None:
            labeled_count += 1
            if r.true_label == 1:
                labeled_fraud_count += 1
                if base_dec in ("HOLD", "DECLINE"):
                    baseline_fraud_caught_minor += amt
                if sim_dec in ("HOLD", "DECLINE"):
                    simulated_fraud_caught_minor += amt
            elif r.true_label == 0:
                if base_dec in ("HOLD", "DECLINE"):
                    baseline_false_positives += 1
                if sim_dec in ("HOLD", "DECLINE"):
                    simulated_false_positives += 1

    fraud_caught_delta_minor = simulated_fraud_caught_minor - baseline_fraud_caught_minor
    fp_delta = simulated_false_positives - baseline_false_positives
    friction_delta_minor = fp_delta * int(false_positive_friction_minor)
    net_savings_minor = fraud_caught_delta_minor - friction_delta_minor

    return {
        "candidate_policy": {
            "t_low": t_low,
            "t_high": t_high,
            "hard_velocity_1m_limit": hard_velocity_1m_limit,
            "mule_ring_unique_senders_1h_limit": mule_ring_unique_senders_1h_limit,
            "lookback_days": lookback_days,
        },
        "total_evaluated": len(rows),
        "total_replayed": len(rows) - total_unreplayable,
        "total_unreplayable": total_unreplayable,
        "total_changed": total_changed,
        "baseline_counts": baseline_counts,
        "simulated_counts": simulated_counts,
        "additional_holds_delta": simulated_counts["HOLD"] - baseline_counts["HOLD"],
        "additional_declines_delta": simulated_counts["DECLINE"] - baseline_counts["DECLINE"],
        "transitions": transitions,
        "labeled_impact": {
            "labeled_count": labeled_count,
            "labeled_fraud_count": labeled_fraud_count,
            "baseline_fraud_caught_minor": baseline_fraud_caught_minor,
            "simulated_fraud_caught_minor": simulated_fraud_caught_minor,
            "fraud_caught_delta_minor": fraud_caught_delta_minor,
            "baseline_false_positives": baseline_false_positives,
            "simulated_false_positives": simulated_false_positives,
            "false_positive_delta": fp_delta,
            "estimated_friction_delta_minor": friction_delta_minor,
            "estimated_net_savings_minor": net_savings_minor,
        },
        "sample_flips": sample_flips,
        "simulation_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
