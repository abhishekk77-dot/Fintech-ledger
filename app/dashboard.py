"""Live FinTech Ops Dashboard: 5-Invariant Reconciliation, Transfer/FX Simulator, Partial Holds, Outbox & PSI Drift."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import select

from fintech_engine.api.auth import RBACAuthorizer
from fintech_engine.config import load_config
from fintech_engine.db.models import (
    Account,
    Hold,
    JournalEntry,
    LedgerCheckpoint,
    OutboxEvent,
    RiskAssessment,
)
from fintech_engine.db.session import create_db_engine, create_session_factory, session_scope
from fintech_engine.fraud.drift import evaluate_drift_report
from fintech_engine.fraud.features import build_ledger_feature_vector
from fintech_engine.fraud.rules import RulesEngine
from fintech_engine.fraud.scorer import RiskScorer
from fintech_engine.fraud.velocity import VelocityStore
from fintech_engine.ledger.idempotency import (
    IdempotencyInProgressError,
    IdempotencyPayloadMismatchError,
    claim_idempotency_key,
    complete_idempotency_key,
)
from fintech_engine.ledger.outbox import OutboxRelayWorker
from fintech_engine.ledger.reconcile import create_merkle_checkpoint, run_reconciliation
from fintech_engine.ledger.service import LedgerService, user_held_code

st.set_page_config(page_title="FinTech Ledger & Millisecond Fraud Engine", page_icon="🏦", layout="wide")


@st.cache_resource
def get_runtime() -> dict[str, Any]:
    cfg = load_config()
    engine = create_db_engine(cfg.database)
    factory = create_session_factory(engine)
    ledger = LedgerService(cfg.ledger)
    velocity = VelocityStore(cfg.velocity)
    rules = RulesEngine(cfg.rules)
    scorer = RiskScorer(cfg.fraud)
    outbox = OutboxRelayWorker(webhook_secret=cfg.auth.webhook_secret)
    with session_scope(factory) as s:
        ledger.bootstrap_system_accounts(s, cfg.ledger.default_currency)
        ledger.bootstrap_system_accounts(s, "EUR")
    return {
        "cfg": cfg,
        "engine": engine,
        "factory": factory,
        "ledger": ledger,
        "velocity": velocity,
        "rules": rules,
        "scorer": scorer,
        "outbox": outbox,
    }


rt = get_runtime()
cfg = rt["cfg"]
factory = rt["factory"]
ledger: LedgerService = rt["ledger"]
velocity: VelocityStore = rt["velocity"]
rules: RulesEngine = rt["rules"]
scorer: RiskScorer = rt["scorer"]
outbox_worker: OutboxRelayWorker = rt["outbox"]
MODEL_DIR = Path(cfg.fraud.model_dir)

# Enforce Ops Dashboard authentication when auth.require_auth is enabled
if cfg.auth.require_auth:
    st.sidebar.header("Ops Authentication")
    ops_key = st.sidebar.text_input("Operator X-API-Key (risk_ops:review)", type="password")
    try:
        RBACAuthorizer(cfg.auth).authenticate_and_authorize(ops_key or None, "risk_ops:review")
    except Exception:
        st.warning("Authentication required: enter a valid `risk_ops:review` API key in the sidebar.")
        st.stop()

st.title("FinTech Double-Entry Ledger & Millisecond Fraud Scoring Ops")
st.caption(
    "PostgreSQL ACID Double-Entry Ledger (ordered locking, 16-way fee shards, partial holds, 4-leg FX, Merkle checkpoints, SKIP LOCKED outbox) + Hybrid Rules & ONNX Fraud Engine."
)

# Top continuous 5-invariant reconciliation bar
with session_scope(factory) as s:
    rec = run_reconciliation(s)

c1, c2, c3, c4, c5, c6 = st.columns(6)
tb_usd = rec.trial_balance_by_currency.get("USD", 0)
c1.metric("Trial Balance (USD)", f"${tb_usd / 100:.2f}", delta="PASS (5/5 Invariants)" if rec.passed else "DRIFT!")
c2.metric("Balance Drift Accounts", str(len(rec.mismatched_accounts)))
c3.metric("Hash / Merkle Errors", str(len(rec.corrupted_entry_hashes) + len(rec.failed_merkle_checkpoints)))
c4.metric("Open Holds", str(rec.total_open_holds))
c5.metric("Circuit Breaker", scorer.circuit_breaker_state)
c6.metric("Loaded ONNX Profiles", ", ".join(scorer.profiles.keys()) or "None")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Transfer & 4-Leg FX Simulator", "Partial Hold Queue & Risk Audit", "Ledger, Merkle & Outbox", "ML Benchmarks & PSI Drift"]
)

with tab1:
    st.subheader("Execute Transfer Through Hybrid Rules + ONNX Risk Engine + ACID Ledger")
    with session_scope(factory) as s:
        usd_accts = list(
            s.execute(
                select(Account)
                .where(Account.account_type == "LIABILITY", Account.currency == "USD")
                .order_by(Account.code.asc())
            )
            .scalars()
            .all()
        )
        eur_accts = list(
            s.execute(
                select(Account)
                .where(Account.account_type == "LIABILITY", Account.currency == "EUR")
                .order_by(Account.code.asc())
            )
            .scalars()
            .all()
        )

    if len(usd_accts) < 2:
        st.info("Seed demo USD & EUR accounts to simulate live transfers and 4-leg FX conversions.")
        if st.button("Seed Demo Users (Alice, Bob, Merchant Acme USD & Euro Merchant EUR)"):
            with session_scope(factory) as s:
                a, _ = ledger.create_user_accounts(s, "alice", "USD")
                b, _ = ledger.create_user_accounts(s, "bob", "USD")
                m, _ = ledger.create_user_accounts(s, "merchant_acme", "USD")
                ledger.create_user_accounts(s, "euro_merchant", "EUR")
                ledger.deposit(s, a.id, 1_500_000, "USD")
                ledger.deposit(s, b.id, 500_000, "USD")
                ledger.deposit(s, m.id, 100_000, "USD")
            st.rerun()
    else:
        acct_map = {f"{a.code} (${a.balance_minor / 100:,.2f})": a for a in usd_accts}
        col_l, col_r = st.columns(2)
        with col_l:
            src_label = st.selectbox("Source Account (USD)", list(acct_map.keys()), index=0)
            dst_label = st.selectbox("Destination Account (USD)", list(acct_map.keys()), index=min(1, len(acct_map) - 1))
            amount_dollars = st.number_input("Amount (USD)", min_value=1.0, max_value=50_000.0, value=45.0, step=10.0)
            channel = st.selectbox("Channel", ["ach", "internal", "card_present", "web", "mobile_api", "wire"], index=0)
        with col_r:
            idem_key = st.text_input("Idempotency-Key", value=f"ui-{uuid.uuid4().hex[:8]}")
            sim_delay = st.slider("Simulate Scorer Delay (ms, >25ms trips circuit breaker)", 0, 50, 0)
            charge_fee = st.checkbox("Charge 0.50% sharded platform fee", value=True)

        if st.button("Submit USD Transfer", type="primary"):
            src = acct_map[src_label]
            dst = acct_map[dst_label]
            amt_minor = int(round(amount_dollars * 100))
            payload = {
                "source_account_id": src.id,
                "destination_account_id": dst.id,
                "amount_minor": amt_minor,
                "currency": "USD",
                "channel": channel,
                "charge_fee": charge_fee,
            }
            try:
                with session_scope(factory) as s:
                    claim = claim_idempotency_key(s, idem_key, payload, cfg.ledger.idempotency_lock_ttl_seconds)
                if claim.replayed:
                    st.info("Idempotent Replay! Exact cached response returned without double-charging.")
                    st.json(claim.response_body)
                else:
                    vel_snap = velocity.reserve_in_flight(src.id, dst.id, amt_minor, idem_key)
                    committed = False
                    try:
                        created = src.created_at if src.created_at.tzinfo else src.created_at.replace(tzinfo=UTC)
                        age_days = max(0.0, (datetime.now(UTC) - created).total_seconds() / 86_400.0)
                        feats = build_ledger_feature_vector(amt_minor, src.balance_minor, age_days, vel_snap, channel)
                        rule_eval = rules.evaluate(src.owner_id, dst.owner_id, amt_minor, vel_snap)
                        if rule_eval.action != "PASS_TO_ML":
                            decision = rule_eval.action
                            risk_score = 1.0 if decision == "DECLINE" else (0.6 if decision == "HOLD" else 0.0)
                            latency_ms = 0.05
                            reasons = rule_eval.triggered_rules
                            shadow_score = None
                            prof_name, m_ver, t_ver = "rules_engine", rule_eval.rule_version, rule_eval.rule_version
                        else:
                            risk = scorer.score(
                                cfg.fraud.ledger_model_name,
                                feats,
                                amount_minor=amt_minor,
                                include_shadow=True,
                                simulate_latency_ms=float(sim_delay),
                            )
                            decision, risk_score, shadow_score = risk.decision, risk.risk_score, risk.shadow_score
                            latency_ms, reasons = risk.latency_ms, risk.reason_codes
                            prof_name, m_ver, t_ver = risk.model_profile, risk.model_version, risk.threshold_version

                        with session_scope(factory) as s:
                            entry_id, hold_id = None, None
                            if decision in ("APPROVE", "FAIL_SAFE_APPROVE"):
                                je = ledger.post_transfer(s, src.id, dst.id, amt_minor, "USD", charge_fee=charge_fee, idempotency_key=idem_key)
                                entry_id, status_txt = je.id, "POSTED"
                            elif decision in ("HOLD", "FAIL_SAFE_HOLD"):
                                held_acct = s.execute(select(Account).where(Account.code == user_held_code(src.owner_id, "USD"))).scalar_one()
                                je, h = ledger.place_hold(s, src.id, held_acct.id, dst.id, amt_minor, "USD", charge_fee=charge_fee, idempotency_key=idem_key)
                                entry_id, hold_id, status_txt = je.id, h.id, "HELD"
                            else:
                                status_txt = "DECLINED"

                            s.add(
                                RiskAssessment(
                                    id=f"ra_{uuid.uuid4().hex}",
                                    idempotency_key=idem_key,
                                    journal_entry_id=entry_id,
                                    model_profile=prof_name,
                                    model_version=m_ver,
                                    threshold_version=t_ver,
                                    risk_score=risk_score,
                                    shadow_score=shadow_score,
                                    decision=decision,
                                    latency_ms=latency_ms,
                                    features_json=feats,
                                    reason_codes_json=reasons,
                                    triggered_rules_json=rule_eval.triggered_rules,
                                )
                            )
                            out_body = {
                                "status": status_txt,
                                "journal_entry_id": entry_id,
                                "hold_id": hold_id,
                                "risk_score": round(risk_score, 4),
                                "decision": decision,
                                "latency_ms": round(latency_ms, 3),
                                "reason_codes": reasons,
                            }
                            complete_idempotency_key(s, idem_key, 200, out_body)
                        committed = True
                        velocity.record_event(src.id, dst.id, amt_minor, idem_key)
                        st.success(f"{status_txt} | Decision={decision} | P(fraud)={risk_score:.4f} | Latency={latency_ms:.3f} ms")
                        st.json(out_body)
                    finally:
                        if not committed:
                            velocity.release_in_flight(src.id, dst.id, idem_key, committed=False)
            except (IdempotencyPayloadMismatchError, IdempotencyInProgressError, Exception) as exc:
                st.error(str(exc))

        if eur_accts:
            st.divider()
            st.subheader("4-Leg Multi-Currency FX Transfer (USD → EUR, Banker's Rounding)")
            fc1, fc2, fc3 = st.columns(3)
            fx_src_lbl = fc1.selectbox("USD Source", list(acct_map.keys()), key="fx_src")
            eur_map = {f"{a.code} (€{a.balance_minor / 100:,.2f})": a for a in eur_accts}
            fx_dst_lbl = fc2.selectbox("EUR Destination", list(eur_map.keys()), key="fx_dst")
            fx_usd_amt = fc3.number_input("USD Amount", min_value=1.0, value=100.0, step=10.0, key="fx_amt")
            fx_rate = st.text_input("FX Rate (USD -> EUR)", value="0.91745")
            if st.button("Execute 4-Leg FX Transfer"):
                try:
                    with session_scope(factory) as s:
                        je, eur_minor = ledger.post_fx_transfer(
                            s,
                            source_account_id=acct_map[fx_src_lbl].id,
                            destination_account_id=eur_map[fx_dst_lbl].id,
                            source_amount_minor=int(round(fx_usd_amt * 100)),
                            source_currency="USD",
                            destination_currency="EUR",
                            fx_rate=fx_rate,
                        )
                    st.success(f"Posted 4-leg FX entry `{je.id}`: ${fx_usd_amt:.2f} USD → €{eur_minor / 100:.2f} EUR")
                except Exception as exc:
                    st.error(str(exc))

with tab2:
    h_col1, h_col2 = st.columns([3, 1])
    h_col1.subheader("OPEN Risk Holds (Partial / Full Capture or Fraud Release)")
    if h_col2.button("Expire Stale Holds"):
        with session_scope(factory) as s:
            expired = ledger.expire_stale_holds(s)
        st.info(f"Expired {len(expired)} stale holds.")

    with session_scope(factory) as s:
        open_holds = list(
            s.execute(select(Hold).where(Hold.status == "OPEN").order_by(Hold.created_at.desc())).scalars().all()
        )
        assessments = list(
            s.execute(select(RiskAssessment).order_by(RiskAssessment.created_at.desc()).limit(30)).scalars().all()
        )

    if not open_holds:
        st.info("No OPEN holds right now.")
    else:
        for h in open_holds:
            with st.container(border=True):
                c_a, c_amt, c_b, c_c = st.columns([2.5, 1.2, 1, 1])
                c_a.write(
                    f"**Hold `{h.id}`** | Auth `${h.amount_minor / 100:,.2f} {h.currency}` | `{h.source_account_id}` → `{h.destination_account_id}`"
                )
                cap_dollars = c_amt.number_input(
                    "Capture ($)",
                    min_value=0.01,
                    max_value=float(h.amount_minor / 100.0),
                    value=float(h.amount_minor / 100.0),
                    key=f"amt_{h.id}",
                )
                if c_b.button("Capture", key=f"cap_{h.id}"):
                    with session_scope(factory) as s:
                        ledger.capture_hold(s, h.id, capture_amount_minor=int(round(cap_dollars * 100)))
                    st.rerun()
                if c_c.button("Release (Fraud)", key=f"rel_{h.id}"):
                    with session_scope(factory) as s:
                        ledger.release_hold(s, h.id, confirmed_fraud=True)
                    st.rerun()

    st.subheader("Recent Risk Assessments, Rules & TreeSHAP Reason Codes")
    if assessments:
        ra_df = pd.DataFrame(
            [
                {
                    "id": r.id,
                    "profile": r.model_profile,
                    "decision": r.decision,
                    "risk_score": round(r.risk_score, 4),
                    "shadow_score": round(r.shadow_score, 4) if r.shadow_score is not None else None,
                    "latency_ms": round(r.latency_ms, 3),
                    "true_label": r.true_label,
                    "rules": ", ".join(x.get("rule_id", "") for x in (r.triggered_rules_json or [])),
                    "top_reasons": ", ".join(
                        f"{rc.get('feature', rc.get('rule_id'))} ({rc.get('shap_contribution', rc.get('detail', rc.get('reason')))})"
                        for rc in (r.reason_codes_json or [])
                    ),
                }
                for r in assessments
            ]
        )
        st.dataframe(ra_df, width="stretch")

with tab3:
    b_a, b_b = st.columns(2)
    if b_a.button("Create Tamper-Evident Merkle Checkpoint"):
        with session_scope(factory) as s:
            cp = create_merkle_checkpoint(s)
        if cp:
            st.success(f"Checkpoint #{cp.id} ({cp.entry_count} entries): `{cp.merkle_root[:24]}...`")
    if b_b.button("Relay Unpublished Outbox Events (SKIP LOCKED + HMAC)"):
        with session_scope(factory) as s:
            relayed = outbox_worker.relay_batch(s, batch_size=50)
        st.success(f"Relayed {len(relayed)} HMAC-SHA256 signed outbox events.")

    with session_scope(factory) as s:
        accts = list(s.execute(select(Account).order_by(Account.code.asc())).scalars().all())
        entries = list(s.execute(select(JournalEntry).order_by(JournalEntry.created_at.desc()).limit(25)).scalars().all())
        checkpoints = list(s.execute(select(LedgerCheckpoint).order_by(LedgerCheckpoint.id.desc()).limit(10)).scalars().all())
        unpub_outbox = len(list(s.execute(select(OutboxEvent).where(OutboxEvent.published.is_(False))).scalars().all()))

    acct_df = pd.DataFrame(
        [
            {
                "id": a.id,
                "code": a.code,
                "type": a.account_type,
                "currency": a.currency,
                "allow_negative": a.allow_negative,
                "balance": a.balance_minor / 100.0,
                "status": a.status,
            }
            for a in accts
        ]
    )
    st.subheader(f"All Ledger Accounts (Unpublished Outbox: {unpub_outbox}, Merkle Checkpoints: {len(checkpoints)})")
    st.dataframe(acct_df, width="stretch")

    fee_shards = acct_df[acct_df["code"].str.startswith("SYSTEM:PLATFORM_FEE:USD")]
    if len(fee_shards) > 0:
        fig_sh = px.bar(fee_shards, x="code", y="balance", title="16-Way Sharded Platform Fee Sink Distribution")
        st.plotly_chart(fig_sh, width="stretch")

    if entries:
        st.subheader("Recent Immutable Bitemporal Journal Entries")
        je_df = pd.DataFrame(
            [
                {
                    "id": e.id,
                    "type": e.entry_type,
                    "currency": e.currency,
                    "effective_at": e.effective_at.isoformat(),
                    "entry_hash": e.entry_hash[:16] + "...",
                    "parent_entry_id": e.parent_entry_id,
                }
                for e in entries
            ]
        )
        st.dataframe(je_df, width="stretch")

with tab4:
    st.subheader("Chronological ML Fraud Benchmarks (No SMOTE, Cost-Optimal Thresholds)")
    for profile in [cfg.fraud.ledger_model_name, cfg.fraud.card_model_name]:
        mp = MODEL_DIR / f"{profile}.meta.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            st.markdown(f"**Profile `{profile}`** (source: `{m['data_source']}`, `t_low={m['t_low']}`, `t_high={m['t_high']}`)")
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("Test PR-AUC", f"{m['test_pr_auc']:.4f}")
            b2.metric("Recall @ 0.1% FPR", f"{100 * m['recall_at_0_1pct_fpr']:.1f}%")
            b3.metric("Recall @ 1.0% FPR", f"{100 * m['recall_at_1pct_fpr']:.1f}%")
            b4.metric("Dollar Recall @ 1% FPR", f"{100 * m['dollar_recall_at_1pct_fpr']:.1f}%")
            b5.metric("Brier Score", f"{m['test_brier']:.5f}")

    st.divider()
    st.subheader("Live Population Stability Index (PSI) Feature Drift Monitor")
    prof = scorer.profiles.get(cfg.fraud.ledger_model_name)
    if prof is not None and "reference_bins" in prof.meta:
        with session_scope(factory) as s:
            live_rows = list(
                s.execute(select(RiskAssessment.features_json).order_by(RiskAssessment.created_at.desc()).limit(500))
                .scalars()
                .all()
            )
        live_feats = [r for r in live_rows if isinstance(r, dict) and r]
        drift_rep = evaluate_drift_report(prof.meta["reference_bins"], live_feats)
        d1, d2, d3 = st.columns(3)
        d1.metric("Drift Status", drift_rep["status"])
        d2.metric("Max Feature PSI", f"{drift_rep['max_psi']:.4f}")
        d3.metric("Live Samples Scored", str(drift_rep["n_live_samples"]))
        if drift_rep.get("feature_psi"):
            psi_df = pd.DataFrame(
                [{"feature": k, "psi": v} for k, v in drift_rep["feature_psi"].items()]
            ).sort_values("psi", ascending=True)
            fig_psi = px.bar(psi_df, x="psi", y="feature", orientation="h", title="Feature PSI vs. Training Distribution")
            fig_psi.add_vline(x=0.10, line_dash="dash", line_color="orange")
            fig_psi.add_vline(x=0.25, line_dash="dash", line_color="red")
            st.plotly_chart(fig_psi, width="stretch")

    stress_path = MODEL_DIR / "stress_benchmark.json"
    if stress_path.exists():
        st.subheader("100-Worker PostgreSQL Concurrency & ONNX Latency Stress Report")
        st.json(json.loads(stress_path.read_text(encoding="utf-8")))
