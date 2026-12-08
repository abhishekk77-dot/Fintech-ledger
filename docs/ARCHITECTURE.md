# Architecture & Technical Deep Dive

This document explains the internal invariants, concurrency proofs, multi-tenant isolation model, ML serving design, and AppSec threat model behind `fintech-engine`.

---

## 1. Double-Entry Ledger Invariants (Database-Enforced)

Every monetary movement is stored in **strict integer minor units** (`BIGINT`, e.g., `$12.34 = 1234` cents). Floating-point values are rejected at both the Pydantic schema (`StrictInt`) and service layers.

### PostgreSQL Triggers (`migrations/versions/0001_initial_schema.py`)
1. **Per-Currency Zero-Sum Constraint (`DEFERRABLE INITIALLY DEFERRED`)**:
   At `COMMIT` time, PostgreSQL verifies that every `journal_entries` record has at least 2 legs per currency and `SUM(signed_amount_minor) = 0` for every currency touched by that entry. Multi-currency 4-leg FX transfers balance to `0` in both the source currency and the destination currency independently.
2. **Append-Only Immutability Triggers**:
   `BEFORE UPDATE OR DELETE` triggers block any mutation or deletion of posted `ledger_lines` and `journal_entries`. Corrections must be posted as explicit compensating entries (reversals or chargebacks).
3. **Single-Reversal Guard**:
   A partial unique index (`uq_journal_single_reversal`) on `parent_entry_id` prevents concurrent double-refund / double-chargeback races at the database constraint level.

### Deadlock-Free Concurrency & Hot-Account Sharding
- **Ordered Row Locking**: Before mutating balances or checking 24h outbound spend limits, `_lock_accounts_ordered()` locks every participating account via `SELECT ... ORDER BY id ASC FOR UPDATE` with SQLAlchemy `populate_existing=True` (preventing stale identity-map reads under PostgreSQL `READ COMMITTED`). Strictly ascending lock order mathematically eliminates `A -> B` vs `B -> A` deadlocks.
- **16-Way Sharded Fee Sinks**: Instead of serializing every transaction through a single `SYSTEM:PLATFORM_FEE:USD` row, fees are deterministically hashed across 16 shards (`SYSTEM:PLATFORM_FEE:USD:SHARD_00`..`15`), preserving linear horizontal throughput.
- **Insolvent-Merchant Chargebacks**: If a merchant has already withdrawn funds before a chargeback arrives, the ledger debits what remains from the merchant and atomically absorbs the shortfall into `SYSTEM:CHARGEBACK_LOSS:<CCY>` (`allow_negative=True`) so the buyer is refunded without breaking zero-sum invariants.

---

## 2. Multi-Tenant B2B SaaS Isolation (`FORCE ROW LEVEL SECURITY`)

```mermaid
sequenceDiagram
    participant C as B2B Customer (fl_live_*)
    participant A as RBACAuthorizer
    participant S as session_scope()
    participant PG as PostgreSQL (non-superuser)

    C->>A: Request with X-API-Key
    A->>PG: Lookup SHA-256 key hash in __system__ scope
    A-->>S: CallerPrincipal(rls_tenant_id="org_abc:live")
    S->>PG: SELECT set_config('app.current_tenant_id', 'org_abc:live', true)
    S->>PG: Execute query (even without WHERE tenant_id = ...)
    PG-->>S: Returns ONLY rows matching org_abc:live (USING + WITH CHECK enforced)
```

- All 12 domain tables (`accounts`, `journal_entries`, `ledger_lines`, `holds`, `disputes`, `fx_quotes`, `idempotency_keys`, `risk_assessments`, `outbox_events`, `ledger_checkpoints`, `webhook_endpoints`, `usage_events`, `audit_logs`, `tenant_risk_policies`) run under `ALTER TABLE ... ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY`.
- The database role `fintech` is provisioned with `NOSUPERUSER NOBYPASSRLS`, guaranteeing PostgreSQL enforces both `USING` (reads) and `WITH CHECK` (writes) on every transaction.
- Each B2B organization receives two completely isolated namespaces: `org_<id>:sandbox` (`fl_test_*`) and `org_<id>:live` (`fl_live_*`).

---

## 3. Millisecond Fraud Pipeline & Lazy TreeSHAP

```mermaid
flowchart TD
    Req["POST /v1/transfers"] --> Reserve["Reserve In-Flight Burst (Redis Lua / In-Memory)"]
    Reserve --> Rules{"Deterministic Rules Engine"}
    Rules -->|"OFAC / Hard Velocity"| Decline["DECLINE (0 ledger writes)"]
    Rules -->|"Mule Ring Fan-In"| Hold["HOLD (Escrow to HELD account)"]
    Rules -->|"VIP Allowlist"| Approve["APPROVE (Direct Settlement)"]
    Rules -->|"PASS_TO_ML"| CB{"Circuit Breaker State?"}
    CB -->|"OPEN"| FailSafe["Fail-Safe (<0.05ms): HOLD >= $500, APPROVE < $500"]
    CB -->|"CLOSED / HALF_OPEN"| ONNX["ONNX Runtime + Platt Calibration (<0.1ms p99)"]
    ONNX --> Threshold{"Compare vs Tenant (t_low, t_high)"}
    Threshold -->|"< t_low"| Approve
    Threshold -->|"[t_low, t_high)"| SHAP1["Lazy C++ TreeSHAP (Top-3)"] --> Hold
    Threshold -->|">= t_high"| SHAP2["Lazy C++ TreeSHAP (Top-3)"] --> Decline
    Approve --> ShadowCheck{"Shadow Mode Enabled?"}
    Hold --> ShadowCheck
    Decline --> ShadowCheck
    ShadowCheck -->|"Shadow ON"| LogShadow["Log SHADOW_HOLD / SHADOW_DECLINE, Post Transfer"]
    ShadowCheck -->|"Shadow OFF"| Enforce["Enforce Ledger Action"]
```

### Key ML Engineering Decisions
- **Two Separated Scoring Profiles**: `ledger_v1` (14 entity/velocity/fan-in transfer features) and `card_v1` (Kaggle Credit Card `Time`, `Amount`, `V1..V28` schema) never mix feature spaces.
- **Zero-Pickle Model Artifacts**: All models are stored as ONNX graphs (`.onnx`) + native LightGBM text files (`.lgbm.txt`, `.shadow.txt`) with SHA-256 digests verified before loading (`ModelIntegrityError` on mismatch).
- **In-Flight Velocity Reservation**: Concurrent burst transfers reserve a velocity slot before scoring so simultaneous requests cannot race past velocity rules; failed transactions release their reservation in `finally`.
- **Shadow Mode & Champion-Challenger**: Every ML evaluation optionally computes a `shadow_score` from the challenger model, and tenants can toggle `shadow_mode=true` to safely measure precision/recall on live traffic before turning on active blocks.
- **Drift Monitoring**: `GET /v1/drift` computes Population Stability Index (PSI) across feature histograms saved at training time (`reference_bins`) vs recent live `risk_assessments`.

---

## 4. Cryptographic Audit Trail & Transactional Outbox

- **Entry Hash Chain + Merkle Checkpoints + Inclusion Proofs**: Every `JournalEntry` computes a canonical SHA-256 `entry_hash` over its ID, type, currency, and ordered legs. `POST /v1/reconcile/checkpoint` (and the background worker) seals batches into binary SHA-256 Merkle roots stored in `ledger_checkpoints`, and `GET /v1/entries/{entry_id}/proof` returns an `O(log N)` inclusion proof verifiable completely offline via `verify_merkle_inclusion_proof()`.
- **AI-Agent Scoped Spending Mandates**: `spending_mandates` (RLS-protected) enforces per-transaction, rolling 24h daily, lifetime total, expiry, and recipient-owner allowlist caps atomically under a strict deadlock-free lock hierarchy (`Hold -> SpendingMandate -> Accounts ASC`). Released or partially captured holds automatically refund unused budget back to the mandate.
- **Counterfactual Risk Policy Simulator**: `POST /v1/saas/risk-policy/simulate` replays historical RLS-scoped `risk_assessments` against candidate `(t_low, t_high)` and rule thresholds to quantify exact decision transitions, fraud dollars prevented, and false-positive customer friction without mutating live state.
- **Transactional Outbox + DLQ**: `OutboxEvent` rows are inserted inside the exact same ACID transaction as the `LedgerLine` writes. `OutboxRelayWorker` claims batches with `SELECT ... FOR UPDATE SKIP LOCKED`, signs payloads with each tenant's `whsec_*` HMAC-SHA256 secret, re-validates webhook URLs against SSRF at delivery time, dead-letters after `max_attempts`, and supports `POST /v1/saas/outbox/{event_id}/replay-dlq`.

---

## 5. Threat Model Summary

| Threat | Defense | Verified By |
| :--- | :--- | :--- |
| Cross-tenant data leak / IDOR | PostgreSQL `FORCE RLS` + BOLA `assert_account_ownership()` | `test_b2b_saas_multitenant.py`, `test_security_redteam.py` |
| Customer onboarding privilege escalation | `POST /v1/saas/tenants` requires `platform:admin` (excluded from customer scopes) | `test_tenant_key_cannot_onboard_new_tenants_privilege_escalation` |
| Webhook SSRF to cloud metadata (`169.254.169.254`) or internal hosts | `validate_webhook_url()` at registration & delivery (HTTPS-only, FQDN, IP + DNS checks) | `test_webhook_ssrf_protection_blocks_non_https_private_and_metadata_urls` |
| Client FX rate manipulation / quote replay | Server-authoritative single-use `fx_quotes` locked `FOR UPDATE` | `test_p0_2_fx_rejects_client_supplied_rate_and_quote_replay` |
| Malicious model deserialization (RCE) | Zero `pickle`/`joblib`; SHA-256 verified ONNX + native LightGBM text files | `test_p1_1_zero_pickle_and_model_sha256_tamper_detection` |
| Scorer DoS / injected latency | `extra="forbid"` schemas + stateful circuit breaker | `test_p0_1_public_api_rejects_injected_circuit_breaker_delay` |
| Insecure production deployment | Fail-closed `assert_production_safe()` boot guard | `test_p0_4_production_fail_closed_boot_guard` |
