# FinTech Multi-Tenant B2B SaaS Payments Ledger + Millisecond Fraud Scoring Engine

A production-grade B2B SaaS payments ledger and real-time fraud scoring platform combining an **ACID PostgreSQL multi-tenant double-entry ledger** (`FORCE ROW LEVEL SECURITY`, ordered row locking, 16-way sharded fee sinks, Stripe-style idempotency, partial captures, 4-leg FX with server-authoritative quotes, chargebacks with insolvent-merchant loss absorption, cryptographic hash chains + Merkle checkpoints, transactional outbox + DLQ) with a **sub-millisecond ONNX Runtime fraud scoring engine** (zero-pickle native LightGBM + ONNX artifacts with SHA-256 verification, Platt calibration, lazy C++ TreeSHAP on `HOLD`/`DECLINE`, per-tenant Shadow Mode & risk policies, stateful circuit breaker, and PSI drift monitoring).

## Architecture & Capabilities

- **Multi-Tenant B2B SaaS Isolation**:
  - PostgreSQL `FORCE ROW LEVEL SECURITY` across all 12 domain tables using transaction-local `SET LOCAL app.current_tenant_id`.
  - Isolated `sandbox` (`fl_test_*`) and `live` (`fl_live_*`) namespaces per tenant, dual-key zero-downtime rotation, instant revocation, per-plan sliding-window rate limits, usage metering, and immutable SIEM audit logs.
  - Platform-only `platform:admin` onboarding scope (`POST /v1/saas/tenants`), BOLA account ownership enforcement, `treasury:funding` isolation, and fail-closed production boot guard (`assert_production_safe()`).
- **ACID Double-Entry Ledger Invariants**:
  - Strict integer minor units (`BIGINT`) with PostgreSQL deferred per-currency zero-sum triggers, append-only immutability triggers, and partial unique reversal index (`uq_journal_single_reversal`).
  - Deadlock-free `ORDER BY account_id ASC FOR UPDATE` locking (`populate_existing=True`), 16-way sharded fee sinks, per-tenant linearizable 24h outbound spend caps, bitemporal `effective_at`, and 5-invariant reconciliation + Merkle checkpoints.
- **Millisecond Fraud Scoring & Rules Engine**:
  - Atomic multi-pod Redis Lua velocity store + in-flight burst reservation + fan-in mule-ring collector detection (`dest_unique_senders_1h`).
  - Deterministic Rules Engine (`OFAC_SANCTIONS_BLOCKLIST`, `HARD_VELOCITY_CEILING`, `VIP_ALLOWLIST_BYPASS`, `MULE_RING_FAN_IN`) + two separated ML profiles (`ledger_v1` hot path and `card_v1` Kaggle credit-card schema).
  - Zero-pickle artifacts (`.onnx`, `.lgbm.txt`, `.shadow.txt`) verified via SHA-256 on load, `< 0.1 ms` happy-path ONNX inference, lazy TreeSHAP computed against each tenant's custom `(t_low, t_high)` thresholds, and stateful `CLOSED`/`OPEN`/`HALF_OPEN` circuit breaker.
- **Transactional Outbox & SSRF-Protected Webhooks**:
  - `FOR UPDATE SKIP LOCKED` relay worker with per-tenant `whsec_*` HMAC-SHA256 signatures, Dead-Letter Queue replay, and HTTPS-only SSRF protection (blocking loopback, RFC1918 private, single-label internal, and cloud metadata IPs at both registration and delivery).

## Quickstart

### Local Development
```bash
uv sync --python 3.12 --extra dev

# 1. Run PostgreSQL Alembic migrations
uv run alembic upgrade head

# 2. Train & export zero-pickle ONNX + LightGBM models (pre-trained models included in data/models/)
uv run fintech-engine train

# 3. Run the 33-test real-PostgreSQL test suite & linter
uv run ruff check src tests app migrations
uv run pytest -v

# 4. Run 100-worker PostgreSQL concurrency & ONNX latency stress benchmark
uv run fintech-engine benchmark

# 5. Start API (:8000), background worker, and Streamlit Ops Dashboard (:8501)
uv run uvicorn fintech_engine.api.app:app --host 0.0.0.0 --port 8000
uv run fintech-engine worker
uv run streamlit run app/dashboard.py
```

### Full Stack via Docker Compose
```bash
docker compose up --build
```
Starts PostgreSQL, Redis, FastAPI (`http://localhost:8000/docs`), the background maintenance worker, and the Streamlit Operations Dashboard (`http://localhost:8501`).
