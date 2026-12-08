# FinTech Ledger & Real-Time Fraud Engine

> **Modern Treasury + Stripe Radar in one self-hostable, multi-tenant B2B SaaS backend.**  
> ACID double-entry money movement enforced inside PostgreSQL (`FORCE ROW LEVEL SECURITY` + deferred zero-sum triggers) paired with sub-millisecond ONNX Runtime fraud scoring and lazy C++ TreeSHAP explanations.

[![CI](https://github.com/abhishekk77-dot/fintech-ledger-risk-/actions/workflows/ci.yml/badge.svg)](https://github.com/abhishekk77-dot/fintech-ledger-risk-/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%2F18_FORCE_RLS-336791?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-%3C0.1ms_p99-005CED)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Why This Exists

Most payment systems break in one of three places under real production traffic. This engine solves all three from the ground up:

1. **Money Bugs & Race Conditions** — Floating-point math, concurrent double-spends, and circular-transfer deadlocks (`A -> B` vs `B -> A`). Solved via strict integer minor units (`BIGINT`), deterministic `ORDER BY account_id ASC FOR UPDATE` locking, 16-way sharded fee sinks, and PostgreSQL deferred zero-sum & append-only immutability triggers.
2. **Slow or Black-Box Fraud Models** — Heavy ML pipelines stall checkout or decline users without reasons. Solved via single-threaded ONNX Runtime (`0.083 ms` p99 happy-path), zero-pickle SHA-256 verified models, **lazy C++ TreeSHAP** (computed *only* on `HOLD`/`DECLINE`), per-tenant **Shadow Mode**, and a stateful `CLOSED`/`OPEN`/`HALF_OPEN` circuit breaker.
3. **Multi-Tenant Data Leaks** — One forgotten `WHERE tenant_id = ?` leaks customer ledgers. Solved via database-enforced PostgreSQL `FORCE ROW LEVEL SECURITY` across all 12 domain tables, separating every customer's `sandbox` (`fl_test_*`) and `live` (`fl_live_*`) namespaces at the storage engine level.

---

## System Architecture

```mermaid
flowchart TD
    classDef edge fill:#1d4ed8,stroke:#1e3a8a,color:#ffffff,font-weight:bold
    classDef risk fill:#7c3aed,stroke:#4c1d95,color:#ffffff,font-weight:bold
    classDef ledger fill:#047857,stroke:#064e3b,color:#ffffff,font-weight:bold
    classDef db fill:#0f172a,stroke:#334155,color:#f8fafc,font-weight:bold
    classDef async fill:#b45309,stroke:#78350f,color:#ffffff,font-weight:bold

    subgraph L1["1. Multi-Tenant API Gateway & Security Boundary"]
        direction LR
        Client["B2B Customer App
fl_test_* Sandbox / fl_live_* Live"]:::edge
        Gateway["FastAPI Gateway
RBAC Scopes · Plan Rate Limiter
BOLA Ownership · Tenant Idempotency"]:::edge
        Client --> Gateway
    end

    subgraph L2["2. Millisecond Fraud & Risk Engine"]
        direction TB
        subgraph L2A["Pre-ML Guardrails"]
            direction LR
            Velocity["Velocity & Graph Store
Redis Lua · In-Flight Burst
Mule-Ring Fan-In"]:::risk
            Rules["Deterministic Rules Engine
OFAC Blocklist · Hard Velocity
VIP Allowlist · Mule Fan-In"]:::risk
            Velocity --> Rules
        end
        subgraph L2B["ML Scoring & Explainability"]
            direction LR
            ONNX["ONNX Runtime Scorer
<0.1ms p99 · Platt Calibrated
Stateful Circuit Breaker"]:::risk
            SHAP["Lazy C++ TreeSHAP
Runs ONLY on HOLD / DECLINE
+ Per-Tenant Shadow Mode"]:::risk
            ONNX -->|"HOLD / DECLINE"| SHAP
        end
        Rules -->|"PASS_TO_ML"| ONNX
    end

    subgraph L3["3. ACID Double-Entry Ledger & Storage"]
        direction LR
        Ledger["Ledger Core Service
Integer Minor Units (BIGINT)
Ordered FOR UPDATE · 16 Fee Shards
Daily Caps · 4-Leg FX · Partial Holds"]:::ledger
        PG[("PostgreSQL 16 / 18
FORCE ROW LEVEL SECURITY (12 tables)
Deferred Zero-Sum & Append-Only Triggers
SHA-256 Hash Chain + Merkle Roots")]:::db
        Ledger <--> PG
    end

    subgraph L4["4. Async Delivery, Audit & Observability"]
        direction LR
        Worker["Background Worker
SKIP LOCKED Outbox Relay
Hold Expiry · Merkle Checkpoints"]:::async
        Webhook["Customer Webhooks & Ops
HTTPS + HMAC-SHA256 · SSRF Guard · DLQ
Streamlit Dashboard · /metrics · PSI Drift"]:::async
        Worker --> Webhook
    end

    Gateway --> Velocity
    ONNX -->|"APPROVE (Fast Path)"| Ledger
    SHAP -->|"Escrow HOLD / Log DECLINE"| Ledger
    PG -->|"Transactional Outbox & Audit"| Worker
```

### How a Request Flows (End to End)
1. **Auth, Isolation & Idempotency**: Every request authenticates via SHA-256 hashed `fl_test_*` / `fl_live_*` keys, enforces per-plan rate limits + BOLA ownership, locks its tenant-scoped `Idempotency-Key`, and sets transaction-local `SET LOCAL app.current_tenant_id` in PostgreSQL.
2. **Real-Time Risk Scoring (`< 0.1 ms` happy path)**: Reserves an in-flight velocity slot, evaluates deterministic rules, and runs zero-pickle ONNX inference against the tenant's custom `(t_low, t_high)` thresholds. Lazy C++ TreeSHAP runs **only** when a transaction is `HOLD` or `DECLINE`.
3. **ACID Double-Entry Settlement**: Locks participating accounts in strictly ascending `account_id` order (`FOR UPDATE`), checks linearizable 24h outbound spend caps, routes platform fees across 16 sharded accounts, and commits balanced integer legs + an `OutboxEvent` in one atomic PostgreSQL transaction.
4. **Reliable Async Delivery & Audit**: The background worker claims outbox rows with `FOR UPDATE SKIP LOCKED`, validates destination URLs against SSRF, signs payloads with the tenant's `whsec_*` HMAC-SHA256 secret, expires stale holds, and seals batches into SHA-256 Merkle checkpoints.

For deep-dive database invariants, locking proofs, RLS policies, and the AppSec threat model, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Verified Benchmarks & Model Quality

Measured directly against real PostgreSQL (`uv run fintech-engine benchmark` and `uv run pytest -v`):

| Category | Metric | Measured Result |
| :--- | :--- | :--- |
| **Concurrency & ACID** | 50 concurrent $20 double-spends on a $100 account | **Exact `5` posted / `45` rejected** (`0` overdrafts) |
| **Deadlock Safety** | 50 opposing circular transfers (`25 A->B`, `25 B->A`) | **`0` deadlocks**, `50/50` settled in `0.746s` |
| **Ledger Integrity** | 5-invariant trial balance + hash chain + Merkle audit | **`$0.00` drift**, `0` corrupted hashes |
| **ONNX Inference (Happy Path)** | `APPROVE` latency (1,000 calls, single-thread CPU) | **`0.027 ms` p50 / `0.083 ms` p99** |
| **Flagged + Lazy TreeSHAP** | `HOLD`/`DECLINE` latency incl. C++ TreeSHAP | **`1.63 ms` p50 / `2.27 ms` p99** |
| **Fraud Model (`ledger_v1`)** | Chronological holdout PR-AUC / Dollar Recall @ 1% FPR | **`0.9026` PR-AUC / `99.0%` Dollar Recall** |
| **Card Model (`card_v1`)** | Chronological holdout PR-AUC / Dollar Recall @ 1% FPR | **`0.9054` PR-AUC / `100.0%` Dollar Recall** |
| **Automated Test Suite** | Real-PostgreSQL integration, race, RLS & red-team tests | **`33 / 33` passing** |

---

## Quickstart (2 Minutes)

### Option 1 — Full Stack with Docker Compose
```bash
git clone https://github.com/abhishekk77-dot/fintech-ledger-risk-.git
cd fintech-ledger-risk-
docker compose up --build
```
- **API & Swagger Docs**: `http://localhost:8000/docs`
- **Operations & Risk Dashboard (Streamlit)**: `http://localhost:8501`

### Option 2 — Local Development with `uv`
```bash
uv sync --python 3.12 --extra dev

# 1. Apply PostgreSQL migrations (tables, deferred zero-sum triggers, FORCE RLS)
uv run alembic upgrade head

# 2. Run the 60-second end-to-end B2B SaaS walkthrough
uv run python examples/quickstart.py

# 3. Run linter & full 33-test real-PostgreSQL test suite
uv run ruff check src tests app migrations examples
uv run pytest -v

# 4. Launch API, background worker, and Streamlit dashboard
uv run uvicorn fintech_engine.api.app:app --host 0.0.0.0 --port 8000
uv run fintech-engine worker
uv run streamlit run app/dashboard.py
```

> Pre-trained, SHA-256 verified zero-pickle models live in `data/models/`. To retrain from scratch (or on Kaggle's `creditcard.csv`), run `uv run fintech-engine train [--kaggle-csv path/to/creditcard.csv]`.

---

## 60-Second API Walkthrough

### 1. Platform admin onboards a B2B tenant (`platform:admin` scope)
```bash
curl -X POST http://localhost:8000/v1/saas/tenants \
  -H "X-API-Key: pk_admin_dev" \
  -H "Content-Type: application/json" \
  -d '{"name": "Acme Payments", "plan_tier": "growth"}'
```
Returns isolated `sandbox` (`fl_test_*`) and `live` (`fl_live_*`) API keys.

### 2. Customer sends a fraud-scored payment (`POST /v1/transfers`)
```bash
curl -X POST http://localhost:8000/v1/transfers \
  -H "X-API-Key: $TENANT_LIVE_KEY" \
  -H "Idempotency-Key: pay-2026-0001" \
  -H "Content-Type: application/json" \
  -d '{
    "source_account_id": "acct_..._alice_avail_usd",
    "destination_account_id": "acct_..._merchant_avail_usd",
    "amount_minor": 85000,
    "currency": "USD",
    "channel": "wire"
  }'
```

**Sample Response when Flagged (`HOLD` with Lazy TreeSHAP Reason Codes):**
```json
{
  "status": "HELD",
  "journal_entry_id": "je_9c4a...",
  "hold_id": "hold_71bf...",
  "currency": "USD",
  "amount_minor": 85000,
  "idempotency_key": "pay-2026-0001",
  "risk": {
    "model_profile": "ledger_v1",
    "risk_score": 0.0942,
    "decision": "HOLD",
    "latency_ms": 1.64,
    "reason_codes": [
      {"feature": "balance_drain_ratio", "shap_contribution": 1.8421, "direction": "increases_risk"},
      {"feature": "channel_risk_code", "shap_contribution": 0.9104, "direction": "increases_risk"},
      {"feature": "account_age_days", "shap_contribution": 0.6530, "direction": "increases_risk"}
    ]
  }
}
```
Risk ops can then partially capture (`POST /v1/holds/{hold_id}/capture`) or release (`POST /v1/holds/{hold_id}/release`) the hold.

---

## API Reference Cheat Sheet

| Domain | Method & Path | Description |
| :--- | :--- | :--- |
| **B2B Control Plane** | `POST /v1/saas/tenants` | Onboard a new tenant with sandbox & live namespaces (`platform:admin` only) |
| | `POST /v1/saas/api-keys/rotate` | Zero-downtime dual-key rotation with configurable grace period |
| | `POST /v1/saas/api-keys/{key_id}/revoke` | Instant API key revocation |
| | `GET / PUT /v1/saas/risk-policy` | Self-serve Shadow Mode, `(t_low, t_high)`, fees, daily limits, blocklists |
| | `POST / GET /v1/saas/webhooks` | Register HTTPS-only SSRF-guarded webhook with per-tenant `whsec_*` HMAC |
| | `GET /v1/saas/usage` & `/v1/saas/audit-logs` | Billing usage metering & immutable SIEM audit trail |
| **Core Ledger** | `POST /v1/accounts`, `GET /v1/accounts/{id}` | Create available+held accounts; query live or bitemporal `?as_of=` balance |
| | `POST /v1/deposits` | Fund an account from `SYSTEM:FUNDING` (`treasury:funding` scope) |
| | `POST /v1/transfers` | Fraud-scored, idempotent transfer with sharded platform fees |
| | `POST /v1/fx-quotes`, `POST /v1/fx-transfers` | Server-authoritative single-use FX quote & 4-leg `ROUND_HALF_EVEN` settlement |
| **Risk Ops & Audit** | `POST /v1/holds/{id}/capture` & `/release` | Full/partial hold capture or release (`FOR UPDATE` protected) |
| | `POST /v1/entries/{id}/chargeback` | Double-refund-guarded chargeback with insolvent-merchant loss absorption |
| | `POST /v1/score/card` | Standalone Kaggle-schema (`Time`, `Amount`, `V1..V28`) card fraud scorer |
| | `GET /v1/reconcile`, `POST /v1/reconcile/checkpoint` | 5-invariant ledger audit & cryptographic Merkle root checkpoint |
| | `GET /v1/drift`, `/health/live`, `/health/ready`, `/metrics` | PSI feature drift monitor, Kubernetes probes, and `O(1)` Prometheus metrics |

---

## Security & Production Hardening

| Control | Implementation |
| :--- | :--- |
| **Multi-Tenant Isolation** | PostgreSQL `FORCE ROW LEVEL SECURITY` on all 12 domain tables (`SET LOCAL app.current_tenant_id`) |
| **Privilege Boundaries** | `platform:admin` for tenant onboarding, `treasury:funding` for deposits, `platform:backdate` for custom `effective_at`, BOLA ownership checks on user accounts |
| **Zero-Pickle ML Supply Chain** | Native ONNX + LightGBM text boosters (`.lgbm.txt`) verified via SHA-256 checksums before load (`ModelIntegrityError` on tamper) |
| **Webhook SSRF Guard** | Blocks non-HTTPS, embedded credentials, single-label internal hostnames, loopback, RFC1918 private, IPv6 ULA, DNS-resolved private IPs, and cloud metadata (`169.254.169.254`) at registration **and** delivery |
| **Fail-Closed Production Boot** | `assert_production_safe()` refuses to boot in `FINTECH_ENV=production` with default secrets, dev API keys, or `require_auth=false` |

---

## Repository Structure

```text
fintech-ledger-risk/
├── src/fintech_engine/
│   ├── api/            # FastAPI app, DB+config RBAC/BOLA auth, Pydantic schemas
│   ├── db/             # SQLAlchemy models, PostgreSQL triggers, FORCE RLS policies
│   ├── ledger/         # ACID double-entry engine, idempotency, FX quotes, reconciliation, outbox DLQ
│   ├── fraud/          # Redis Lua velocity, rules engine, ONNX scorer, TreeSHAP, training, PSI drift
│   ├── saas/           # Tenant control plane, key rotation, risk policies, SSRF validator, metering
│   ├── cli.py          # CLI (`train`, `benchmark`, `reconcile`, `worker`)
│   └── worker.py       # Multi-tenant background maintenance worker
├── app/dashboard.py    # Streamlit Operations, Hold Review, Reconciliation & Drift Dashboard
├── examples/           # Runnable 60-second end-to-end B2B SaaS walkthrough (`quickstart.py`)
├── migrations/         # Alembic PostgreSQL migrations
├── tests/              # 33 real-PostgreSQL tests (RLS, 100-worker races, red-team AppSec, ML SLA)
├── docs/               # Deep-dive architecture & threat model (`ARCHITECTURE.md`)
├── configs/            # Typed YAML defaults (`default.yaml`)
├── data/models/        # Pre-trained zero-pickle ONNX & LightGBM artifacts + SHA-256 metadata
├── Dockerfile
└── docker-compose.yml
```

## License

Released under the [MIT License](LICENSE).
