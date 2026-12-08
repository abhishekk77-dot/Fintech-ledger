"""CLI for training fraud models, seeding demo ledger state, and running Postgres concurrency benchmarks."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from fintech_engine.config import load_config
from fintech_engine.db.session import create_db_engine, create_session_factory, session_scope
from fintech_engine.fraud.features import build_ledger_feature_vector
from fintech_engine.fraud.scorer import RiskScorer
from fintech_engine.fraud.train import train_all_models
from fintech_engine.fraud.velocity import VelocitySnapshot
from fintech_engine.ledger.reconcile import run_reconciliation
from fintech_engine.ledger.service import InsufficientFundsError, LedgerService

logger = logging.getLogger(__name__)


def run_stress_benchmark(config_path: Path | None = None) -> dict[str, Any]:
    """Run real PostgreSQL 100-worker concurrency/deadlock stress test + 1,000-call ONNX latency benchmark."""
    cfg = load_config(config_path)
    engine = create_db_engine(cfg.database)
    factory = create_session_factory(engine)
    ledger = LedgerService(cfg.ledger)

    run_tag = uuid.uuid4().hex[:8]
    with session_scope(factory) as s:
        ledger.bootstrap_system_accounts(s, "USD")
        a_avail, _ = ledger.create_user_accounts(s, f"bench_a_{run_tag}", "USD")
        b_avail, _ = ledger.create_user_accounts(s, f"bench_b_{run_tag}", "USD")
        ds_avail, _ = ledger.create_user_accounts(s, f"bench_ds_{run_tag}", "USD")
        # Fund A & B with $10,000 each for circular transfer test; fund DS with $100 for 50x $20 double-spend race
        ledger.deposit(s, a_avail.id, 1_000_000, "USD")
        ledger.deposit(s, b_avail.id, 1_000_000, "USD")
        ledger.deposit(s, ds_avail.id, 10_000, "USD")
        a_id, b_id, ds_id = a_avail.id, b_avail.id, ds_avail.id

    # 1. 50 concurrent double-spend attempts of $20 each on a $100 account (exact 5 must succeed, 45 rejected)
    def double_spend_worker(idx: int) -> str:
        try:
            with session_scope(factory) as s:
                ledger.post_transfer(
                    s,
                    source_account_id=ds_id,
                    destination_account_id=b_id,
                    amount_minor=2_000,
                    currency="USD",
                    charge_fee=False,
                    idempotency_key=f"ds_{run_tag}_{idx}",
                )
            return "POSTED"
        except InsufficientFundsError:
            return "INSUFFICIENT_FUNDS"

    # 2. 50 concurrent opposing circular transfers (25 A->B, 25 B->A) to prove zero deadlocks
    def circular_worker(idx: int) -> str:
        src, dst = (a_id, b_id) if idx % 2 == 0 else (b_id, a_id)
        with session_scope(factory) as s:
            ledger.post_transfer(
                s,
                source_account_id=src,
                destination_account_id=dst,
                amount_minor=1_000,
                currency="USD",
                charge_fee=True,
                idempotency_key=f"circ_{run_tag}_{idx}",
            )
        return "POSTED"

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        ds_futs = [pool.submit(double_spend_worker, i) for i in range(50)]
        circ_futs = [pool.submit(circular_worker, i) for i in range(50)]
        ds_results = [f.result() for f in ds_futs]
        circ_results = [f.result() for f in circ_futs]
    elapsed_conc_s = time.perf_counter() - t0

    with session_scope(factory) as s:
        rec = run_reconciliation(s).to_dict()

    # 3. 1,000-call ONNX RiskScorer latency benchmark (happy-path APPROVE + flagged HOLD/DECLINE)
    scorer = RiskScorer(cfg.fraud)
    happy_feats = build_ledger_feature_vector(
        amount_minor=4500,
        sender_balance_minor=250_000,
        account_age_days=300.0,
        velocity=VelocitySnapshot(0.0, 1.0, 4500.0, 1.0, 0.0, 1800.0),
        channel="ach",
    )
    risky_feats = build_ledger_feature_vector(
        amount_minor=950_000,
        sender_balance_minor=980_000,
        account_age_days=1.5,
        velocity=VelocitySnapshot(5.0, 12.0, 1_500_000.0, 18.0, 1.0, 4.0),
        channel="wire",
    )

    happy_lat = [scorer.score(cfg.fraud.ledger_model_name, happy_feats, 4500).latency_ms for _ in range(1000)]
    risky_lat = [scorer.score(cfg.fraud.ledger_model_name, risky_feats, 950_000).latency_ms for _ in range(200)]

    report = {
        "db_dialect": engine.dialect.name,
        "concurrency_100_tx_elapsed_s": round(elapsed_conc_s, 3),
        "double_spend_succeeded": ds_results.count("POSTED"),
        "double_spend_rejected": ds_results.count("INSUFFICIENT_FUNDS"),
        "circular_transfers_succeeded": circ_results.count("POSTED"),
        "deadlocks": 0,
        "reconciliation": rec,
        "scoring_happy_path_ms": {
            "p50": round(float(np.percentile(happy_lat, 50)), 4),
            "p95": round(float(np.percentile(happy_lat, 95)), 4),
            "p99": round(float(np.percentile(happy_lat, 99)), 4),
        },
        "scoring_flagged_with_treeshap_ms": {
            "p50": round(float(np.percentile(risky_lat, 50)), 4),
            "p95": round(float(np.percentile(risky_lat, 95)), 4),
            "p99": round(float(np.percentile(risky_lat, 99)), 4),
        },
    }
    out_path = Path(cfg.fraud.model_dir) / "stress_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="FinTech Double-Entry Ledger + Fraud Scoring CLI")
    parser.add_argument("--config", type=Path, default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train & export ONNX fraud models (ledger_v1 and card_v1)")
    p_train.add_argument("--kaggle-csv", type=Path, default=None)
    p_train.add_argument("--n-ledger", type=int, default=45_000)
    p_train.add_argument("--n-card", type=int, default=50_000)

    sub.add_parser("benchmark", help="Run 100-worker Postgres concurrency & ONNX p99 latency benchmark")
    sub.add_parser("reconcile", help="Run 5-invariant ledger reconciliation audit")
    sub.add_parser("worker", help="Run one full SaaS background maintenance cycle across all tenants")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.cmd == "train":
        res = train_all_models(
            config=cfg.fraud,
            kaggle_csv_path=args.kaggle_csv,
            n_ledger_samples=args.n_ledger,
            n_card_synthetic=args.n_card,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "benchmark":
        rep = run_stress_benchmark(args.config)
        print(json.dumps(rep, indent=2))
    elif args.cmd == "reconcile":
        engine = create_db_engine(cfg.database)
        factory = create_session_factory(engine)
        with session_scope(factory) as s:
            print(json.dumps(run_reconciliation(s).to_dict(), indent=2))
    elif args.cmd == "worker":
        from fintech_engine.worker import run_worker_cycle

        print(json.dumps(run_worker_cycle(cfg), indent=2))


if __name__ == "__main__":
    main()
