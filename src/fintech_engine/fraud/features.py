"""Cleanly separated feature schemas & realistic overlapping datasets for `ledger_v1` and `card_v1`."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fintech_engine.fraud.velocity import VelocitySnapshot

# Profile B: Genuine entity-level + fan-in graph transfer features powering POST /v1/transfers
LEDGER_FEATURES: list[str] = [
    "amount_log",
    "balance_drain_ratio",
    "account_age_days",
    "hour_sin",
    "hour_cos",
    "tx_count_1m",
    "tx_count_1h",
    "tx_amount_sum_1h_log",
    "amt_to_avg_ratio",
    "is_new_counterparty",
    "seconds_since_last_tx",
    "is_round_amount",
    "channel_risk_code",
    "dest_unique_senders_1h",
]

# Profile A: Exact Kaggle Credit Card Fraud feature schema powering POST /v1/score/card
CARD_FEATURES: list[str] = [
    "hour_sin",
    "hour_cos",
    "amount_log",
    *[f"V{i}" for i in range(1, 29)],
]

CHANNEL_RISK_MAP: dict[str, float] = {
    "ach": 0.0,
    "internal": 0.2,
    "card_present": 0.3,
    "web": 0.6,
    "mobile_api": 0.7,
    "wire": 1.0,
}


def build_ledger_feature_vector(
    amount_minor: int,
    sender_balance_minor: int,
    account_age_days: float,
    velocity: VelocitySnapshot,
    channel: str = "web",
    timestamp: datetime | None = None,
) -> dict[str, float]:
    """Build live feature dict for `ledger_v1`, adjusting balance for concurrent in-flight reservations."""
    ts = timestamp or datetime.now(UTC)
    hour = ts.hour + ts.minute / 60.0
    angle = 2.0 * math.pi * hour / 24.0

    # Deduct active in-flight reservations so simultaneous bursts cannot disguise balance draining
    effective_bal_minor = max(sender_balance_minor - velocity.in_flight_amount_minor, 1)
    amount_major = max(amount_minor, 1) / 100.0
    bal_major = effective_bal_minor / 100.0
    drain_ratio = min(1.0, amount_major / max(bal_major, 1e-2))
    is_round = 1.0 if (amount_minor % 10_000 == 0 and amount_minor >= 50_000) else 0.0

    return {
        "amount_log": float(math.log1p(amount_major)),
        "balance_drain_ratio": float(drain_ratio),
        "account_age_days": float(max(0.0, account_age_days)),
        "hour_sin": float(math.sin(angle)),
        "hour_cos": float(math.cos(angle)),
        "tx_count_1m": float(velocity.tx_count_1m),
        "tx_count_1h": float(velocity.tx_count_1h),
        "tx_amount_sum_1h_log": float(math.log1p(max(velocity.tx_amount_sum_1h, 0.0) / 100.0)),
        "amt_to_avg_ratio": float(min(velocity.amt_to_avg_ratio, 50.0)),
        "is_new_counterparty": float(velocity.is_new_counterparty),
        "seconds_since_last_tx": float(velocity.seconds_since_last_tx),
        "is_round_amount": float(is_round),
        "channel_risk_code": float(CHANNEL_RISK_MAP.get(channel.lower(), 0.5)),
        "dest_unique_senders_1h": float(velocity.dest_unique_senders_1h),
    }


def build_card_feature_vector(time_seconds: float, amount: float, v_features: dict[str, float]) -> dict[str, float]:
    hour = (float(time_seconds) / 3600.0) % 24.0
    angle = 2.0 * math.pi * hour / 24.0
    feats = {
        "hour_sin": float(math.sin(angle)),
        "hour_cos": float(math.cos(angle)),
        "amount_log": float(math.log1p(max(float(amount), 0.0))),
    }
    for i in range(1, 29):
        feats[f"V{i}"] = float(v_features.get(f"V{i}", 0.0))
    return feats


def generate_synthetic_ledger_dataset(
    n_samples: int = 45_000,
    fraud_rate: float = 0.008,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic, non-trivial entity-transfer fraud dataset with genuine class overlap.

    Includes heavy-tailed legitimate purchases (rent, payroll, busy merchants), subtle low-and-slow
    fraudsters, ATO balance drains, rapid velocity bursts, and mule-ring fan-in collectors so test
    PR-AUC reflects realistic fintech difficulty (~0.85-0.94 rather than trivial 0.9999).
    """
    rng = np.random.default_rng(seed)
    timestamps = np.sort(rng.uniform(0.0, 30.0 * 86_400.0, size=n_samples))
    hours = (timestamps / 3600.0) % 24.0
    angles = 2.0 * np.pi * hours / 24.0

    # Baseline legitimate transfers (with heavy tails!)
    amount_major = np.exp(rng.normal(4.1, 1.35, size=n_samples))
    balance_major = amount_major * rng.uniform(1.15, 25.0, size=n_samples) + rng.uniform(50.0, 4000.0, size=n_samples)
    account_age_days = rng.exponential(200.0, size=n_samples) + 1.0
    tx_count_1m = rng.poisson(0.25, size=n_samples).astype(np.float64)
    tx_count_1h = tx_count_1m + rng.poisson(1.1, size=n_samples)
    tx_sum_1h = tx_count_1h * np.exp(rng.normal(4.0, 1.0, size=n_samples))
    amt_to_avg = np.clip(rng.lognormal(0.0, 0.65, size=n_samples), 0.1, 35.0)
    is_new_cp = rng.binomial(1, 0.24, size=n_samples).astype(np.float64)
    secs_since_last = np.clip(rng.exponential(900.0, size=n_samples), 5.0, 3600.0)
    channel_code = rng.choice([0.0, 0.2, 0.3, 0.6, 0.7, 1.0], size=n_samples, p=[0.2, 0.18, 0.18, 0.2, 0.16, 0.08])
    dest_unique_senders_1h = rng.poisson(0.4, size=n_samples).astype(np.float64)

    # Hard legitimate lookalikes (big merchants with high fan-in, rent wires, busy API clients)
    hard_legit_n = int(0.025 * n_samples)
    hard_legit = rng.choice(n_samples, size=hard_legit_n, replace=False)
    amount_major[hard_legit] *= rng.uniform(2.0, 5.0, size=hard_legit_n)
    balance_major[hard_legit] = amount_major[hard_legit] / rng.uniform(0.45, 0.92, size=hard_legit_n)
    is_new_cp[hard_legit] = rng.binomial(1, 0.65, size=hard_legit_n).astype(np.float64)
    dest_unique_senders_1h[hard_legit[: hard_legit_n // 3]] += rng.poisson(2.5, size=hard_legit_n // 3)

    # Inject 3 realistic fraud archetypes + subtle stealth fraud (genuine overlap!)
    n_fraud = max(60, int(n_samples * fraud_rate))
    fraud_idx = rng.choice(n_samples, size=n_fraud, replace=False)
    labels = np.zeros(n_samples, dtype=np.int32)
    labels[fraud_idx] = 1

    p1 = int(0.45 * n_fraud)
    p2 = int(0.75 * n_fraud)
    p3 = int(0.92 * n_fraud)
    ato_idx = fraud_idx[:p1]
    vel_idx = fraud_idx[p1:p2]
    mule_idx = fraud_idx[p2:p3]
    stealth_idx = fraud_idx[p3:]  # Low-and-slow stealth fraud creating realistic overlap

    # 1. ATO balance drain
    amount_major[ato_idx] = np.exp(rng.normal(6.3, 0.95, size=len(ato_idx)))
    balance_major[ato_idx] = amount_major[ato_idx] / rng.uniform(0.55, 0.99, size=len(ato_idx))
    is_new_cp[ato_idx] = rng.binomial(1, 0.85, size=len(ato_idx)).astype(np.float64)
    amt_to_avg[ato_idx] = np.clip(rng.lognormal(1.5, 0.7, size=len(ato_idx)), 1.0, 45.0)
    channel_code[ato_idx] = rng.choice([0.6, 0.7, 1.0], size=len(ato_idx), p=[0.2, 0.35, 0.45])
    account_age_days[ato_idx] = rng.exponential(60.0, size=len(ato_idx)) + 0.5

    # 2. Rapid velocity burst
    tx_count_1m[vel_idx] = rng.poisson(3.5, size=len(vel_idx)) + 1.0
    tx_count_1h[vel_idx] = tx_count_1m[vel_idx] + rng.poisson(6.0, size=len(vel_idx))
    secs_since_last[vel_idx] = rng.uniform(1.0, 35.0, size=len(vel_idx))
    is_new_cp[vel_idx] = rng.binomial(1, 0.75, size=len(vel_idx)).astype(np.float64)
    tx_sum_1h[vel_idx] = tx_count_1h[vel_idx] * np.exp(rng.normal(4.8, 0.9, size=len(vel_idx)))

    # 3. Mule-ring collector (high destination fan-in + new counterparty)
    dest_unique_senders_1h[mule_idx] = rng.poisson(4.5, size=len(mule_idx)) + 2.0
    is_new_cp[mule_idx] = 1.0
    amount_major[mule_idx] = np.exp(rng.normal(5.6, 0.7, size=len(mule_idx)))

    # 4. Stealth fraud (moderately elevated drain & ratio, overlaps with legitimate transfers)
    balance_major[stealth_idx] = amount_major[stealth_idx] / rng.uniform(0.35, 0.75, size=len(stealth_idx))
    is_new_cp[stealth_idx] = rng.binomial(1, 0.7, size=len(stealth_idx)).astype(np.float64)
    amt_to_avg[stealth_idx] *= rng.uniform(1.5, 3.0, size=len(stealth_idx))

    amount_minor = np.maximum(100, np.round(amount_major * 100.0).astype(np.int64))
    drain_ratio = np.clip(amount_major / np.maximum(balance_major, 1.0), 0.0, 1.0)
    is_round = ((amount_minor % 10_000 == 0) & (amount_minor >= 50_000)).astype(np.float64)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "amount_minor": amount_minor,
            "amount_log": np.log1p(amount_minor / 100.0),
            "balance_drain_ratio": drain_ratio,
            "account_age_days": account_age_days,
            "hour_sin": np.sin(angles),
            "hour_cos": np.cos(angles),
            "tx_count_1m": tx_count_1m,
            "tx_count_1h": tx_count_1h,
            "tx_amount_sum_1h_log": np.log1p(np.maximum(tx_sum_1h, 0.0)),
            "amt_to_avg_ratio": amt_to_avg,
            "is_new_counterparty": is_new_cp,
            "seconds_since_last_tx": secs_since_last,
            "is_round_amount": is_round,
            "channel_risk_code": channel_code,
            "dest_unique_senders_1h": dest_unique_senders_1h,
            "label": labels,
        }
    )
    return df.sort_values("timestamp").reset_index(drop=True)


def load_or_generate_card_dataset(
    csv_path: str | Path | None = None,
    n_synthetic: int = 50_000,
    seed: int = 101,
) -> tuple[pd.DataFrame, str]:
    if csv_path is not None and Path(csv_path).exists():
        raw = pd.read_csv(csv_path)
        raw = raw.sort_values("Time").reset_index(drop=True)
        hours = (raw["Time"].to_numpy(dtype=np.float64) / 3600.0) % 24.0
        angles = 2.0 * np.pi * hours / 24.0
        out = pd.DataFrame(
            {
                "timestamp": raw["Time"].to_numpy(dtype=np.float64),
                "amount_minor": np.maximum(1, np.round(raw["Amount"].to_numpy(dtype=np.float64) * 100.0).astype(np.int64)),
                "hour_sin": np.sin(angles),
                "hour_cos": np.cos(angles),
                "amount_log": np.log1p(np.maximum(raw["Amount"].to_numpy(dtype=np.float64), 0.0)),
            }
        )
        for i in range(1, 29):
            out[f"V{i}"] = raw[f"V{i}"].to_numpy(dtype=np.float64)
        out["label"] = raw["Class"].to_numpy(dtype=np.int32)
        return out, f"kaggle:{csv_path}"

    rng = np.random.default_rng(seed)
    timestamps = np.sort(rng.uniform(0.0, 172_800.0, size=n_synthetic))
    hours = (timestamps / 3600.0) % 24.0
    angles = 2.0 * np.pi * hours / 24.0
    amount_major = np.exp(rng.normal(3.1, 1.35, size=n_synthetic))

    v_mat = rng.normal(0.0, 1.0, size=(n_synthetic, 28))
    n_fraud = max(30, int(round(n_synthetic * 0.00172)))
    fraud_idx = rng.choice(n_synthetic, size=n_fraud, replace=False)
    labels = np.zeros(n_synthetic, dtype=np.int32)
    labels[fraud_idx] = 1

    v_mat[fraud_idx, 3] += rng.normal(2.8, 1.3, size=n_fraud)
    v_mat[fraud_idx, 9] -= rng.normal(3.1, 1.5, size=n_fraud)
    v_mat[fraud_idx, 11] -= rng.normal(3.4, 1.6, size=n_fraud)
    v_mat[fraud_idx, 13] -= rng.normal(3.8, 1.7, size=n_fraud)
    v_mat[fraud_idx, 16] -= rng.normal(3.2, 1.8, size=n_fraud)
    amount_major[fraud_idx] = np.exp(rng.normal(4.3, 1.5, size=n_fraud))

    amount_minor = np.maximum(1, np.round(amount_major * 100.0).astype(np.int64))
    data = {
        "timestamp": timestamps,
        "amount_minor": amount_minor,
        "hour_sin": np.sin(angles),
        "hour_cos": np.cos(angles),
        "amount_log": np.log1p(amount_minor / 100.0),
    }
    for i in range(1, 29):
        data[f"V{i}"] = v_mat[:, i - 1]
    data["label"] = labels
    return pd.DataFrame(data), "synthetic_kaggle_mirror"
