"""Chronological fraud training, Platt calibration, dollar-weighted metrics, cost thresholds & ONNX export."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import onnxmltools
import pandas as pd
from lightgbm import LGBMClassifier
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from fintech_engine.config import FraudConfig
from fintech_engine.fraud.drift import compute_reference_bins
from fintech_engine.fraud.features import (
    CARD_FEATURES,
    LEDGER_FEATURES,
    generate_synthetic_ledger_dataset,
    load_or_generate_card_dataset,
)

logger = logging.getLogger(__name__)


def recall_at_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute (recall, threshold) at a strict False Positive Rate ceiling (optionally dollar-weighted)."""
    neg_scores = y_prob[y_true == 0]
    if len(neg_scores) == 0:
        return 0.0, 1.0
    thr = float(np.quantile(neg_scores, 1.0 - max_fpr))
    preds = y_prob >= thr
    pos_mask = y_true == 1
    if not np.any(pos_mask):
        return 0.0, thr
    if sample_weight is None:
        rec = float(np.mean(preds[pos_mask]))
    else:
        w = sample_weight[pos_mask].astype(np.float64)
        rec = float(np.sum(w[preds[pos_mask]]) / max(np.sum(w), 1e-9))
    return rec, thr


def optimize_cost_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts_minor: np.ndarray,
    fp_friction_minor: int = 1500,
) -> dict[str, float]:
    """Select cost-optimal decline threshold `t_high` and review-hold threshold `t_low`."""
    grid = np.linspace(0.05, 0.95, 91)
    best_cost = float("inf")
    best_t_high = 0.70

    for thr in grid:
        declined = y_prob >= thr
        fn_cost = float(np.sum(amounts_minor[(y_true == 1) & (~declined)]))
        fp_cost = float(np.sum((y_true == 0) & declined) * fp_friction_minor)
        total_cost = fn_cost + fp_cost
        if total_cost < best_cost:
            best_cost = total_cost
            best_t_high = float(thr)

    # Guarantee strictly ordered review band: 0 < t_low < t_high
    best_t_low = float(np.clip(best_t_high * 0.40, 0.01, max(0.01, best_t_high - 0.02)))
    if best_t_low >= best_t_high:
        best_t_low = round(best_t_high * 0.5, 4)
    return {
        "t_low": round(best_t_low, 4),
        "t_high": round(best_t_high, 4),
        "expected_cost_minor": best_cost,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _train_and_export_profile(
    df: pd.DataFrame,
    feature_cols: list[str],
    profile_name: str,
    source_tag: str,
    config: FraudConfig,
    output_dir: Path,
) -> dict[str, Any]:
    """Train LightGBM with strict chronological 70/15/15 split, Platt calibration, and ONNX export."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    i_train = int(0.70 * n)
    i_cal = int(0.85 * n)

    train_df = df.iloc[:i_train]
    cal_df = df.iloc[i_train:i_cal]
    test_df = df.iloc[i_cal:]

    # Strict temporal ordering assertion (prevents temporal leakage)
    assert train_df["timestamp"].max() <= cal_df["timestamp"].min()
    assert cal_df["timestamp"].max() <= test_df["timestamp"].min()

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_df["label"].to_numpy(dtype=np.int32)
    X_cal = cal_df[feature_cols].to_numpy(dtype=np.float32)
    y_cal = cal_df["label"].to_numpy(dtype=np.int32)
    amt_cal = cal_df["amount_minor"].to_numpy(dtype=np.int64)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=np.int32)
    amt_test = test_df["amount_minor"].to_numpy(dtype=np.int64)

    n_pos = max(1, int(np.sum(y_train == 1)))
    n_neg = max(1, int(np.sum(y_train == 0)))
    # Moderate sqrt-dampened class weight preserves calibration while boosting rare-class recall
    scale_pos_weight = float(np.sqrt(n_neg / n_pos))

    params = dict(config.lgbm_params)
    params.setdefault("random_state", config.random_state)
    params.setdefault("verbose", -1)
    params["scale_pos_weight"] = scale_pos_weight

    clf = LGBMClassifier(**params)
    clf.fit(X_train, y_train)

    # Platt calibration on held-out chronological calibration slice (NO SMOTE!)
    cal_raw_margins = clf.predict(X_cal, raw_score=True).reshape(-1, 1)
    platt = LogisticRegression(C=1.0, solver="lbfgs")
    platt.fit(cal_raw_margins, y_cal)

    cal_probs = platt.predict_proba(cal_raw_margins)[:, 1]
    thresholds = optimize_cost_thresholds(
        y_true=y_cal,
        y_prob=cal_probs,
        amounts_minor=amt_cal,
        fp_friction_minor=config.false_positive_friction_minor,
    )

    # Evaluate on strictly future test slice
    test_raw_margins = clf.predict(X_test, raw_score=True).reshape(-1, 1)
    test_probs = platt.predict_proba(test_raw_margins)[:, 1]

    rec_01, _ = recall_at_fpr(y_test, test_probs, max_fpr=0.001)
    rec_1, _ = recall_at_fpr(y_test, test_probs, max_fpr=0.01)
    val_rec_01, _ = recall_at_fpr(y_test, test_probs, max_fpr=0.001, sample_weight=amt_test)
    val_rec_1, _ = recall_at_fpr(y_test, test_probs, max_fpr=0.01, sample_weight=amt_test)

    # Also train a lightweight challenger shadow model (fewer leaves, stronger L2) for champion/challenger logging
    shadow_params = {**params, "n_estimators": 100, "num_leaves": 15, "reg_lambda": 5.0, "random_state": config.random_state + 7}
    shadow_clf = LGBMClassifier(**shadow_params)
    shadow_clf.fit(X_train, y_train)

    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / f"{profile_name}.onnx"
    booster_path = output_dir / f"{profile_name}.lgbm.txt"
    shadow_path = output_dir / f"{profile_name}.shadow.txt"
    meta_path = output_dir / f"{profile_name}.meta.json"

    # Export champion LightGBM to ONNX Runtime for sub-millisecond production scoring
    initial_type = [("float_input", FloatTensorType([None, len(feature_cols)]))]
    onnx_model = onnxmltools.convert_lightgbm(
        clf.booster_,
        initial_types=initial_type,
        target_opset=12,
    )
    onnx_path.write_bytes(onnx_model.SerializeToString())

    # Save Boosters in safe native LightGBM text format (ZERO pickle / ZERO joblib deserialization RCE!)
    clf.booster_.save_model(str(booster_path))
    shadow_clf.booster_.save_model(str(shadow_path))

    # Save PSI reference distribution bins on training slice for live drift monitoring
    ref_bins = compute_reference_bins(train_df, feature_cols, n_bins=10)

    metrics = {
        "profile_name": profile_name,
        "model_version": f"{profile_name}_lgbm_onnx",
        "threshold_version": f"cost_opt_fp{config.false_positive_friction_minor}",
        "data_source": source_tag,
        "feature_columns": feature_cols,
        "n_total": int(n),
        "n_train": int(len(train_df)),
        "n_cal": int(len(cal_df)),
        "n_test": int(len(test_df)),
        "test_fraud_rate": float(np.mean(y_test)),
        "platt_coef": float(platt.coef_[0, 0]),
        "platt_intercept": float(platt.intercept_[0]),
        "t_low": thresholds["t_low"],
        "t_high": thresholds["t_high"],
        "test_pr_auc": float(average_precision_score(y_test, test_probs)),
        "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
        "test_brier": float(brier_score_loss(y_test, test_probs)),
        "recall_at_0_1pct_fpr": rec_01,
        "recall_at_1pct_fpr": rec_1,
        "dollar_recall_at_0_1pct_fpr": val_rec_01,
        "dollar_recall_at_1pct_fpr": val_rec_1,
        "reference_bins": ref_bins,
        "onnx_path": str(onnx_path),
        "booster_path": str(booster_path),
        "shadow_path": str(shadow_path),
        "onnx_sha256": _sha256_file(onnx_path),
        "booster_sha256": _sha256_file(booster_path),
        "shadow_sha256": _sha256_file(shadow_path),
    }
    meta_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info(
        "Trained %s (%s): PR-AUC=%.4f, Recall@1%%FPR=%.3f, DollarRecall@1%%FPR=%.3f, t_low=%.2f, t_high=%.2f",
        profile_name,
        source_tag,
        metrics["test_pr_auc"],
        rec_1,
        val_rec_1,
        thresholds["t_low"],
        thresholds["t_high"],
    )
    return metrics


def train_all_models(
    config: FraudConfig | None = None,
    kaggle_csv_path: str | Path | None = None,
    n_ledger_samples: int = 45_000,
    n_card_synthetic: int = 50_000,
) -> dict[str, dict[str, Any]]:
    """Train and export both `ledger_v1` (live transfer hot path) and `card_v1` (Kaggle card benchmark)."""
    cfg = config or FraudConfig()
    out_dir = Path(cfg.model_dir)

    ledger_df = generate_synthetic_ledger_dataset(
        n_samples=n_ledger_samples, fraud_rate=0.008, seed=cfg.random_state
    )
    ledger_metrics = _train_and_export_profile(
        df=ledger_df,
        feature_cols=LEDGER_FEATURES,
        profile_name=cfg.ledger_model_name,
        source_tag="synthetic_entity_ledger_v1",
        config=cfg,
        output_dir=out_dir,
    )

    card_df, card_source = load_or_generate_card_dataset(
        csv_path=kaggle_csv_path, n_synthetic=n_card_synthetic, seed=cfg.random_state + 59
    )
    card_metrics = _train_and_export_profile(
        df=card_df,
        feature_cols=CARD_FEATURES,
        profile_name=cfg.card_model_name,
        source_tag=card_source,
        config=cfg,
        output_dir=out_dir,
    )
    return {cfg.ledger_model_name: ledger_metrics, cfg.card_model_name: card_metrics}
