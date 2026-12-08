"""Sub-5ms ONNX Runtime Fraud Scorer with lazy C++ TreeSHAP (only on HOLD/DECLINE) & circuit breaker."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import onnxruntime as ort

from fintech_engine.config import FraudConfig

logger = logging.getLogger(__name__)


class ModelIntegrityError(RuntimeError):
    """Raised when an ONNX or LightGBM artifact fails SHA-256 integrity verification."""


def _verify_file_sha256(path: Path, expected_hex: str | None) -> None:
    if not path.exists():
        raise ModelIntegrityError(f"Model artifact missing: {path}")
    if expected_hex:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if not hmac.compare_digest(actual, expected_hex):
            raise ModelIntegrityError(
                f"SHA-256 integrity mismatch for {path.name}: expected {expected_hex[:12]}..., got {actual[:12]}..."
            )


@dataclass
class RiskDecision:
    model_profile: str
    model_version: str
    threshold_version: str
    risk_score: float
    shadow_score: float | None
    decision: str  # APPROVE | HOLD | DECLINE | FAIL_SAFE_HOLD | FAIL_SAFE_APPROVE
    latency_ms: float
    t_low: float
    t_high: float
    features: dict[str, float]
    reason_codes: list[dict[str, Any]] = field(default_factory=list)


class LoadedModelProfile:
    """In-memory ONNX Runtime session + Platt calibrator + lazy LightGBM Booster for TreeSHAP."""

    def __init__(self, meta_path: Path) -> None:
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.profile_name: str = self.meta["profile_name"]
        self.model_version: str = self.meta["model_version"]
        self.threshold_version: str = self.meta["threshold_version"]
        self.feature_columns: list[str] = list(self.meta["feature_columns"])
        self.platt_coef: float = float(self.meta["platt_coef"])
        self.platt_intercept: float = float(self.meta["platt_intercept"])
        self.t_low: float = float(self.meta["t_low"])
        self.t_high: float = float(self.meta["t_high"])

        onnx_path = meta_path.parent / f"{self.profile_name}.onnx"
        booster_path = meta_path.parent / f"{self.profile_name}.lgbm.txt"
        shadow_path = meta_path.parent / f"{self.profile_name}.shadow.txt"

        # Verify cryptographic SHA-256 checksums BEFORE loading (zero pickle / tamper defense)
        _verify_file_sha256(onnx_path, self.meta.get("onnx_sha256"))
        _verify_file_sha256(booster_path, self.meta.get("booster_sha256"))
        if shadow_path.exists():
            _verify_file_sha256(shadow_path, self.meta.get("shadow_sha256"))

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

        # Load native LightGBM text Boosters (safe, zero-pickle C++ TreeSHAP & shadow scoring)
        self.booster = lgb.Booster(model_file=str(booster_path))
        self.shadow_booster = lgb.Booster(model_file=str(shadow_path)) if shadow_path.exists() else None

    def _vectorize(self, features: dict[str, float]) -> np.ndarray:
        return np.array(
            [[float(features.get(col, 0.0)) for col in self.feature_columns]], dtype=np.float32
        )

    def predict_calibrated_prob(self, x: np.ndarray) -> float:
        """Sub-millisecond ONNX inference + Platt calibration."""
        outputs = self.session.run(None, {self.input_name: x})
        # LightGBM ONNX outputs raw margin or class probabilities depending on converter zipmap
        probs_out = outputs[1] if len(outputs) > 1 else outputs[0]
        if isinstance(probs_out, list) and len(probs_out) > 0 and isinstance(probs_out[0], dict):
            p_raw = float(probs_out[0].get(1, 0.5))
        else:
            arr = np.asarray(probs_out, dtype=np.float64).ravel()
            p_raw = float(arr[1] if len(arr) >= 2 else arr[0])
        # Convert LightGBM probability back to raw log-odds and apply Platt scaling
        p_clipped = min(max(p_raw, 1e-7), 1.0 - 1e-7)
        raw_margin = math.log(p_clipped / (1.0 - p_clipped))
        cal_logit = self.platt_coef * raw_margin + self.platt_intercept
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, cal_logit))))

    def predict_shadow_prob(self, x: np.ndarray) -> float | None:
        if self.shadow_booster is None:
            return None
        margin = float(self.shadow_booster.predict(x, raw_score=True)[0])
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, margin))))

    def compute_top_reason_codes(self, x: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
        """Native C++ TreeSHAP (`pred_contrib=True`) — called ONLY when decision is HOLD or DECLINE."""
        contribs = np.asarray(self.booster.predict(x, pred_contrib=True)[0], dtype=np.float64)
        feat_contribs = contribs[:-1]
        order = np.argsort(np.abs(feat_contribs))[::-1][:top_k]
        return [
            {
                "feature": self.feature_columns[i],
                "shap_contribution": round(float(feat_contribs[i]), 4),
                "feature_value": round(float(x[0, i]), 4),
                "direction": "increases_risk" if feat_contribs[i] > 0 else "reduces_risk",
            }
            for i in order
        ]


class RiskScorer:
    """Multi-profile sub-5ms risk scorer with lazy TreeSHAP and stateful CLOSED/OPEN/HALF_OPEN circuit breaker."""

    def __init__(
        self,
        config: FraudConfig | None = None,
        cb_failure_threshold: int = 3,
        cb_cooldown_seconds: float = 10.0,
    ) -> None:
        self.config = config or FraudConfig()
        self.profiles: dict[str, LoadedModelProfile] = {}
        self.cb_failure_threshold = cb_failure_threshold
        self.cb_cooldown_seconds = cb_cooldown_seconds
        self._cb_consecutive_failures = 0
        self._cb_open_until = 0.0
        self.reload()

    @property
    def circuit_breaker_state(self) -> str:
        now = time.monotonic()
        if self._cb_open_until > now:
            return "OPEN"
        if self._cb_consecutive_failures >= self.cb_failure_threshold:
            return "HALF_OPEN"
        return "CLOSED"

    def _record_cb_failure(self) -> None:
        self._cb_consecutive_failures += 1
        if self._cb_consecutive_failures >= self.cb_failure_threshold:
            self._cb_open_until = time.monotonic() + self.cb_cooldown_seconds

    def _record_cb_success(self) -> None:
        self._cb_consecutive_failures = 0
        self._cb_open_until = 0.0

    def reset_circuit_breaker(self) -> None:
        self._record_cb_success()

    def reload(self) -> None:
        model_dir = Path(self.config.model_dir)
        self.profiles.clear()
        if not model_dir.exists():
            return
        for meta_file in sorted(model_dir.glob("*.meta.json")):
            try:
                prof = LoadedModelProfile(meta_file)
                self.profiles[prof.profile_name] = prof
                logger.info("Loaded fraud model profile '%s' (%s)", prof.profile_name, prof.model_version)
            except Exception as exc:
                logger.warning("Failed to load model profile %s: %s", meta_file, exc)

    def _fail_safe(
        self,
        profile_name: str,
        amount_minor: int,
        features: dict[str, float],
        latency_ms: float,
        reason: str,
    ) -> RiskDecision:
        decision = (
            "FAIL_SAFE_HOLD"
            if amount_minor >= self.config.fail_safe_hold_threshold_minor
            else "FAIL_SAFE_APPROVE"
        )
        return RiskDecision(
            model_profile=profile_name,
            model_version="circuit_breaker_fallback",
            threshold_version="fail_safe",
            risk_score=0.5,
            shadow_score=None,
            decision=decision,
            latency_ms=latency_ms,
            t_low=self.config.t_low,
            t_high=self.config.t_high,
            features=features,
            reason_codes=[{"feature": "circuit_breaker", "reason": reason}],
        )

    def score_for_replay(self, profile_name: str, features: dict[str, float]) -> float | None:
        """Record a model probability for transactions that a mutable rule intercepted."""
        profile = self.profiles.get(profile_name)
        if profile is None or self.circuit_breaker_state == "OPEN":
            return None
        try:
            score = profile.predict_calibrated_prob(profile._vectorize(features))
        except Exception:
            logger.exception("Replay scoring failed for profile %s", profile_name)
            return None
        return score if math.isfinite(score) else None

    def score(
        self,
        profile_name: str,
        features: dict[str, float],
        amount_minor: int = 0,
        force_explain: bool = False,
        include_shadow: bool = False,
        simulate_latency_ms: float = 0.0,
        t_low_override: float | None = None,
        t_high_override: float | None = None,
    ) -> RiskDecision:
        """Score a transaction in <5ms; fail fast (<0.05ms) when circuit breaker is OPEN."""
        t0 = time.perf_counter()

        # Stateful circuit breaker: fail fast immediately when OPEN (avoid stalling checkout!)
        if self.circuit_breaker_state == "OPEN":
            return self._fail_safe(
                profile_name,
                amount_minor,
                features,
                (time.perf_counter() - t0) * 1000.0,
                "Circuit breaker OPEN (failing fast without calling scorer)",
            )

        if simulate_latency_ms > 0:
            time.sleep(simulate_latency_ms / 1000.0)

        elapsed_pre = (time.perf_counter() - t0) * 1000.0
        if elapsed_pre > self.config.scoring_timeout_ms:
            self._record_cb_failure()
            return self._fail_safe(
                profile_name,
                amount_minor,
                features,
                elapsed_pre,
                f"Scoring timeout exceeded ({elapsed_pre:.1f}ms > {self.config.scoring_timeout_ms}ms)",
            )

        prof = self.profiles.get(profile_name)
        if prof is None:
            self._record_cb_failure()
            return self._fail_safe(
                profile_name,
                amount_minor,
                features,
                (time.perf_counter() - t0) * 1000.0,
                f"Model profile '{profile_name}' not loaded",
            )

        try:
            x = prof._vectorize(features)
            prob = prof.predict_calibrated_prob(x)
            shadow_prob = prof.predict_shadow_prob(x) if include_shadow else None

            active_t_low = float(t_low_override) if t_low_override is not None else prof.t_low
            active_t_high = float(t_high_override) if t_high_override is not None else prof.t_high

            if prob >= active_t_high:
                decision = "DECLINE"
            elif prob >= active_t_low:
                decision = "HOLD"
            else:
                decision = "APPROVE"

            # Skip TreeSHAP on happy-path APPROVE to keep checkout p99 < 1ms
            reason_codes: list[dict[str, Any]] = []
            if decision in ("HOLD", "DECLINE") or force_explain:
                reason_codes = prof.compute_top_reason_codes(x, top_k=3)

            latency_ms = (time.perf_counter() - t0) * 1000.0
            if latency_ms > self.config.scoring_timeout_ms:
                self._record_cb_failure()
                return self._fail_safe(
                    profile_name,
                    amount_minor,
                    features,
                    latency_ms,
                    f"Post-inference latency exceeded budget ({latency_ms:.1f}ms)",
                )

            self._record_cb_success()
            return RiskDecision(
                model_profile=prof.profile_name,
                model_version=prof.model_version,
                threshold_version=prof.threshold_version,
                risk_score=float(prob),
                shadow_score=shadow_prob,
                decision=decision,
                latency_ms=latency_ms,
                t_low=active_t_low,
                t_high=active_t_high,
                features=features,
                reason_codes=reason_codes,
            )
        except Exception as exc:
            logger.exception("RiskScorer error on profile %s", profile_name)
            self._record_cb_failure()
            return self._fail_safe(
                profile_name,
                amount_minor,
                features,
                (time.perf_counter() - t0) * 1000.0,
                f"Exception during scoring: {exc}",
            )
