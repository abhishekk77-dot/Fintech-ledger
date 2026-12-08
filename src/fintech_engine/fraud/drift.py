"""Population Stability Index (PSI) feature & score drift monitor for production fraud models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_reference_bins(
    df: pd.DataFrame,
    columns: list[str],
    n_bins: int = 10,
) -> dict[str, dict[str, list[float]]]:
    """Build quantile bin edges & expected proportions on the training distribution."""
    ref: dict[str, dict[str, list[float]]] = {}
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)

    for col in columns:
        vals = df[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        edges = np.unique(np.quantile(vals, quantiles))
        if len(edges) < 2:
            edges = np.array([vals[0] - 1.0, vals[0] + 1.0], dtype=np.float64)
        edges[0] = -np.inf
        edges[-1] = np.inf
        counts, _ = np.histogram(vals, bins=edges)
        props = (counts / max(len(vals), 1)).tolist()
        ref[col] = {
            "edges": [float(e) if np.isfinite(e) else ("-inf" if e < 0 else "inf") for e in edges],  # type: ignore[misc]
            "expected_props": [float(p) for p in props],
        }
    return ref


def _parse_edges(raw_edges: list[Any]) -> np.ndarray:
    parsed = []
    for e in raw_edges:
        if e == "-inf":
            parsed.append(-np.inf)
        elif e == "inf":
            parsed.append(np.inf)
        else:
            parsed.append(float(e))
    return np.asarray(parsed, dtype=np.float64)


def compute_psi(expected_props: np.ndarray, actual_props: np.ndarray, eps: float = 1e-4) -> float:
    """Compute Population Stability Index: sum((a - e) * ln(a / e))."""
    e = np.clip(expected_props, eps, None)
    a = np.clip(actual_props, eps, None)
    e = e / np.sum(e)
    a = a / np.sum(a)
    return float(np.sum((a - e) * np.log(a / e)))


def evaluate_drift_report(
    reference_bins: dict[str, dict[str, Any]],
    live_records: list[dict[str, float]],
) -> dict[str, Any]:
    """Compare live traffic features against training reference bins and classify PSI drift severity."""
    if not live_records:
        return {"n_live_samples": 0, "status": "INSUFFICIENT_DATA", "max_psi": 0.0, "feature_psi": {}}

    feature_psi: dict[str, float] = {}
    for col, spec in reference_bins.items():
        vals = np.array([float(r.get(col, 0.0)) for r in live_records], dtype=np.float64)
        edges = _parse_edges(spec["edges"])
        expected = np.asarray(spec["expected_props"], dtype=np.float64)
        counts, _ = np.histogram(vals, bins=edges)
        actual = counts / max(len(vals), 1)
        feature_psi[col] = round(compute_psi(expected, actual), 5)

    max_psi = max(feature_psi.values()) if feature_psi else 0.0
    if max_psi >= 0.25:
        status = "DRIFT_ALERT"
    elif max_psi >= 0.10:
        status = "MODERATE_DRIFT"
    else:
        status = "STABLE"

    top_drifted = sorted(feature_psi.items(), key=lambda kv: kv[1], reverse=True)[:5]
    return {
        "n_live_samples": len(live_records),
        "status": status,
        "max_psi": round(max_psi, 5),
        "top_drifted_features": [{"feature": k, "psi": v} for k, v in top_drifted],
        "feature_psi": feature_psi,
    }
