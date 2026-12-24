"""
Lightweight Data Drift Monitoring using Population Stability Index (PSI).

Compares incoming uploaded CSV batch distributions against the original
training split baseline (artifacts/training_baseline.json).

PSI Thresholds (standard industry reference):
    - PSI < 0.10         : Low Drift
    - 0.10 <= PSI < 0.25 : Moderate Drift
    - PSI >= 0.25        : High Drift

Important distinction:
    Data drift measures whether INPUT feature distributions shifted.
    It does NOT prove model accuracy dropped (concept drift requires
    true future Churn labels to measure).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

try:
    from .data_utils import MODEL_FEATURES, clean_feature_types
except ImportError:
    from data_utils import MODEL_FEATURES, clean_feature_types

EPSILON = 1e-4

PRIORITY_DRIFT_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "OnlineSecurity",
    "TechSupport",
    "PaperlessBilling",
    "SeniorCitizen",
]


def _classify_psi(psi_value: float, low_max: float = 0.10, moderate_max: float = 0.25) -> str:
    if psi_value >= moderate_max:
        return "High Drift"
    if psi_value >= low_max:
        return "Moderate Drift"
    return "Low Drift"


def _compute_psi_from_proportions(expected_props: List[float], actual_props: List[float]) -> float:
    psi = 0.0
    for e_raw, a_raw in zip(expected_props, actual_props):
        e = max(float(e_raw), EPSILON)
        a = max(float(a_raw), EPSILON)
        psi += (a - e) * np.log(a / e)
    return float(max(0.0, psi))


def compute_batch_drift_report(
    batch_df: pd.DataFrame,
    baseline: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute per-feature PSI drift scores comparing an uploaded batch CSV
    against the saved X_train baseline distributions.
    """
    if not baseline or "features" not in baseline:
        raise ValueError("Training baseline artifact is missing. Run python src/advanced_ml.py first.")

    thresholds = baseline.get("psi_thresholds", {"low_max": 0.10, "moderate_max": 0.25})
    low_max = float(thresholds.get("low_max", 0.10))
    moderate_max = float(thresholds.get("moderate_max", 0.25))

    available_cols = [col for col in MODEL_FEATURES if col in batch_df.columns]
    cleaned = clean_feature_types(batch_df[available_cols].copy())
    total_rows = int(len(cleaned))
    if total_rows == 0:
        raise ValueError("Batch dataframe contains zero rows for drift comparison.")

    feature_reports: List[Dict[str, Any]] = []
    unseen_categories_total = 0

    for col in MODEL_FEATURES:
        base_feat = baseline["features"].get(col)
        if not base_feat or col not in cleaned.columns:
            continue

        if base_feat["type"] == "numeric":
            series = pd.to_numeric(cleaned[col], errors="coerce")
            missing_prop = float(series.isna().sum() / total_rows)
            valid = series.dropna()
            edges = base_feat["bin_edges"]
            labels = base_feat["bin_labels"]
            exp_props = list(base_feat["proportions"])

            act_counts = []
            for i in range(len(edges) - 1):
                lo, hi = edges[i], edges[i + 1]
                if i == 0:
                    mask = valid <= hi
                elif i == len(edges) - 2:
                    mask = valid > lo
                else:
                    mask = (valid > lo) & (valid <= hi)
                act_counts.append(int(mask.sum()))
            act_props = [float(c / total_rows) for c in act_counts]

            exp_with_miss = exp_props + [float(base_feat.get("missing_proportion", 0.0))]
            act_with_miss = act_props + [missing_prop]
            psi = _compute_psi_from_proportions(exp_with_miss, act_with_miss)

            batch_mean = round(float(valid.mean()), 2) if len(valid) else None
            batch_std = round(float(valid.std()), 2) if len(valid) > 1 else 0.0

            bins_comparison = [
                {
                    "label": lbl,
                    "train_pct": round(exp_props[i] * 100.0, 2),
                    "batch_pct": round(act_props[i] * 100.0, 2),
                }
                for i, lbl in enumerate(labels)
            ]
            if base_feat.get("missing_proportion", 0.0) > 0 or missing_prop > 0:
                bins_comparison.append(
                    {
                        "label": "Missing",
                        "train_pct": round(float(base_feat.get("missing_proportion", 0.0)) * 100.0, 2),
                        "batch_pct": round(missing_prop * 100.0, 2),
                    }
                )

            feature_reports.append(
                {
                    "feature": col,
                    "label": base_feat.get("label", col),
                    "type": "numeric",
                    "psi": round(psi, 4),
                    "status": _classify_psi(psi, low_max, moderate_max),
                    "train_summary": f"Mean {base_feat['mean']:.2f} (SD {base_feat['std']:.2f})",
                    "batch_summary": (
                        f"Mean {batch_mean:.2f} (SD {batch_std:.2f})"
                        if batch_mean is not None
                        else "All missing"
                    ),
                    "missing_pct": round(missing_prop * 100.0, 2),
                    "unseen_categories": [],
                    "is_priority": col in PRIORITY_DRIFT_FEATURES,
                    "distribution": bins_comparison,
                }
            )
        else:
            series = cleaned[col]
            missing_prop = float(series.isna().sum() / total_rows)
            known_cats = list(base_feat["categories"])
            exp_map = base_feat["proportions"]

            val_counts = series.dropna().astype(str).value_counts()
            act_map = {str(k): float(v / total_rows) for k, v in val_counts.items()}

            unseen = [k for k in act_map.keys() if k not in exp_map]
            unseen_categories_total += len(unseen)
            unseen_prop = float(sum(act_map[k] for k in unseen))

            exp_props = [float(exp_map[c]) for c in known_cats] + [0.0, float(base_feat.get("missing_proportion", 0.0))]
            act_props = [float(act_map.get(c, 0.0)) for c in known_cats] + [unseen_prop, missing_prop]
            psi = _compute_psi_from_proportions(exp_props, act_props)

            dist_items = [
                {
                    "label": c,
                    "train_pct": round(float(exp_map[c]) * 100.0, 2),
                    "batch_pct": round(float(act_map.get(c, 0.0)) * 100.0, 2),
                }
                for c in known_cats
            ]
            if unseen_prop > 0:
                dist_items.append(
                    {
                        "label": "Unseen Category",
                        "train_pct": 0.0,
                        "batch_pct": round(unseen_prop * 100.0, 2),
                    }
                )
            if base_feat.get("missing_proportion", 0.0) > 0 or missing_prop > 0:
                dist_items.append(
                    {
                        "label": "Missing",
                        "train_pct": round(float(base_feat.get("missing_proportion", 0.0)) * 100.0, 2),
                        "batch_pct": round(missing_prop * 100.0, 2),
                    }
                )

            top_train = max(exp_map.items(), key=lambda x: x[1])
            top_batch = max(act_map.items(), key=lambda x: x[1]) if act_map else ("Missing", 1.0)

            feature_reports.append(
                {
                    "feature": col,
                    "label": base_feat.get("label", col),
                    "type": "categorical",
                    "psi": round(psi, 4),
                    "status": _classify_psi(psi, low_max, moderate_max),
                    "train_summary": f"Top: {top_train[0]} ({top_train[1] * 100:.1f}%)",
                    "batch_summary": f"Top: {top_batch[0]} ({top_batch[1] * 100:.1f}%)",
                    "missing_pct": round(missing_prop * 100.0, 2),
                    "unseen_categories": unseen[:10],
                    "is_priority": col in PRIORITY_DRIFT_FEATURES,
                    "distribution": dist_items,
                }
            )

    # Sort descending by PSI so highest-drift features appear first
    feature_reports.sort(key=lambda r: r["psi"], reverse=True)

    high_count = sum(1 for r in feature_reports if r["status"] == "High Drift")
    mod_count = sum(1 for r in feature_reports if r["status"] == "Moderate Drift")
    low_count = sum(1 for r in feature_reports if r["status"] == "Low Drift")
    avg_psi = round(float(np.mean([r["psi"] for r in feature_reports])), 4) if feature_reports else 0.0
    max_psi = round(float(feature_reports[0]["psi"]), 4) if feature_reports else 0.0

    if high_count > 0:
        overall_status = "High Drift"
    elif mod_count > 0:
        overall_status = "Moderate Drift"
    else:
        overall_status = "Low Drift"

    return {
        "training_rows": int(baseline.get("training_rows", 0)),
        "batch_rows": total_rows,
        "overall_status": overall_status,
        "avg_psi": avg_psi,
        "max_psi": max_psi,
        "counts": {
            "high_drift": high_count,
            "moderate_drift": mod_count,
            "low_drift": low_count,
        },
        "unseen_categories_count": unseen_categories_total,
        "psi_thresholds": {
            "low_max": low_max,
            "moderate_max": moderate_max,
        },
        "small_sample_warning": (
            f"Uploaded batch contains only {total_rows} rows. PSI is more reliable with 100+ records."
            if total_rows < 100
            else None
        ),
        "note": (
            "Data drift compares input feature distributions only — it does not prove model accuracy "
            "has degraded. Measuring concept drift requires true future Churn labels."
        ),
        "features": feature_reports,
    }
