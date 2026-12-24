"""
Advanced evaluation artifacts for ClientPulse (no test-set leakage).

Generates:
1. Probability Calibration comparison (Raw XGBoost vs Sigmoid vs Isotonic)
   fitted strictly on X_train via 5-fold CV and evaluated on held-out X_test.
2. Lift and Cumulative Gains analysis on held-out X_test (1,409 rows).
3. Training distribution baseline (from X_train, 5,634 rows) for PSI Data Drift.
4. Compact held-out test cohort (y_true, y_prob, monthly_charges) for the
   real-time Business Impact & ROI Simulator (no customer IDs or PII).

Run:
    python src/advanced_ml.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_utils import (
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    clean_feature_types,
    resolve_project_root,
)
from preprocess import load_and_split_data


def _probability_histogram(probs: np.ndarray, bins: int = 10) -> List[Dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    counts, _ = np.histogram(probs, bins=edges)
    total = max(len(probs), 1)
    return [
        {
            "label": f"{int(edges[i] * 100)}–{int(edges[i + 1] * 100)}%",
            "low": round(float(edges[i]), 2),
            "high": round(float(edges[i + 1]), 2),
            "count": int(counts[i]),
            "share_pct": round(float(counts[i] / total * 100.0), 2),
        }
        for i in range(bins)
    ]


def _evaluate_calibration_method(
    name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    probs_clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    frac_pos, mean_pred = calibration_curve(y_true, probs_clipped, n_bins=n_bins, strategy="uniform")

    # Compute bin counts for transparent reliability diagram tooltips
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.minimum(np.digitize(probs_clipped, edges[1:-1]), n_bins - 1)
    reliability_bins: List[Dict[str, Any]] = []
    for i in range(n_bins):
        mask = bin_indices == i
        count = int(mask.sum())
        if count == 0:
            continue
        reliability_bins.append(
            {
                "bin_label": f"{int(edges[i] * 100)}–{int(edges[i + 1] * 100)}%",
                "mean_predicted": round(float(probs_clipped[mask].mean()), 4),
                "observed_rate": round(float(y_true[mask].mean()), 4),
                "count": count,
            }
        )

    return {
        "name": name,
        "brier_score": round(float(brier_score_loss(y_true, probs_clipped)), 4),
        "log_loss": round(float(log_loss(y_true, probs_clipped)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs_clipped)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs_clipped)), 4),
        "mean_predicted_prob": round(float(probs_clipped.mean()), 4),
        "actual_churn_rate": round(float(y_true.mean()), 4),
        "reliability_bins": reliability_bins,
        "reliability_curve_simple": [
            {"x": round(float(mp), 4), "y": round(float(fp), 4)}
            for fp, mp in zip(frac_pos, mean_pred)
        ],
        "probability_distribution": _probability_histogram(probs_clipped, bins=10),
    }


def compute_lift_and_gains(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    """
    Compute Lift and Cumulative Gains across 10 deciles on held-out test data.
    """
    n = len(y_true)
    total_churners = int(y_true.sum())
    baseline_rate = total_churners / max(n, 1)

    order = np.argsort(probs)[::-1]
    y_sorted = y_true[order]
    p_sorted = probs[order]

    deciles: List[Dict[str, Any]] = []
    cumulative_gains: List[Dict[str, float]] = [{"pct_targeted": 0.0, "pct_churners_captured": 0.0, "random_pct": 0.0}]
    lift_curve: List[Dict[str, float]] = []

    for d in range(1, 11):
        pct = d * 10
        cutoff = int(round(n * (pct / 100.0)))
        cutoff = max(1, min(cutoff, n))
        prev_cutoff = int(round(n * ((d - 1) * 10 / 100.0)))

        top_y = y_sorted[:cutoff]
        bucket_y = y_sorted[prev_cutoff:cutoff]
        bucket_p = p_sorted[prev_cutoff:cutoff]

        cum_captured = int(top_y.sum())
        cum_captured_pct = (cum_captured / max(total_churners, 1)) * 100.0
        cum_precision = (cum_captured / cutoff) * 100.0
        cum_lift = (cum_captured / cutoff) / max(baseline_rate, 1e-9)

        bucket_n = max(len(bucket_y), 1)
        bucket_rate = float(bucket_y.sum()) / bucket_n
        decile_lift = bucket_rate / max(baseline_rate, 1e-9)

        deciles.append(
            {
                "decile": d,
                "top_pct": pct,
                "customers_targeted": cutoff,
                "bucket_customers": int(len(bucket_y)),
                "churners_in_bucket": int(bucket_y.sum()),
                "cumulative_churners": cum_captured,
                "pct_all_churners_captured": round(float(cum_captured_pct), 2),
                "group_precision_pct": round(float(cum_precision), 2),
                "cumulative_lift": round(float(cum_lift), 2),
                "decile_lift": round(float(decile_lift), 2),
                "min_prob_pct": round(float(bucket_p.min() * 100.0), 1),
                "max_prob_pct": round(float(bucket_p.max() * 100.0), 1),
            }
        )
        cumulative_gains.append(
            {
                "pct_targeted": float(pct),
                "pct_churners_captured": round(float(cum_captured_pct), 2),
                "random_pct": float(pct),
            }
        )
        lift_curve.append(
            {
                "pct_targeted": float(pct),
                "cumulative_lift": round(float(cum_lift), 2),
                "decile_lift": round(float(decile_lift), 2),
                "baseline": 1.0,
            }
        )

    highlights = {
        f"top_{row['top_pct']}": row
        for row in deciles
        if row["top_pct"] in {10, 20, 30}
    }

    return {
        "evaluation_dataset": "Held-out stratified test set",
        "total_customers": int(n),
        "total_actual_churners": total_churners,
        "baseline_churn_rate_pct": round(float(baseline_rate * 100.0), 2),
        "highlights": highlights,
        "deciles": deciles,
        "cumulative_gains_curve": cumulative_gains,
        "lift_curve": lift_curve,
    }


def build_training_baseline(X_train: pd.DataFrame) -> Dict[str, Any]:
    """
    Capture feature distributions from X_train (5,634 rows) as the reference
    baseline for Population Stability Index (PSI) data drift monitoring.
    """
    cleaned = clean_feature_types(X_train[MODEL_FEATURES].copy())
    features_baseline: Dict[str, Any] = {}

    for col in NUMERIC_FEATURES:
        series = pd.to_numeric(cleaned[col], errors="coerce")
        total = max(len(series), 1)
        missing_count = int(series.isna().sum())
        valid = series.dropna()

        # Use quantile bin edges for balanced reference buckets (unique edges)
        if col == "SeniorCitizen":
            edges = [-0.5, 0.5, 1.5]
        else:
            raw_edges = np.quantile(valid, np.linspace(0.0, 1.0, 11))
            edges = np.unique(np.round(raw_edges, 4)).tolist()
            if len(edges) < 3:
                edges = [float(valid.min()), float(valid.max()) + 1e-3]

        # Open outer bounds so out-of-range batch values fall into edge buckets cleanly
        bin_counts = []
        bin_labels = []
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            if i == 0:
                mask = valid <= hi
                lbl = f"≤ {hi:g}"
            elif i == len(edges) - 2:
                mask = valid > lo
                lbl = f"> {lo:g}"
            else:
                mask = (valid > lo) & (valid <= hi)
                lbl = f"{lo:g}–{hi:g}"
            bin_counts.append(int(mask.sum()))
            bin_labels.append(lbl)

        proportions = [round(float(c / total), 6) for c in bin_counts]
        features_baseline[col] = {
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "type": "numeric",
            "bin_edges": [float(e) for e in edges],
            "bin_labels": bin_labels,
            "proportions": proportions,
            "missing_proportion": round(float(missing_count / total), 6),
            "mean": round(float(valid.mean()), 4),
            "std": round(float(valid.std()), 4),
            "min": round(float(valid.min()), 4),
            "max": round(float(valid.max()), 4),
        }

    for col in CATEGORICAL_FEATURES:
        series = cleaned[col]
        total = max(len(series), 1)
        missing_count = int(series.isna().sum())
        counts = series.dropna().astype(str).value_counts()
        props = {str(k): round(float(v / total), 6) for k, v in counts.items()}
        features_baseline[col] = {
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "type": "categorical",
            "proportions": props,
            "missing_proportion": round(float(missing_count / total), 6),
            "categories": list(props.keys()),
        }

    return {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Stratified training split (X_train)",
        "training_rows": int(len(cleaned)),
        "psi_thresholds": {
            "low_max": 0.10,
            "moderate_max": 0.25,
        },
        "features": features_baseline,
    }


def main() -> None:
    root = resolve_project_root()
    data_path = root / "data" / "telco_churn.csv"
    model_path = root / "best_churn_model.pkl"
    art_dir = root / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("ClientPulse - Advanced ML Evaluation (Calibration, Lift, Baseline)")
    print("=" * 68)

    print("\n[1/4] Loading exact stratified train/test split (random_state=42)...")
    (X_train, X_test, y_train, y_test), _df, _q = load_and_split_data(
        data_path, test_size=0.2, random_state=42
    )
    print(f"      Train: {len(X_train)} rows | Held-out Test: {len(X_test)} rows")

    print("\n[2/4] Loading existing production XGBoost pipeline (unchanged)...")
    bundle = joblib.load(model_path)
    raw_pipeline = bundle.get("pipeline") or bundle.get("model")
    model_name = bundle.get("metadata", {}).get("model_name", "XGBoost")
    selected_threshold = float(bundle.get("metadata", {}).get("selected_threshold", 0.32))

    raw_probs_test = raw_pipeline.predict_proba(X_test)[:, 1]
    y_test_arr = y_test.to_numpy(dtype=int)

    print("\n[3/4] Fitting Sigmoid & Isotonic calibration strictly on X_train (5-fold CV)...")
    # Clone the full Pipeline so preprocessing is fitted inside each calibration fold (no leakage!)
    sigmoid_cal = CalibratedClassifierCV(
        estimator=clone(raw_pipeline),
        method="sigmoid",
        cv=5,
        ensemble=True,
    )
    sigmoid_cal.fit(X_train, y_train)
    sigmoid_probs_test = sigmoid_cal.predict_proba(X_test)[:, 1]

    isotonic_cal = CalibratedClassifierCV(
        estimator=clone(raw_pipeline),
        method="isotonic",
        cv=5,
        ensemble=True,
    )
    isotonic_cal.fit(X_train, y_train)
    isotonic_probs_test = isotonic_cal.predict_proba(X_test)[:, 1]

    cal_raw = _evaluate_calibration_method(f"Raw {model_name}", y_test_arr, raw_probs_test)
    cal_sig = _evaluate_calibration_method("Sigmoid (Platt)", y_test_arr, sigmoid_probs_test)
    cal_iso = _evaluate_calibration_method("Isotonic Regression", y_test_arr, isotonic_probs_test)

    best_brier = min([cal_raw, cal_sig, cal_iso], key=lambda c: c["brier_score"])
    print(f"      Raw {model_name:10s} | Brier: {cal_raw['brier_score']:.4f} | LogLoss: {cal_raw['log_loss']:.4f}")
    print(f"      Sigmoid (Platt) | Brier: {cal_sig['brier_score']:.4f} | LogLoss: {cal_sig['log_loss']:.4f}")
    print(f"      Isotonic        | Brier: {cal_iso['brier_score']:.4f} | LogLoss: {cal_iso['log_loss']:.4f}")
    print(f"      Lowest Brier Score: {best_brier['name']} ({best_brier['brier_score']:.4f})")

    print("\n[4/4] Computing Lift/Cumulative Gains & Training PSI Baseline...")
    lift_gains = compute_lift_and_gains(y_test_arr, raw_probs_test)
    h10 = lift_gains["highlights"]["top_10"]
    h20 = lift_gains["highlights"]["top_20"]
    h30 = lift_gains["highlights"]["top_30"]
    print(
        f"      Top 10%: {h10['pct_all_churners_captured']}% churners (Lift {h10['cumulative_lift']}x) | "
        f"Top 20%: {h20['pct_all_churners_captured']}% (Lift {h20['cumulative_lift']}x) | "
        f"Top 30%: {h30['pct_all_churners_captured']}% (Lift {h30['cumulative_lift']}x)"
    )

    baseline = build_training_baseline(X_train)

    # -------------------------------------------------------------------------
    # ROI Cohorts (strictly separated to prevent test-set selection leakage!):
    #   - roi_oof_cohort  : 5-fold out-of-fold predictions on X_train (5,634 rows)
    #                       -> used ONLY to select the recommended business threshold
    #   - roi_test_cohort : held-out test set predictions on X_test (1,409 rows)
    #                       -> used ONLY for untouched retrospective evaluation
    # -------------------------------------------------------------------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs_train = cross_val_predict(
        clone(raw_pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    y_train_arr = y_train.to_numpy(dtype=int)
    monthly_train = pd.to_numeric(X_train["MonthlyCharges"], errors="coerce").fillna(0.0).to_numpy()
    monthly_test = pd.to_numeric(X_test["MonthlyCharges"], errors="coerce").fillna(0.0).to_numpy()

    roi_oof_cohort = {
        "cohort_name": "5-fold OOF validation (X_train)",
        "purpose": "threshold_selection",
        "size": int(len(y_train_arr)),
        "current_operating_threshold": selected_threshold,
        "avg_monthly_charges": round(float(monthly_train.mean()), 2),
        "y_true": [int(v) for v in y_train_arr],
        "y_prob": [round(float(v), 5) for v in oof_probs_train],
        "monthly_charges": [round(float(v), 2) for v in monthly_train],
    }

    roi_test_cohort = {
        "cohort_name": "Held-out stratified test set (X_test)",
        "purpose": "retrospective_evaluation_only",
        "size": int(len(y_test_arr)),
        "current_operating_threshold": selected_threshold,
        "avg_monthly_charges": round(float(monthly_test.mean()), 2),
        "y_true": [int(v) for v in y_test_arr],
        "y_prob": [round(float(v), 5) for v in raw_probs_test],
        "monthly_charges": [round(float(v), 2) for v in monthly_test],
    }

    advanced_payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": model_name,
        "current_operating_threshold": selected_threshold,
        "evaluation_dataset": "Held-out stratified test set (20% split, random_state=42)",
        "evaluation_rows": int(len(y_test_arr)),
        "calibration": {
            "method_note": (
                "Sigmoid (Platt) and Isotonic calibration were fitted strictly on X_train "
                "using 5-fold cross-validation. Raw and calibrated scores are compared on "
                "the same untouched held-out test set (1,409 rows)."
            ),
            "best_brier_method": best_brier["name"],
            "methods": {
                "raw": cal_raw,
                "sigmoid": cal_sig,
                "isotonic": cal_iso,
            },
        },
        "lift_and_gains": lift_gains,
        "roi_oof_cohort": roi_oof_cohort,
        "roi_test_cohort": roi_test_cohort,
    }

    with open(art_dir / "advanced_evaluation.json", "w", encoding="utf-8") as fh:
        json.dump(advanced_payload, fh, indent=2)

    with open(art_dir / "training_baseline.json", "w", encoding="utf-8") as fh:
        json.dump(baseline, fh, indent=2)

    print(f"\n      Saved: {art_dir / 'advanced_evaluation.json'}")
    print(f"      Saved: {art_dir / 'training_baseline.json'}")
    print("=" * 68)


if __name__ == "__main__":
    main()
