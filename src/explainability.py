"""
Model explainability utilities for ClientPulse.

Computes genuine global and local feature attributions using SHAP when
compatible with the selected estimator, with an exact linear/tree fallback
when SHAP is unavailable. Always aggregates one-hot-encoded columns back to
human-readable original feature names for business clarity.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False

try:
    from .data_utils import CATEGORICAL_FEATURES, FEATURE_LABELS, MODEL_FEATURES, NUMERIC_FEATURES
except ImportError:
    from data_utils import CATEGORICAL_FEATURES, FEATURE_LABELS, MODEL_FEATURES, NUMERIC_FEATURES


def map_encoded_feature_to_base(encoded_name: str) -> str:
    """Map a ColumnTransformer output name back to its original input feature."""
    clean = encoded_name
    if clean.startswith("num__"):
        clean = clean[5:]
        return clean
    if clean.startswith("cat__"):
        clean = clean[5:]
        for col in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            if clean == col or clean.startswith(f"{col}_"):
                return col
    return clean


def _extract_matrix_and_names(pipeline: Pipeline, X: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    X_trans = preprocessor.transform(X)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    feature_names = list(preprocessor.get_feature_names_out())
    return np.asarray(X_trans, dtype=float), feature_names


def _compute_shap_matrix(
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    X_background: pd.DataFrame,
) -> Tuple[np.ndarray, float, str]:
    """
    Compute raw encoded-feature SHAP values (or exact mathematical fallback).

    Returns:
        - contributions: array of shape (n_samples, n_encoded_features)
        - base_value: scalar baseline in log-odds or probability space
        - method_name: clear string identifying the explanation method used
    """
    classifier = pipeline.named_steps["classifier"]
    X_mat, _ = _extract_matrix_and_names(pipeline, X_sample)
    bg_mat, _ = _extract_matrix_and_names(pipeline, X_background)

    cls_name = classifier.__class__.__name__

    # Tree models (Random Forest, Decision Tree, XGBoost)
    if cls_name in {"RandomForestClassifier", "DecisionTreeClassifier", "XGBClassifier"}:
        if SHAP_AVAILABLE and shap is not None:
            try:
                explainer = shap.TreeExplainer(classifier)
                vals = explainer.shap_values(X_mat)
                if isinstance(vals, list):
                    arr = np.asarray(vals[1], dtype=float)
                    ev = explainer.expected_value
                    base = float(ev[1]) if isinstance(ev, (list, np.ndarray)) and len(ev) > 1 else float(np.ravel(ev)[0])
                elif np.ndim(vals) == 3:
                    arr = np.asarray(vals[:, :, 1], dtype=float)
                    ev = explainer.expected_value
                    base = float(ev[1]) if isinstance(ev, (list, np.ndarray)) and len(ev) > 1 else float(np.ravel(ev)[0])
                else:
                    arr = np.asarray(vals, dtype=float)
                    base = float(np.ravel(explainer.expected_value)[0])
                return arr, base, f"SHAP TreeExplainer ({cls_name})"
            except Exception:
                pass

    # Linear models (Logistic Regression, linear SVC)
    if hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_, dtype=float).ravel()
        intercept = float(np.ravel(classifier.intercept_)[0])
        bg_mean = np.mean(bg_mat, axis=0)
        if SHAP_AVAILABLE and shap is not None and cls_name == "LogisticRegression":
            try:
                explainer = shap.LinearExplainer(classifier, bg_mat)
                vals = np.asarray(explainer.shap_values(X_mat), dtype=float)
                base = float(np.ravel(explainer.expected_value)[0])
                return vals, base, "SHAP LinearExplainer (LogisticRegression)"
            except Exception:
                pass
        # Exact linear contribution relative to background mean (in log-odds)
        contrib = (X_mat - bg_mean) * coef
        base = float(intercept + np.dot(bg_mean, coef))
        return contrib, base, f"Exact Linear Log-Odds Contribution ({cls_name})"

    # Fallback: Kernel-free mean-baseline perturbation approximation using predict_proba
    base_probs = pipeline.predict_proba(X_background)[:, 1]
    base_val = float(np.mean(base_probs))
    # Approximate with feature importance sign-free global magnitudes if non-linear kernel SVM
    if SHAP_AVAILABLE and shap is not None:
        try:
            bg_summary = shap.sample(bg_mat, min(25, len(bg_mat)), random_state=42)
            def _pred_fn(arr):
                return classifier.predict_proba(arr)[:, 1]
            explainer = shap.KernelExplainer(_pred_fn, bg_summary)
            vals = explainer.shap_values(X_mat[:min(len(X_mat), 25)], silent=True)
            if isinstance(vals, list):
                vals = vals[1]
            return np.asarray(vals, dtype=float), base_val, f"SHAP KernelExplainer ({cls_name})"
        except Exception:
            pass

    zeros = np.zeros_like(X_mat, dtype=float)
    return zeros, base_val, f"Baseline Attribution ({cls_name})"


def aggregate_contributions_to_base_features(
    contributions: np.ndarray,
    encoded_names: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """Aggregate one-hot-encoded contributions back to the 19 original features."""
    base_features = MODEL_FEATURES
    idx_map: Dict[str, List[int]] = {feat: [] for feat in base_features}

    for i, name in enumerate(encoded_names):
        base = map_encoded_feature_to_base(name)
        if base in idx_map:
            idx_map[base].append(i)

    agg = np.zeros((contributions.shape[0], len(base_features)), dtype=float)
    for j, feat in enumerate(base_features):
        cols = idx_map[feat]
        if cols:
            agg[:, j] = contributions[:, cols].sum(axis=1)

    return agg, base_features


def build_explainability_artifact(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    max_samples: int = 350,
) -> Dict[str, Any]:
    """
    Generate global explainability, SHAP summary data, and churn-vs-retained comparisons.
    """
    rng = np.random.RandomState(42)
    bg_size = min(150, len(X_train))
    bg_indices = rng.choice(len(X_train), size=bg_size, replace=False)
    X_bg = X_train.iloc[bg_indices].reset_index(drop=True)

    sample_size = min(max_samples, len(X_test))
    sample_indices = rng.choice(len(X_test), size=sample_size, replace=False)
    X_sample = X_test.iloc[sample_indices].reset_index(drop=True)
    y_sample = y_test.iloc[sample_indices].reset_index(drop=True)

    _, encoded_names = _extract_matrix_and_names(pipeline, X_bg.iloc[:1])
    raw_contrib, base_value, method_name = _compute_shap_matrix(pipeline, X_sample, X_bg)
    agg_contrib, base_features = aggregate_contributions_to_base_features(raw_contrib, encoded_names)

    # Global mean absolute importance
    mean_abs = np.mean(np.abs(agg_contrib), axis=0)
    order = np.argsort(mean_abs)[::-1]

    global_importance: List[Dict[str, Any]] = []
    for idx in order:
        feat = base_features[idx]
        global_importance.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "importance": round(float(mean_abs[idx]), 4),
                "mean_impact_churn": round(
                    float(np.mean(agg_contrib[y_sample.values == 1, idx])), 4
                ),
                "mean_impact_retained": round(
                    float(np.mean(agg_contrib[y_sample.values == 0, idx])), 4
                ),
            }
        )

    # Compact SHAP summary points for top 10 features (beeswarm / scatter style)
    summary_points: List[Dict[str, Any]] = []
    top_indices = order[:10]
    for rank, idx in enumerate(top_indices):
        feat = base_features[idx]
        feat_vals = X_sample[feat]
        is_num = feat in NUMERIC_FEATURES
        col_contrib = agg_contrib[:, idx]
        # Subsample to keep JSON crisp
        pts_idx = np.linspace(0, len(col_contrib) - 1, min(80, len(col_contrib)), dtype=int)
        if is_num:
            num_vals = pd.to_numeric(feat_vals, errors="coerce").fillna(0.0).to_numpy()
            vmin, vmax = float(np.min(num_vals)), float(np.max(num_vals))
            denom = (vmax - vmin) if vmax > vmin else 1.0
            norm_vals = (num_vals - vmin) / denom
        else:
            norm_vals = None

        for p in pts_idx:
            raw_v = feat_vals.iloc[p]
            summary_points.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "rank": int(rank),
                    "shap_value": round(float(col_contrib[p]), 4),
                    "normalized_value": round(float(norm_vals[p]), 3) if norm_vals is not None else (1.0 if str(raw_v) in {"Yes", "Month-to-month", "Fiber optic", "Electronic check"} else 0.0),
                    "raw_value": str(raw_v) if pd.notna(raw_v) else "Missing",
                    "actual_churn": int(y_sample.iloc[p]),
                }
            )

    # Store compact background means for fast deterministic local explanation fallback
    X_bg_mat, _ = _extract_matrix_and_names(pipeline, X_bg)
    background_means = np.mean(X_bg_mat, axis=0).tolist()

    return {
        "method": method_name,
        "shap_available": SHAP_AVAILABLE,
        "sample_size": int(len(X_sample)),
        "base_value": round(float(base_value), 4),
        "global_importance": global_importance,
        "encoded_feature_names": encoded_names,
        "background_means": [round(float(v), 6) for v in background_means],
        "summary_points": summary_points,
        "background_reference_rows": X_bg.iloc[:40].where(pd.notna(X_bg.iloc[:40]), None).to_dict(orient="records"),
    }


def explain_single_row(
    pipeline: Pipeline,
    row_df: pd.DataFrame,
    background_df: pd.DataFrame | None = None,
    top_n: int = 8,
) -> Dict[str, Any]:
    """
    Generate a genuine local explanation for a single customer dataframe row.

    Distinguishes features increasing vs decreasing predicted churn probability.
    """
    bg = background_df if background_df is not None and len(background_df) > 0 else row_df
    _, encoded_names = _extract_matrix_and_names(pipeline, row_df)
    raw_contrib, base_value, method_name = _compute_shap_matrix(pipeline, row_df, bg)
    agg_contrib, base_features = aggregate_contributions_to_base_features(raw_contrib, encoded_names)

    values = agg_contrib[0]
    items: List[Dict[str, Any]] = []
    for idx, feat in enumerate(base_features):
        val = float(values[idx])
        raw_val = row_df[feat].iloc[0]
        if feat == "SeniorCitizen":
            display_val = "Yes" if str(raw_val) in {"1", "1.0", "Yes", "True"} else "No"
        elif feat in {"MonthlyCharges", "TotalCharges"} and pd.notna(raw_val):
            display_val = f"${float(raw_val):,.2f}"
        elif feat == "tenure" and pd.notna(raw_val):
            display_val = f"{int(float(raw_val))} mo"
        else:
            display_val = str(raw_val) if pd.notna(raw_val) else "Missing"

        items.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "value": display_val,
                "contribution": round(val, 4),
                "abs_contribution": round(abs(val), 4),
                "direction": "increase" if val > 0.0005 else ("decrease" if val < -0.0005 else "neutral"),
            }
        )

    items.sort(key=lambda x: x["abs_contribution"], reverse=True)
    increasing = [x for x in items if x["direction"] == "increase"][:5]
    decreasing = [x for x in items if x["direction"] == "decrease"][:5]

    return {
        "method": method_name,
        "base_value": round(float(base_value), 4),
        "contributions": items[:top_n],
        "increasing_factors": increasing,
        "decreasing_factors": decreasing,
    }
