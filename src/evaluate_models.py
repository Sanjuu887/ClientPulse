"""
Comprehensive model evaluation and leakage-free threshold optimization.

Threshold selection is performed strictly using out-of-fold validation
probabilities on the training set — never on the held-out test set.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 120) -> List[Dict[str, float]]:
    """Downsample curve coordinates evenly for compact JSON visualization."""
    n = len(x)
    if n <= max_points:
        indices = np.arange(n)
    else:
        indices = np.linspace(0, n - 1, max_points, dtype=int)
    return [
        {"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)}
        for i in indices
    ]


def evaluate_thresholds_oof(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> Tuple[float, List[Dict[str, float]], np.ndarray]:
    """
    Evaluate probability thresholds using out-of-fold predictions on training data.

    Why optimize the threshold on OOF validation predictions instead of 0.50?
        Because only ~26.5% of customers churn, a default 0.50 cutoff misses many
        actual churners (low recall). Lowering the cutoff based on out-of-fold CV
        improves recall and F1 without ever peeking at the held-out test set.

    Returns:
        - optimal_threshold: Threshold maximizing F1 score on OOF validation probabilities.
        - threshold_table: Metrics across thresholds from 0.20 to 0.80.
        - oof_probs: Out-of-fold positive-class probabilities.
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    oof_probs = cross_val_predict(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    thresholds = np.round(np.arange(0.20, 0.81, 0.02), 2)
    table: List[Dict[str, float]] = []
    best_threshold = 0.50
    best_score = -1.0

    for t in thresholds:
        preds = (oof_probs >= t).astype(int)
        prec = precision_score(y_train, preds, zero_division=0)
        rec = recall_score(y_train, preds, zero_division=0)
        f1 = f1_score(y_train, preds, zero_division=0)
        acc = accuracy_score(y_train, preds)
        flagged_rate = float(preds.mean())

        table.append(
            {
                "threshold": float(t),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1": round(float(f1), 4),
                "accuracy": round(float(acc), 4),
                "flagged_rate": round(flagged_rate, 4),
            }
        )

        # Business-balanced selection: maximize F1 score on out-of-fold probabilities
        if f1 > best_score:
            best_score = f1
            best_threshold = float(t)

    return best_threshold, table, oof_probs


def evaluate_model_on_test(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute full classification metrics, curves, and confusion matrix on test set."""
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred_default = (y_prob >= 0.50).astype(int)
    y_pred_tuned = (y_prob >= threshold).astype(int)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred_tuned)
    cm_default = confusion_matrix(y_test, y_pred_default)

    report = classification_report(
        y_test,
        y_pred_tuned,
        target_names=["Retained (No)", "Churned (Yes)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_test, y_pred_tuned)), 4),
        "precision": round(float(precision_score(y_test, y_pred_tuned, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred_tuned, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred_tuned, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "default_0_5_metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred_default)), 4),
            "precision": round(float(precision_score(y_test, y_pred_default, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred_default, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred_default, zero_division=0)), 4),
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_default_0_5": cm_default.tolist(),
        "classification_report": {
            k: (
                {mk: round(float(mv), 4) for mk, mv in v.items()}
                if isinstance(v, dict)
                else round(float(v), 4)
            )
            for k, v in report.items()
        },
        "roc_curve": _downsample_curve(fpr, tpr, max_points=100),
        "pr_curve": _downsample_curve(rec_curve[::-1], prec_curve[::-1], max_points=100),
    }


def compute_selection_score(cv_summary: Dict[str, Any], test_metrics: Dict[str, Any] | None = None) -> float:
    """
    Compute balanced multi-metric selection score using cross-validation metrics.

    Uses CV metrics (NOT test metrics!) so model selection does not leak test set info:
      - 35% CV PR-AUC (crucial for imbalanced churn class)
      - 30% CV ROC-AUC (overall ranking discrimination)
      - 25% CV F1 (balance of precision and recall)
      - 10% CV Recall (prioritizing catching potential churners)
    """
    return round(
        0.35 * float(cv_summary["cv_pr_auc_mean"])
        + 0.30 * float(cv_summary["cv_roc_auc_mean"])
        + 0.25 * float(cv_summary["cv_f1_mean"])
        + 0.10 * float(cv_summary["cv_recall_mean"]),
        4,
    )


def evaluate_all_models(
    fitted_models: Dict[str, Pipeline],
    cv_summaries: Dict[str, Dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    """
    Evaluate all tuned models with OOF threshold optimization and held-out test metrics.

    Selects the final model strictly using CV multi-metric composite score.
    """
    all_results: Dict[str, Dict[str, Any]] = {}
    best_model_name = ""
    best_composite_score = -1.0

    for name, pipeline in fitted_models.items():
        optimal_threshold, threshold_table, oof_probs = evaluate_thresholds_oof(
            pipeline,
            X_train,
            y_train,
            cv_splits=cv_splits,
            random_state=random_state,
        )
        # Recompute CV F1/recall/precision at the OOF-selected threshold for fair comparison
        oof_preds = (oof_probs >= optimal_threshold).astype(int)
        cv_summary = dict(cv_summaries[name])
        cv_summary["cv_tuned_threshold"] = optimal_threshold
        cv_summary["cv_tuned_f1"] = round(float(f1_score(y_train, oof_preds, zero_division=0)), 4)
        cv_summary["cv_tuned_recall"] = round(float(recall_score(y_train, oof_preds, zero_division=0)), 4)
        cv_summary["cv_tuned_precision"] = round(float(precision_score(y_train, oof_preds, zero_division=0)), 4)

        test_metrics = evaluate_model_on_test(
            pipeline,
            X_test,
            y_test,
            threshold=optimal_threshold,
        )

        # Composite score strictly on CV (using tuned OOF F1/recall alongside PR-AUC and ROC-AUC)
        selection_input = dict(cv_summary)
        selection_input["cv_f1_mean"] = cv_summary["cv_tuned_f1"]
        selection_input["cv_recall_mean"] = cv_summary["cv_tuned_recall"]
        composite_score = compute_selection_score(selection_input)

        all_results[name] = {
            "model_name": name,
            "selection_score": composite_score,
            "cv": cv_summary,
            "test": test_metrics,
            "threshold_curve": threshold_table,
        }

        if composite_score > best_composite_score:
            best_composite_score = composite_score
            best_model_name = name

        print(
            f"      - {name:20s} | Thresh: {optimal_threshold:.2f} | "
            f"Test ROC-AUC: {test_metrics['roc_auc']:.4f} | "
            f"PR-AUC: {test_metrics['pr_auc']:.4f} | "
            f"Recall: {test_metrics['recall']:.4f} | "
            f"F1: {test_metrics['f1']:.4f} | "
            f"Score: {composite_score:.4f}"
        )

    return best_model_name, all_results
