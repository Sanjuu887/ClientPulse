"""
Model training, cross-validation, and hyperparameter tuning for ClientPulse.

Trains full scikit-learn Pipelines (preprocessor + estimator) so preprocessing
is fitted independently inside every cross-validation fold with zero leakage.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from .preprocess import build_preprocessor
except ImportError:
    from preprocess import build_preprocessor

# Optional XGBoost import (only included if installed and compatible)
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


def get_model_candidates(random_state: int = 42, pos_weight: float = 1.0) -> Dict[str, Tuple[Pipeline, Dict[str, List[Any]]]]:
    """
    Build candidate Pipelines and compact hyperparameter search spaces.

    Retains all four original classifiers (Logistic Regression, Decision Tree,
    Random Forest, SVM) and includes XGBoost when available.
    """
    candidates: Dict[str, Tuple[Pipeline, Dict[str, List[Any]]]] = {
        "Logistic Regression": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        LogisticRegression(max_iter=1500, random_state=random_state),
                    ),
                ]
            ),
            {
                "classifier__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
                "classifier__class_weight": [None, "balanced"],
                "classifier__solver": ["lbfgs"],
            },
        ),
        "Decision Tree": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        DecisionTreeClassifier(random_state=random_state),
                    ),
                ]
            ),
            {
                "classifier__max_depth": [3, 4, 5, 6, 8, 10],
                "classifier__min_samples_split": [10, 20, 40, 60],
                "classifier__min_samples_leaf": [5, 10, 20, 30],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=200,
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "classifier__n_estimators": [150, 250, 350],
                "classifier__max_depth": [6, 8, 10, 12, None],
                "classifier__min_samples_split": [5, 10, 20],
                "classifier__min_samples_leaf": [2, 4, 8],
                "classifier__class_weight": [None, "balanced", "balanced_subsample"],
            },
        ),
        "SVM": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        CalibratedClassifierCV(
                            estimator=SVC(kernel="rbf", random_state=random_state),
                            cv=3,
                            ensemble=False,
                        ),
                    ),
                ]
            ),
            {
                "classifier__estimator__C": [0.5, 1.0, 2.0],
                "classifier__estimator__class_weight": [None, "balanced"],
            },
        ),
    }

    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        candidates["XGBoost"] = (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        XGBClassifier(
                            eval_metric="logloss",
                            random_state=random_state,
                            n_jobs=-1,
                            verbosity=0,
                        ),
                    ),
                ]
            ),
            {
                "classifier__n_estimators": [100, 150, 220, 300],
                "classifier__max_depth": [3, 4, 5, 6],
                "classifier__learning_rate": [0.03, 0.05, 0.08, 0.12],
                "classifier__subsample": [0.75, 0.85, 1.0],
                "classifier__colsample_bytree": [0.7, 0.85, 1.0],
                "classifier__scale_pos_weight": [1.0, round(pos_weight, 2)],
            },
        )

    return candidates


def train_and_tune_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, Any]]]:
    """
    Tune and cross-validate all candidate classification pipelines.

    Returns:
        - fitted_models: Dict mapping model name to best fitted Pipeline.
        - cv_summaries: Dict with best params and Stratified K-fold CV metrics.
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    pos_weight = neg_count / max(pos_count, 1)

    candidates = get_model_candidates(random_state=random_state, pos_weight=pos_weight)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    fitted_models: Dict[str, Pipeline] = {}
    cv_summaries: Dict[str, Dict[str, Any]] = {}

    for name, (pipeline, param_grid) in candidates.items():
        # Keep search iteration count practical while thoroughly exploring key hyperparameters
        total_combos = int(np.prod([len(v) for v in param_grid.values()]))
        n_iter = min(10 if name != "SVM" else 4, total_combos)
        search_cv = cv if name != "SVM" else StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring="average_precision",
            cv=search_cv,
            random_state=random_state,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipeline: Pipeline = search.best_estimator_

        cv_result = cross_validate(
            best_pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )

        # Also compare class weighting baseline vs tuned in summary metadata
        class_weight_val = search.best_params_.get(
            "classifier__class_weight",
            search.best_params_.get(
                "classifier__estimator__class_weight",
                search.best_params_.get("classifier__scale_pos_weight", None),
            ),
        )

        fitted_models[name] = best_pipeline
        cv_summaries[name] = {
            "best_params": {
                k.replace("classifier__estimator__", "").replace("classifier__", ""): v
                for k, v in search.best_params_.items()
            },
            "class_weighting": str(class_weight_val) if class_weight_val is not None else "None",
            "cv_splits": cv_splits,
            "cv_roc_auc_mean": round(float(np.mean(cv_result["test_roc_auc"])), 4),
            "cv_roc_auc_std": round(float(np.std(cv_result["test_roc_auc"])), 4),
            "cv_pr_auc_mean": round(float(np.mean(cv_result["test_pr_auc"])), 4),
            "cv_pr_auc_std": round(float(np.std(cv_result["test_pr_auc"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_result["test_f1"])), 4),
            "cv_recall_mean": round(float(np.mean(cv_result["test_recall"])), 4),
            "cv_precision_mean": round(float(np.mean(cv_result["test_precision"])), 4),
            "cv_accuracy_mean": round(float(np.mean(cv_result["test_accuracy"])), 4),
        }

        print(
            f"      - {name:20s} | CV ROC-AUC: {cv_summaries[name]['cv_roc_auc_mean']:.4f} "
            f"| CV PR-AUC: {cv_summaries[name]['cv_pr_auc_mean']:.4f} "
            f"| CV Recall: {cv_summaries[name]['cv_recall_mean']:.4f}"
        )

    return fitted_models, cv_summaries
