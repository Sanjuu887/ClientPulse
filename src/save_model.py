"""
Model serialization and artifact persistence utilities for ClientPulse.

Saves the complete fitted scikit-learn Pipeline (ColumnTransformer + estimator)
together with versioned metadata into a single joblib artifact, plus JSON reports
consumed by the Django backend and Model Performance Lab UI.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import sklearn
from sklearn.pipeline import Pipeline

try:
    from .data_utils import (
        CATEGORICAL_FEATURES,
        CATEGORICAL_OPTIONS,
        FEATURE_LABELS,
        MODEL_FEATURES,
        NUMERIC_FEATURES,
        resolve_project_root,
    )
except ImportError:
    from data_utils import (
        CATEGORICAL_FEATURES,
        CATEGORICAL_OPTIONS,
        FEATURE_LABELS,
        MODEL_FEATURES,
        NUMERIC_FEATURES,
        resolve_project_root,
    )


def save_json_artifact(data: Dict[str, Any], path: Path) -> None:
    """Write a dictionary cleanly to a UTF-8 JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def save_best_model(
    pipeline: Pipeline,
    model_name: str,
    threshold: float,
    evaluation_results: Dict[str, Any],
    dataset_report: Dict[str, Any],
    explainability_artifact: Optional[Dict[str, Any]] = None,
    output_path: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    model_version: str = "2.0.0",
) -> Path:
    """
    Save the complete fitted Pipeline and versioned metadata as a single artifact.
    """
    root = resolve_project_root()
    out_file = Path(output_path) if output_path else root / "best_churn_model.pkl"
    art_dir = Path(artifacts_dir) if artifacts_dir else root / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    selected_result = evaluation_results[model_name]

    metadata: Dict[str, Any] = {
        "model_name": model_name,
        "model_version": model_version,
        "training_date": trained_at,
        "dataset_version": "IBM Telco Customer Churn (7,043 rows)",
        "dataset_report": dataset_report,
        "sklearn_version": sklearn.__version__,
        "feature_list": MODEL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_options": CATEGORICAL_OPTIONS,
        "feature_labels": FEATURE_LABELS,
        "selected_threshold": round(float(threshold), 2),
        "risk_thresholds": {
            "low_max": 0.35,
            "medium_max": 0.65,
        },
        "selection_method": "Weighted CV composite: 35% PR-AUC, 30% ROC-AUC, 25% tuned F1, 10% tuned Recall",
        "metrics": selected_result["test"],
        "cv_metrics": selected_result["cv"],
        "preprocessing_config": {
            "numeric": "SimpleImputer(median) + StandardScaler",
            "categorical": "SimpleImputer(most_frequent) + OneHotEncoder(handle_unknown='ignore')",
            "leakage_prevention": "ColumnTransformer fitted strictly inside StratifiedKFold CV and train split",
        },
    }

    bundle: Dict[str, Any] = {
        "pipeline": pipeline,
        "model": pipeline,  # compatibility alias
        "scaler": None,     # scaling lives inside pipeline
        "metadata": metadata,
        "background_rows": (
            explainability_artifact.get("background_reference_rows", [])
            if explainability_artifact
            else []
        ),
    }

    joblib.dump(bundle, out_file, compress=3)
    save_json_artifact(metadata, art_dir / "model_metadata.json")
    save_json_artifact(
        {
            "selected_model": model_name,
            "model_version": model_version,
            "training_date": trained_at,
            "dataset_report": dataset_report,
            "models": evaluation_results,
        },
        art_dir / "model_comparison.json",
    )

    if explainability_artifact is not None:
        exp_public = {
            k: v
            for k, v in explainability_artifact.items()
            if k != "background_reference_rows"
        }
        save_json_artifact(exp_public, art_dir / "explainability.json")

    print(f"      Model bundle saved to: {out_file}")
    print(f"      Metadata & reports saved to: {art_dir}")
    return out_file
