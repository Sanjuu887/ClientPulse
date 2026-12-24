"""
Main end-to-end ML training orchestration pipeline for ClientPulse.

Steps:
1. Load and validate raw IBM Telco dataset (never mutating raw file)
2. Perform stratified train/test split (no preprocessing leakage)
3. Tune & cross-validate candidate model Pipelines (LR, DT, RF, SVM, optional XGBoost)
4. Optimize thresholds via out-of-fold probabilities & evaluate on held-out test set
5. Select best model strictly via CV multi-metric composite score
6. Build SHAP/attribution explainability artifacts
7. Run independent K-Means customer segmentation (Elbow + Silhouette)
8. Save versioned Pipeline bundle + JSON reports for Django & UI

Usage:
    python src/main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from clustering import run_customer_segmentation
from data_utils import resolve_project_root
from evaluate_models import evaluate_all_models
from explainability import build_explainability_artifact
from preprocess import load_and_split_data
from save_model import save_best_model, save_json_artifact
from train_models import train_and_tune_models


def main() -> None:
    root = resolve_project_root()
    data_path = root / "data" / "telco_churn.csv"
    artifacts_dir = root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("ClientPulse - Churn Prediction ML Pipeline (v2.0.0)")
    print("=" * 68)

    print("\n[1/6] Loading and validating raw dataset...")
    (X_train, X_test, y_train, y_test), _df, quality_report = load_and_split_data(
        data_path, test_size=0.2, random_state=42
    )
    print(f"      Clean rows: {quality_report['clean_rows']} | Features: {quality_report['feature_count']}")
    print(f"      Churn rate: {quality_report['churn_rate_pct']}% | Missing TotalCharges coerced: {quality_report['missing_total_charges_coerced']}")
    print(f"      Stratified split -> Train: {len(X_train)} | Test: {len(X_test)}")

    print("\n[2/6] Training and tuning candidate Pipelines (5-fold Stratified CV)...")
    fitted_models, cv_summaries = train_and_tune_models(
        X_train, y_train, cv_splits=5, random_state=42
    )

    print("\n[3/6] Optimizing thresholds (OOF) and evaluating on held-out test set...")
    best_model_name, all_results = evaluate_all_models(
        fitted_models, cv_summaries, X_train, y_train, X_test, y_test, cv_splits=5, random_state=42
    )
    best_pipeline = fitted_models[best_model_name]
    best_threshold = all_results[best_model_name]["test"]["threshold"]
    print(f"\n      Selected model: {best_model_name} (threshold={best_threshold:.2f})")

    print("\n[4/6] Computing global and summary explainability...")
    explainability_artifact = build_explainability_artifact(
        best_pipeline, X_train, y_train, X_test, y_test, max_samples=350
    )
    print(f"      Method: {explainability_artifact['method']}")
    top3 = [x["label"] for x in explainability_artifact["global_importance"][:3]]
    print(f"      Top 3 drivers: {top3}")

    print("\n[5/6] Running K-Means customer segmentation (independent of target)...")
    segmentation_report = run_customer_segmentation(data_path, k_range=range(2, 9), random_state=42)
    save_json_artifact(segmentation_report, artifacts_dir / "segmentation.json")
    print(
        f"      Selected k={segmentation_report['selected_k']} "
        f"(Silhouette={segmentation_report['selected_silhouette']:.4f}, "
        f"clustered={segmentation_report['total_clustered_customers']})"
    )

    print("\n[6/6] Saving versioned model artifact and evaluation reports...")
    save_best_model(
        pipeline=best_pipeline,
        model_name=best_model_name,
        threshold=best_threshold,
        evaluation_results=all_results,
        dataset_report=quality_report,
        explainability_artifact=explainability_artifact,
        output_path=root / "best_churn_model.pkl",
        artifacts_dir=artifacts_dir,
        model_version="2.0.0",
    )

    print("\n" + "=" * 68)
    print("ClientPulse ML training pipeline completed successfully.")
    print("=" * 68)


if __name__ == "__main__":
    main()
