"""
Explainability service wrapping `src.explainability` for live local SHAP
explanations and global risk-intelligence dashboards.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import pandas as pd

from src.explainability import explain_single_row
from .. import model_loader
from .data_service import get_dataset

logger = logging.getLogger("predictor")


def explain_customer_input(row_df: pd.DataFrame, top_n: int = 10) -> Dict[str, Any]:
    """Compute a live local explanation for a single input row."""
    if not model_loader.MODEL_LOADED:
        return {
            "method": "Unavailable",
            "base_value": 0.0,
            "contributions": [],
            "increasing_factors": [],
            "decreasing_factors": [],
        }

    pipeline = model_loader.get_model()
    bg_df = model_loader.get_background_df()
    try:
        return explain_single_row(pipeline, row_df, background_df=bg_df, top_n=top_n)
    except Exception as exc:
        logger.warning("Local explanation fallback triggered: %s", exc)
        return {
            "method": "Unavailable (fallback)",
            "base_value": 0.0,
            "contributions": [],
            "increasing_factors": [],
            "decreasing_factors": [],
        }


def get_global_explainability_overview() -> Dict[str, Any]:
    """
    Return global feature importance, SHAP summary points, churn-vs-retained
    comparisons, and high-risk cohort characteristic profiling.
    """
    exp = model_loader.load_json_artifact("explainability.json")
    df = get_dataset()

    high_df = df[df["risk_category"] == "High"]
    low_df = df[df["risk_category"] == "Low"]

    def _cohort_stats(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {
                "count": 0,
                "avg_tenure": 0.0,
                "avg_monthly_charges": 0.0,
                "month_to_month_pct": 0.0,
                "fiber_optic_pct": 0.0,
                "electronic_check_pct": 0.0,
                "no_tech_support_pct": 0.0,
                "no_online_security_pct": 0.0,
            }
        return {
            "count": int(len(sub)),
            "avg_tenure": round(float(sub["tenure"].mean()), 1),
            "avg_monthly_charges": round(float(sub["MonthlyCharges"].mean()), 2),
            "month_to_month_pct": round(float((sub["Contract"] == "Month-to-month").mean() * 100), 1),
            "fiber_optic_pct": round(float((sub["InternetService"] == "Fiber optic").mean() * 100), 1),
            "electronic_check_pct": round(float((sub["PaymentMethod"] == "Electronic check").mean() * 100), 1),
            "no_tech_support_pct": round(float((sub["TechSupport"] == "No").mean() * 100), 1),
            "no_online_security_pct": round(float((sub["OnlineSecurity"] == "No").mean() * 100), 1),
        }

    # Build human-readable comparison rows for churn vs retained historical averages
    churn_df = df[df["Churn"] == "Yes"]
    retained_df = df[df["Churn"] == "No"]
    factor_comparison: List[Dict[str, Any]] = [
        {
            "metric": "Average Tenure (months)",
            "churned": round(float(churn_df["tenure"].mean()), 1) if len(churn_df) else 0.0,
            "retained": round(float(retained_df["tenure"].mean()), 1) if len(retained_df) else 0.0,
            "unit": "mo",
        },
        {
            "metric": "Average Monthly Charges",
            "churned": round(float(churn_df["MonthlyCharges"].mean()), 2) if len(churn_df) else 0.0,
            "retained": round(float(retained_df["MonthlyCharges"].mean()), 2) if len(retained_df) else 0.0,
            "unit": "$",
        },
        {
            "metric": "Month-to-Month Contract",
            "churned": round(float((churn_df["Contract"] == "Month-to-month").mean() * 100), 1) if len(churn_df) else 0.0,
            "retained": round(float((retained_df["Contract"] == "Month-to-month").mean() * 100), 1) if len(retained_df) else 0.0,
            "unit": "%",
        },
        {
            "metric": "Fiber Optic Internet",
            "churned": round(float((churn_df["InternetService"] == "Fiber optic").mean() * 100), 1) if len(churn_df) else 0.0,
            "retained": round(float((retained_df["InternetService"] == "Fiber optic").mean() * 100), 1) if len(retained_df) else 0.0,
            "unit": "%",
        },
        {
            "metric": "Electronic Check Payment",
            "churned": round(float((churn_df["PaymentMethod"] == "Electronic check").mean() * 100), 1) if len(churn_df) else 0.0,
            "retained": round(float((retained_df["PaymentMethod"] == "Electronic check").mean() * 100), 1) if len(retained_df) else 0.0,
            "unit": "%",
        },
        {
            "metric": "No Tech Support (Internet)",
            "churned": round(float((churn_df["TechSupport"] == "No").mean() * 100), 1) if len(churn_df) else 0.0,
            "retained": round(float((retained_df["TechSupport"] == "No").mean() * 100), 1) if len(retained_df) else 0.0,
            "unit": "%",
        },
        {
            "metric": "No Online Security (Internet)",
            "churned": round(float((churn_df["OnlineSecurity"] == "No").mean() * 100), 1) if len(churn_df) else 0.0,
            "retained": round(float((retained_df["OnlineSecurity"] == "No").mean() * 100), 1) if len(retained_df) else 0.0,
            "unit": "%",
        },
    ]

    sample_customers = (
        df.sort_values("predicted_churn_prob", ascending=False)
        .head(15)[["customerID", "predicted_churn_prob", "risk_category", "Contract", "tenure"]]
        .rename(columns={"customerID": "customer_id", "predicted_churn_prob": "probability"})
        .to_dict(orient="records")
    )

    return {
        "method": exp.get("method", "Not generated"),
        "shap_available": exp.get("shap_available", False),
        "sample_size": exp.get("sample_size", 0),
        "base_value": exp.get("base_value", 0.0),
        "global_importance": exp.get("global_importance", []),
        "summary_points": exp.get("summary_points", []),
        "factor_comparison": factor_comparison,
        "high_risk_cohort": _cohort_stats(high_df),
        "low_risk_cohort": _cohort_stats(low_df),
        "top_high_risk_customers": sample_customers,
        "model_name": model_loader.get_metadata().get("model_name", "Unknown"),
    }
