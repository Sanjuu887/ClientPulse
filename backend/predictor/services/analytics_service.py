"""
Dynamic dashboard analytics computed directly from the IBM Telco dataset
and live model predictions. Strictly separates historical churn metrics from
model-predicted churn risk metrics.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .data_service import TENURE_BAND_ORDER, apply_customer_filters, get_dataset, get_filter_options


def _group_churn_breakdown(df: pd.DataFrame, col: str, order: List[str] | None = None) -> List[Dict[str, Any]]:
    if df.empty:
        return []

    grouped = (
        df.groupby(col, dropna=False)
        .agg(
            total=("Churn", "count"),
            churned=("Churn", lambda s: int((s == "Yes").sum())),
            retained=("Churn", lambda s: int((s == "No").sum())),
            avg_monthly_charges=("MonthlyCharges", "mean"),
        )
        .reset_index()
    )
    grouped["churn_rate_pct"] = np.round((grouped["churned"] / grouped["total"]) * 100.0, 2)
    grouped["avg_monthly_charges"] = np.round(grouped["avg_monthly_charges"], 2)

    if order:
        grouped["_order"] = grouped[col].apply(lambda v: order.index(v) if v in order else 999)
        grouped = grouped.sort_values("_order").drop(columns=["_order"])
    else:
        grouped = grouped.sort_values("churn_rate_pct", ascending=False)

    return [
        {
            "label": str(row[col]),
            "total": int(row["total"]),
            "churned": int(row["churned"]),
            "retained": int(row["retained"]),
            "churn_rate_pct": float(row["churn_rate_pct"]),
            "avg_monthly_charges": float(row["avg_monthly_charges"]),
        }
        for _, row in grouped.iterrows()
    ]


def _histogram(series: pd.Series, bins: List[float], labels: List[str], churn_series: pd.Series) -> List[Dict[str, Any]]:
    if series.empty:
        return [{"label": lbl, "total": 0, "churned": 0, "retained": 0} for lbl in labels]

    binned = pd.cut(series, bins=bins, labels=labels, include_lowest=True, right=True)
    out: List[Dict[str, Any]] = []
    for lbl in labels:
        mask = binned == lbl
        total = int(mask.sum())
        churned = int((mask & (churn_series == "Yes")).sum())
        retained = total - churned
        out.append(
            {
                "label": lbl,
                "total": total,
                "churned": churned,
                "retained": retained,
                "churn_rate_pct": round((churned / total * 100.0), 2) if total > 0 else 0.0,
            }
        )
    return out


def compute_overview_analytics(params: Dict[str, Any]) -> Dict[str, Any]:
    """Compute all dashboard KPIs and chart series for the filtered cohort."""
    base_df = get_dataset()
    df = apply_customer_filters(base_df, params)

    total = int(len(df))
    churned = int((df["Churn"] == "Yes").sum()) if total else 0
    retained = total - churned
    historical_churn_rate = round((churned / total) * 100.0, 2) if total else 0.0
    retention_rate = round((retained / total) * 100.0, 2) if total else 0.0

    # Model-predicted risk breakdown (distinct from historical churn!)
    high_risk_df = df[df["risk_category"] == "High"] if total else df
    med_risk_df = df[df["risk_category"] == "Medium"] if total else df
    low_risk_df = df[df["risk_category"] == "Low"] if total else df

    high_risk_count = int(len(high_risk_df))
    med_risk_count = int(len(med_risk_df))
    low_risk_count = int(len(low_risk_df))

    high_risk_monthly_charges = round(float(high_risk_df["MonthlyCharges"].sum()), 2) if high_risk_count else 0.0
    total_monthly_charges = round(float(df["MonthlyCharges"].sum()), 2) if total else 0.0
    avg_monthly_charges = round(float(df["MonthlyCharges"].mean()), 2) if total else 0.0
    avg_tenure = round(float(df["tenure"].mean()), 1) if total else 0.0

    monthly_bins = [0, 30, 50, 70, 90, 125]
    monthly_labels = ["$0–30", "$30–50", "$50–70", "$70–90", "$90+"]

    tenure_bins = [-1, 6, 12, 24, 36, 48, 60, 72]
    tenure_labels = ["0–6m", "7–12m", "13–24m", "25–36m", "37–48m", "49–60m", "61–72m"]

    return {
        "kpis": {
            "total_customers": total,
            "total_churned_historical": churned,
            "total_retained_historical": retained,
            "historical_churn_rate_pct": historical_churn_rate,
            "historical_retention_rate_pct": retention_rate,
            "model_high_risk_customers": high_risk_count,
            "model_medium_risk_customers": med_risk_count,
            "model_low_risk_customers": low_risk_count,
            "high_risk_share_pct": round((high_risk_count / total) * 100.0, 2) if total else 0.0,
            "estimated_high_risk_monthly_charges": high_risk_monthly_charges,
            "total_monthly_charges": total_monthly_charges,
            "avg_monthly_charges": avg_monthly_charges,
            "avg_tenure_months": avg_tenure,
        },
        "risk_definition": (
            "Estimated monthly charges associated with customers classified as High Risk "
            "by the active ML model (not guaranteed lost revenue). Historical churn reflects "
            "actual past labels in the IBM Telco dataset."
        ),
        "charts": {
            "churn_distribution": [
                {"label": "Retained (Historical)", "count": retained},
                {"label": "Churned (Historical)", "count": churned},
            ],
            "risk_distribution": [
                {"label": "Low Risk", "count": low_risk_count},
                {"label": "Medium Risk", "count": med_risk_count},
                {"label": "High Risk", "count": high_risk_count},
            ],
            "by_contract": _group_churn_breakdown(
                df, "Contract", order=["Month-to-month", "One year", "Two year"]
            ),
            "by_tenure_band": _group_churn_breakdown(
                df, "tenure_band", order=TENURE_BAND_ORDER
            ),
            "by_payment_method": _group_churn_breakdown(df, "PaymentMethod"),
            "by_internet_service": _group_churn_breakdown(
                df, "InternetService", order=["Fiber optic", "DSL", "No"]
            ),
            "monthly_charges_distribution": _histogram(
                df["MonthlyCharges"], monthly_bins, monthly_labels, df["Churn"]
            ) if total else _histogram(pd.Series(dtype=float), monthly_bins, monthly_labels, pd.Series(dtype=str)),
            "tenure_distribution": _histogram(
                df["tenure"], tenure_bins, tenure_labels, df["Churn"]
            ) if total else _histogram(pd.Series(dtype=float), tenure_bins, tenure_labels, pd.Series(dtype=str)),
        },
        "filter_options": get_filter_options(),
        "dataset_note": "Source: IBM Telco Customer Churn dataset (historical snapshot, not real-time).",
    }
