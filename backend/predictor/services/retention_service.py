"""
Transparent, rule-based customer retention recommendation service.

Translates model-predicted churn risk and customer attributes into actionable
review items for human retention teams. Does NOT claim guaranteed outcomes.
"""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from .data_service import get_dataset


def build_retention_recommendation(attrs: Dict[str, Any], probability_pct: float, risk_category: str) -> Dict[str, Any]:
    """Generate transparent rule-based retention guidance for a single customer."""
    tenure = int(attrs.get("tenure", 0) or 0)
    monthly = float(attrs.get("MonthlyCharges", 0.0) or 0.0)
    contract = str(attrs.get("Contract", ""))
    payment = str(attrs.get("PaymentMethod", ""))
    internet = str(attrs.get("InternetService", ""))
    tech_support = str(attrs.get("TechSupport", ""))
    online_sec = str(attrs.get("OnlineSecurity", ""))

    factors: List[str] = []
    actions: List[str] = []

    if risk_category == "High" and tenure <= 12:
        factors.append("Short tenure (≤12 mo)")
        actions.append("Review onboarding experience and early-tenure satisfaction check-in.")

    if contract == "Month-to-month" and risk_category in {"High", "Medium"}:
        factors.append("Month-to-month contract")
        actions.append("Review contract flexibility and discuss suitable annual plan options.")

    if monthly >= 75.0 and risk_category in {"High", "Medium"}:
        factors.append(f"High monthly charges (${monthly:.2f}/mo)")
        actions.append("Review pricing concerns, plan fit, and perceived service value.")

    if internet != "No" and (tech_support == "No" or online_sec == "No") and risk_category in {"High", "Medium"}:
        missing = []
        if tech_support == "No":
            missing.append("Tech Support")
        if online_sec == "No":
            missing.append("Online Security")
        factors.append(f"Missing {' & '.join(missing)}")
        actions.append("Review whether service support or security add-on options fit customer needs.")

    if payment == "Electronic check" and risk_category in {"High", "Medium"}:
        factors.append("Electronic check payment")
        actions.append("Check for billing friction and offer convenient auto-pay alternatives.")

    if internet == "Fiber optic" and risk_category == "High" and monthly >= 85.0:
        factors.append("High-tier Fiber optic plan")
        actions.append("Verify network quality, service stability, and speed-to-price expectations.")

    if not actions:
        if risk_category == "High":
            factors.append("Elevated model churn probability")
            actions.append("Conduct proactive account review with a retention specialist.")
        elif risk_category == "Medium":
            factors.append("Moderate churn probability")
            actions.append("Monitor account engagement and include in periodic satisfaction outreach.")
        else:
            factors.append("Low predicted churn indicators")
            actions.append("Maintain standard account servicing; no urgent intervention indicated.")

    # Transparent priority assignment
    if risk_category == "High" and (monthly >= 70.0 or tenure <= 12 or probability_pct >= 78.0):
        priority = "Critical"
    elif risk_category == "High":
        priority = "High"
    elif risk_category == "Medium":
        priority = "Medium"
    else:
        priority = "Standard"

    return {
        "priority": priority,
        "contributing_factors": factors,
        "suggested_actions": actions,
        "primary_action": actions[0],
        "disclaimer": "Recommendation for human review only; not a guaranteed retention outcome.",
    }


def list_retention_insights(params: Dict[str, Any]) -> Dict[str, Any]:
    """Build filterable, prioritized retention action queue from dataset predictions."""
    df = get_dataset()

    risk_filter = str(params.get("risk_category", "all")).strip()
    priority_filter = str(params.get("priority", "all")).strip()
    search = str(params.get("search", "")).strip().lower()

    try:
        page = max(1, int(params.get("page", 1)))
    except ValueError:
        page = 1
    try:
        page_size = min(100, max(5, int(params.get("page_size", 20))))
    except ValueError:
        page_size = 20

    # Pre-filter by risk if specified for fast evaluation
    work_df = df.copy()
    if risk_filter and risk_filter.lower() != "all":
        work_df = work_df[work_df["risk_category"] == risk_filter]
    if search:
        work_df = work_df[
            work_df["customerID"].str.lower().str.contains(search, na=False)
            | work_df["Contract"].str.lower().str.contains(search, na=False)
            | work_df["PaymentMethod"].str.lower().str.contains(search, na=False)
        ]

    work_df = work_df.sort_values("predicted_churn_prob", ascending=False, na_position="last")

    # Summary counts across full dataset
    all_high = int((df["risk_category"] == "High").sum())
    all_med = int((df["risk_category"] == "Medium").sum())
    all_low = int((df["risk_category"] == "Low").sum())
    critical_mask = (df["risk_category"] == "High") & (
        (df["MonthlyCharges"] >= 70.0) | (df["tenure"] <= 12) | (df["predicted_churn_prob"] >= 78.0)
    )
    all_critical = int(critical_mask.sum())

    # Apply priority filter vectorized
    if priority_filter and priority_filter.lower() != "all":
        p_lower = priority_filter.lower()
        is_crit = (work_df["risk_category"] == "High") & (
            (work_df["MonthlyCharges"] >= 70.0)
            | (work_df["tenure"] <= 12)
            | (work_df["predicted_churn_prob"] >= 78.0)
        )
        if p_lower == "critical":
            work_df = work_df[is_crit]
        elif p_lower == "high":
            work_df = work_df[(work_df["risk_category"] == "High") & (~is_crit)]
        elif p_lower == "medium":
            work_df = work_df[work_df["risk_category"] == "Medium"]
        elif p_lower == "standard":
            work_df = work_df[work_df["risk_category"] == "Low"]

    total = int(len(work_df))
    total_pages = max(1, (total + page_size - 1) // page_size)
    page = min(page, total_pages)
    start = (page - 1) * page_size
    end = start + page_size

    rows: List[Dict[str, Any]] = []
    for _, r in work_df.iloc[start:end].iterrows():
        prob = float(r["predicted_churn_prob"]) if pd.notna(r["predicted_churn_prob"]) else 0.0
        risk = str(r["risk_category"])
        rec = build_retention_recommendation(r.to_dict(), prob, risk)
        rows.append(
            {
                "customer_id": str(r["customerID"]),
                "tenure": int(r["tenure"]),
                "contract": str(r["Contract"]),
                "monthly_charges": round(float(r["MonthlyCharges"]), 2),
                "payment_method": str(r["PaymentMethod"]),
                "predicted_churn_probability": round(prob, 2),
                "risk_category": risk,
                "historical_churn": str(r["Churn"]),
                "priority": rec["priority"],
                "contributing_factors": rec["contributing_factors"],
                "primary_action": rec["primary_action"],
                "suggested_actions": rec["suggested_actions"],
            }
        )

    return {
        "summary": {
            "critical_priority_count": all_critical,
            "high_risk_count": all_high,
            "medium_risk_count": all_med,
            "low_risk_count": all_low,
            "high_risk_monthly_charges": round(float(df[df["risk_category"] == "High"]["MonthlyCharges"].sum()), 2),
        },
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "results": rows,
        "note": (
            "Recommendations are transparent rule-based guidance for human review. "
            "The IBM Telco dataset does not contain retention campaign outcomes."
        ),
    }
