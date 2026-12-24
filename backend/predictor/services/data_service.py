"""
Data loading, live model scoring, filtering, sorting, and pagination service
for the IBM Telco Customer Churn dataset.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data_utils import ID_COLUMN, MODEL_FEATURES, TARGET_COLUMN, load_telco_data
from .. import model_loader

logger = logging.getLogger("predictor")

_dataset_cache: Optional[pd.DataFrame] = None
_quality_report_cache: Dict[str, Any] = {}
_scored_model_key: Optional[str] = None


def _tenure_band(months: int) -> str:
    if months <= 12:
        return "0–12 mo"
    if months <= 24:
        return "13–24 mo"
    if months <= 48:
        return "25–48 mo"
    return "49–72 mo"


TENURE_BAND_ORDER = ["0–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"]


def get_dataset(force_reload: bool = False) -> pd.DataFrame:
    """
    Load the raw IBM Telco CSV once, validate it, attach live model predictions
    and optional K-Means cluster assignments, and cache in memory.
    """
    global _dataset_cache, _quality_report_cache, _scored_model_key

    current_model_key = (
        f"{model_loader.MODEL_LOADED}:"
        f"{model_loader.get_metadata().get('model_name', '')}:"
        f"{model_loader.get_metadata().get('training_date', '')}:"
        f"{model_loader.get_risk_thresholds()}"
    )

    if _dataset_cache is not None and not force_reload and _scored_model_key == current_model_key:
        return _dataset_cache

    df, report = load_telco_data(model_loader.DATASET_PATH)
    _quality_report_cache = report

    # Derived helper column for tenure band analytics
    df["tenure_band"] = df["tenure"].astype(int).apply(_tenure_band)

    # Display-friendly SeniorCitizen label
    df["SeniorCitizenLabel"] = np.where(df["SeniorCitizen"].fillna(0).astype(int) == 1, "Yes", "No")

    # Attach live model predictions (never fabricated or hardcoded)
    if model_loader.MODEL_LOADED:
        try:
            preds = model_loader.predict_dataframe(df)
            df["predicted_churn_prob"] = np.round(preds["probabilities"] * 100.0, 2)
            df["predicted_churn"] = np.where(preds["predictions"] == 1, "Yes", "No")
            df["risk_category"] = preds["risk_categories"]
        except Exception as exc:
            logger.error("Failed to score dataset with loaded model: %s", exc, exc_info=True)
            df["predicted_churn_prob"] = np.nan
            df["predicted_churn"] = "Unavailable"
            df["risk_category"] = "Unavailable"
    else:
        df["predicted_churn_prob"] = np.nan
        df["predicted_churn"] = "Unavailable"
        df["risk_category"] = "Unavailable"

    # Attach independent K-Means cluster IDs if segmentation artifact exists
    seg = model_loader.load_json_artifact("segmentation.json")
    cluster_map = seg.get("customer_cluster_map", {})
    profile_labels = {
        int(p["cluster_id"]): p["label"] for p in seg.get("profiles", [])
    }
    df["cluster_id"] = df[ID_COLUMN].map(cluster_map)
    df["cluster_label"] = df["cluster_id"].map(profile_labels).fillna("Unassigned")

    _dataset_cache = df
    _scored_model_key = current_model_key
    return df


def invalidate_cache() -> None:
    """Force reload on next dataset access."""
    global _dataset_cache, _scored_model_key
    _dataset_cache = None
    _scored_model_key = None


def get_quality_report() -> Dict[str, Any]:
    """Return dataset validation & quality report."""
    if not _quality_report_cache:
        get_dataset()
    return dict(_quality_report_cache)


def get_dataset_row_count() -> int:
    """Return number of clean customer records available."""
    try:
        return int(len(get_dataset()))
    except Exception:
        return 0


def apply_customer_filters(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    """Apply consistent query filters across Analytics, Explorer, and Retention."""
    filtered = df

    search = str(params.get("search", "")).strip()
    if search:
        mask = (
            filtered[ID_COLUMN].str.contains(search, case=False, na=False)
            | filtered["Contract"].astype(str).str.contains(search, case=False, na=False)
            | filtered["PaymentMethod"].astype(str).str.contains(search, case=False, na=False)
            | filtered["InternetService"].astype(str).str.contains(search, case=False, na=False)
        )
        filtered = filtered[mask]

    contract = str(params.get("contract", "")).strip()
    if contract and contract.lower() != "all":
        filtered = filtered[filtered["Contract"] == contract]

    payment_method = str(params.get("payment_method", "")).strip()
    if payment_method and payment_method.lower() != "all":
        filtered = filtered[filtered["PaymentMethod"] == payment_method]

    internet_service = str(params.get("internet_service", "")).strip()
    if internet_service and internet_service.lower() != "all":
        filtered = filtered[filtered["InternetService"] == internet_service]

    tenure_band = str(params.get("tenure_band", "")).strip()
    if tenure_band and tenure_band.lower() != "all":
        filtered = filtered[filtered["tenure_band"] == tenure_band]

    churn = str(params.get("churn", "")).strip()
    if churn and churn.lower() != "all":
        filtered = filtered[filtered[TARGET_COLUMN] == churn]

    risk_category = str(params.get("risk_category", "")).strip()
    if risk_category and risk_category.lower() != "all":
        filtered = filtered[filtered["risk_category"] == risk_category]

    min_tenure = params.get("min_tenure")
    if min_tenure not in (None, ""):
        try:
            filtered = filtered[filtered["tenure"] >= int(min_tenure)]
        except ValueError:
            pass

    max_tenure = params.get("max_tenure")
    if max_tenure not in (None, ""):
        try:
            filtered = filtered[filtered["tenure"] <= int(max_tenure)]
        except ValueError:
            pass

    min_charges = params.get("min_charges")
    if min_charges not in (None, ""):
        try:
            filtered = filtered[filtered["MonthlyCharges"] >= float(min_charges)]
        except ValueError:
            pass

    max_charges = params.get("max_charges")
    if max_charges not in (None, ""):
        try:
            filtered = filtered[filtered["MonthlyCharges"] <= float(max_charges)]
        except ValueError:
            pass

    return filtered


def _serialize_customer_row(row: pd.Series, include_all: bool = False) -> Dict[str, Any]:
    total_val = row["TotalCharges"]
    prob_val = row["predicted_churn_prob"]
    cid_val = row["cluster_id"]

    item: Dict[str, Any] = {
        "customer_id": str(row[ID_COLUMN]),
        "gender": str(row["gender"]),
        "senior_citizen": str(row["SeniorCitizenLabel"]),
        "partner": str(row["Partner"]),
        "dependents": str(row["Dependents"]),
        "tenure": int(row["tenure"]),
        "tenure_band": str(row["tenure_band"]),
        "phone_service": str(row["PhoneService"]),
        "internet_service": str(row["InternetService"]),
        "contract": str(row["Contract"]),
        "payment_method": str(row["PaymentMethod"]),
        "monthly_charges": round(float(row["MonthlyCharges"]), 2),
        "total_charges": round(float(total_val), 2) if pd.notna(total_val) else None,
        "historical_churn": str(row[TARGET_COLUMN]),
        "predicted_churn": str(row["predicted_churn"]),
        "predicted_churn_probability": round(float(prob_val), 2) if pd.notna(prob_val) else None,
        "risk_category": str(row["risk_category"]),
        "cluster_id": int(cid_val) if pd.notna(cid_val) else None,
        "cluster_label": str(row["cluster_label"]),
    }

    if include_all:
        item["attributes"] = {
            "customerID": str(row[ID_COLUMN]),
            "gender": str(row["gender"]),
            "SeniorCitizen": int(row["SeniorCitizen"]),
            "Partner": str(row["Partner"]),
            "Dependents": str(row["Dependents"]),
            "tenure": int(row["tenure"]),
            "PhoneService": str(row["PhoneService"]),
            "MultipleLines": str(row["MultipleLines"]),
            "InternetService": str(row["InternetService"]),
            "OnlineSecurity": str(row["OnlineSecurity"]),
            "OnlineBackup": str(row["OnlineBackup"]),
            "DeviceProtection": str(row["DeviceProtection"]),
            "TechSupport": str(row["TechSupport"]),
            "StreamingTV": str(row["StreamingTV"]),
            "StreamingMovies": str(row["StreamingMovies"]),
            "Contract": str(row["Contract"]),
            "PaperlessBilling": str(row["PaperlessBilling"]),
            "PaymentMethod": str(row["PaymentMethod"]),
            "MonthlyCharges": round(float(row["MonthlyCharges"]), 2),
            "TotalCharges": round(float(total_val), 2) if pd.notna(total_val) else None,
        }

    return item


def get_filter_options() -> Dict[str, List[str]]:
    """Return actual distinct values available for UI filters."""
    df = get_dataset()
    return {
        "contracts": sorted(df["Contract"].dropna().astype(str).unique().tolist()),
        "payment_methods": sorted(df["PaymentMethod"].dropna().astype(str).unique().tolist()),
        "internet_services": sorted(df["InternetService"].dropna().astype(str).unique().tolist()),
        "tenure_bands": TENURE_BAND_ORDER,
        "churn_statuses": ["No", "Yes"],
        "risk_categories": ["High", "Medium", "Low"],
    }


def list_customers(params: Dict[str, Any]) -> Dict[str, Any]:
    """Return paginated, filtered, sorted customer records."""
    df = get_dataset()
    filtered = apply_customer_filters(df, params)

    sort_map = {
        "customer_id": ID_COLUMN,
        "tenure": "tenure",
        "monthly_charges": "MonthlyCharges",
        "total_charges": "TotalCharges",
        "contract": "Contract",
        "historical_churn": TARGET_COLUMN,
        "risk_probability": "predicted_churn_prob",
    }
    sort_by = sort_map.get(str(params.get("sort_by", "risk_probability")), "predicted_churn_prob")
    sort_dir = str(params.get("sort_dir", "desc")).lower() == "asc"

    filtered = filtered.sort_values(by=sort_by, ascending=sort_dir, na_position="last")

    try:
        page = max(1, int(params.get("page", 1)))
    except ValueError:
        page = 1
    try:
        page_size = min(100, max(5, int(params.get("page_size", 20))))
    except ValueError:
        page_size = 20

    total = int(len(filtered))
    total_pages = max(1, (total + page_size - 1) // page_size)
    page = min(page, total_pages)
    start = (page - 1) * page_size
    end = start + page_size

    rows = [_serialize_customer_row(row, include_all=False) for _, row in filtered.iloc[start:end].iterrows()]

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "results": rows,
        "filter_options": get_filter_options(),
    }


def get_customer_by_id(customer_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame]]:
    """Lookup a single customer by exact customerID (case-insensitive)."""
    df = get_dataset()
    matches = df[df[ID_COLUMN].str.upper() == customer_id.strip().upper()]
    if matches.empty:
        return None, None
    row = matches.iloc[0]
    row_df = matches.iloc[[0]][MODEL_FEATURES].copy()
    return _serialize_customer_row(row, include_all=True), row_df
