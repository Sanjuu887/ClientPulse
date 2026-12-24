"""
Shared dataset loading, schema validation, and cleaning utilities for ClientPulse.

Keeps raw dataset untouched while enforcing consistent schema validation and
missing-value coercion across offline training, evaluation, and Django inference.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_FEATURES: List[str] = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

MODEL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_RAW_COLUMNS: List[str] = [ID_COLUMN] + MODEL_FEATURES + [TARGET_COLUMN]

CATEGORICAL_OPTIONS: Dict[str, List[str]] = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

FEATURE_LABELS: Dict[str, str] = {
    "SeniorCitizen": "Senior Citizen",
    "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly Charges",
    "TotalCharges": "Total Charges",
    "gender": "Gender",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
}


def resolve_project_root() -> Path:
    """Return the repository root directory regardless of current working directory."""
    return Path(__file__).resolve().parent.parent


def validate_telco_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate that required Telco columns exist in the dataframe."""
    expected = REQUIRED_RAW_COLUMNS if require_target else MODEL_FEATURES
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def clean_feature_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize raw feature dtypes without fitting any statistical parameters.

    Handles whitespace strings in numeric columns (e.g. TotalCharges = ' ')
    and trims string whitespace in categorical columns. Safe to apply identically
    at both training and inference time without causing data leakage.
    """
    cleaned = df.copy()

    for col in NUMERIC_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(
                cleaned[col].astype(str).str.strip().replace("", pd.NA),
                errors="coerce",
            )

    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            series = cleaned[col]
            cleaned[col] = series.where(
                series.notna(),
                other=pd.NA,
            )
            mask = cleaned[col].notna()
            cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()
            cleaned.loc[cleaned[col] == "", col] = pd.NA

    return cleaned


def load_telco_data(
    csv_path: str | Path | None = None,
    drop_duplicate_ids: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Load and validate the raw IBM Telco Customer Churn CSV.

    Returns:
        Tuple of (cleaned dataframe with raw target intact, quality report dict).
    """
    path = Path(csv_path) if csv_path else resolve_project_root() / "data" / "telco_churn.csv"
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    raw_df = pd.read_csv(path, dtype={ID_COLUMN: str})
    validate_telco_schema(raw_df, require_target=True)

    raw_row_count = int(len(raw_df))
    duplicate_count = int(raw_df[ID_COLUMN].duplicated().sum())
    blank_total_charges = int(
        pd.to_numeric(
            raw_df["TotalCharges"].astype(str).str.strip().replace("", pd.NA),
            errors="coerce",
        ).isna().sum()
    )

    df = clean_feature_types(raw_df)
    df[ID_COLUMN] = df[ID_COLUMN].astype(str).str.strip()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip()

    if drop_duplicate_ids and duplicate_count > 0:
        df = df.drop_duplicates(subset=[ID_COLUMN], keep="first").reset_index(drop=True)

    valid_targets = {"Yes", "No"}
    invalid_target_count = int((~df[TARGET_COLUMN].isin(valid_targets)).sum())
    if invalid_target_count > 0:
        df = df[df[TARGET_COLUMN].isin(valid_targets)].reset_index(drop=True)

    # For customers with tenure == 0 and missing TotalCharges, leave as NaN so the
    # scikit-learn SimpleImputer handles it inside CV folds without leakage.
    quality_report: Dict[str, object] = {
        "dataset_path": str(path.name),
        "raw_rows": raw_row_count,
        "clean_rows": int(len(df)),
        "duplicate_ids_removed": duplicate_count if drop_duplicate_ids else 0,
        "invalid_target_rows_removed": invalid_target_count,
        "missing_total_charges_coerced": blank_total_charges,
        "missing_by_column": {
            col: int(df[col].isna().sum()) for col in MODEL_FEATURES if df[col].isna().sum() > 0
        },
        "churn_counts": {
            "No": int((df[TARGET_COLUMN] == "No").sum()),
            "Yes": int((df[TARGET_COLUMN] == "Yes").sum()),
        },
        "churn_rate_pct": round(float((df[TARGET_COLUMN] == "Yes").mean() * 100), 2),
        "feature_count": len(MODEL_FEATURES),
    }

    return df, quality_report
