"""
Batch CSV upload validation, prediction, and persistence service.

Never silently discards invalid rows: returns exact row numbers and validation
messages alongside successfully scored predictions.
"""
from __future__ import annotations

import io
from typing import Any, Dict, List

import pandas as pd
from django.conf import settings

from src.data_utils import CATEGORICAL_OPTIONS, ID_COLUMN, MODEL_FEATURES
from src.drift import compute_batch_drift_report
from .. import model_loader
from ..models import BatchJob, PredictionRecord
from ..serializers import ChurnInputSerializer


def compute_csv_drift_only(uploaded_file) -> Dict[str, Any]:
    """Validate an uploaded CSV file and return its PSI drift report vs X_train."""
    filename = str(getattr(uploaded_file, "name", "upload.csv"))
    if not filename.lower().endswith(".csv"):
        raise ValueError("Invalid file type. Please upload a .csv file.")

    max_mb = int(getattr(settings, "MAX_BATCH_UPLOAD_MB", 5))
    max_rows = int(getattr(settings, "MAX_BATCH_ROWS", 5000))
    if getattr(uploaded_file, "size", 0) > max_mb * 1024 * 1024:
        raise ValueError(f"File exceeds maximum allowed size of {max_mb} MB.")

    raw_bytes = uploaded_file.read()
    if not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("File must be UTF-8 encoded CSV text.") from exc

    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    if df.empty:
        raise ValueError("CSV file contains headers but no customer rows.")
    if len(df) > max_rows:
        raise ValueError(f"CSV exceeds maximum allowed row limit of {max_rows} records.")

    df.columns = [c.strip() for c in df.columns]
    baseline = model_loader.load_json_artifact("training_baseline.json")
    report = compute_batch_drift_report(df, baseline)
    report["filename"] = filename
    return report


def process_batch_csv(uploaded_file) -> Dict[str, Any]:
    """
    Validate an uploaded CSV file, run batch predictions with the active Pipeline,
    persist summary + prediction records to SQLite, and return full structured result.
    """
    filename = str(getattr(uploaded_file, "name", "upload.csv"))
    if not filename.lower().endswith(".csv"):
        raise ValueError("Invalid file type. Please upload a .csv file.")

    max_mb = int(getattr(settings, "MAX_BATCH_UPLOAD_MB", 5))
    max_rows = int(getattr(settings, "MAX_BATCH_ROWS", 5000))

    size_bytes = getattr(uploaded_file, "size", 0)
    if size_bytes > max_mb * 1024 * 1024:
        raise ValueError(f"File exceeds maximum allowed size of {max_mb} MB.")

    raw_bytes = uploaded_file.read()
    if not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("File must be UTF-8 encoded CSV text.") from exc

    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except Exception as exc:
        raise ValueError(f"Unable to parse CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("CSV file contains headers but no customer rows.")

    if len(df) > max_rows:
        raise ValueError(f"CSV exceeds maximum allowed row limit of {max_rows} records.")

    df.columns = [c.strip() for c in df.columns]

    required_cols = [col for col in MODEL_FEATURES if col != "TotalCharges"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_cols)}")

    valid_rows: List[Dict[str, Any]] = []
    valid_meta: List[Dict[str, Any]] = []
    invalid_rows: List[Dict[str, Any]] = []

    for idx, raw_row in df.iterrows():
        csv_row_num = int(idx) + 2  # 1-indexed + header row
        payload: Dict[str, Any] = {}
        for col in MODEL_FEATURES:
            val = raw_row.get(col, "")
            val = val.strip() if isinstance(val, str) else val
            if col == "TotalCharges" and val == "":
                payload[col] = None
            else:
                payload[col] = val

        cid = str(raw_row.get(ID_COLUMN, "")).strip()
        if cid:
            payload[ID_COLUMN] = cid

        serializer = ChurnInputSerializer(data=payload)
        if not serializer.is_valid():
            flat_errors = []
            for field, msgs in serializer.errors.items():
                msg_str = "; ".join(str(m) for m in msgs) if isinstance(msgs, list) else str(msgs)
                flat_errors.append(f"{field}: {msg_str}")
            invalid_rows.append(
                {
                    "row_number": csv_row_num,
                    "customer_id": cid or f"Row {csv_row_num}",
                    "errors": flat_errors,
                }
            )
            continue

        validated = dict(serializer.validated_data)
        valid_meta.append({"row_number": csv_row_num, "customer_id": validated.get(ID_COLUMN, "") or f"Row {csv_row_num}"})
        valid_rows.append({col: validated[col] for col in MODEL_FEATURES})

    if not valid_rows:
        return {
            "batch_id": None,
            "filename": filename,
            "total_rows": int(len(df)),
            "processed_rows": 0,
            "failed_rows": len(invalid_rows),
            "summary": {
                "predicted_churners": 0,
                "predicted_non_churners": 0,
                "high_risk": 0,
                "medium_risk": 0,
                "low_risk": 0,
            },
            "results": [],
            "invalid_rows": invalid_rows[:100],
            "truncated_errors": len(invalid_rows) > 100,
        }

    input_df = pd.DataFrame(valid_rows)
    pred_out = model_loader.predict_dataframe(input_df)
    probs = pred_out["probabilities"]
    preds = pred_out["predictions"]
    risks = pred_out["risk_categories"]

    meta = model_loader.get_metadata()
    model_name = meta.get("model_name", "Unknown")
    model_version = meta.get("model_version", "unknown")
    threshold = model_loader.get_threshold()

    churners = int((preds == 1).sum())
    non_churners = int((preds == 0).sum())
    high_count = int((risks == "High").sum())
    med_count = int((risks == "Medium").sum())
    low_count = int((risks == "Low").sum())

    # Persist BatchJob summary
    job = BatchJob.objects.create(
        filename=filename[:255],
        total_rows=int(len(df)),
        processed_rows=len(valid_rows),
        failed_rows=len(invalid_rows),
        predicted_churners=churners,
        predicted_non_churners=non_churners,
        high_risk_count=high_count,
        medium_risk_count=med_count,
        low_risk_count=low_count,
        model_name=model_name,
        model_version=model_version,
        threshold_used=threshold,
        error_summary=invalid_rows[:50],
    )

    records_to_create: List[PredictionRecord] = []
    results: List[Dict[str, Any]] = []

    for i in range(len(valid_rows)):
        prob_pct = round(float(probs[i]) * 100.0, 2)
        pred_flag = bool(preds[i] == 1)
        risk = str(risks[i])
        cid = valid_meta[i]["customer_id"]
        row_data = valid_rows[i]

        records_to_create.append(
            PredictionRecord(
                customer_id=cid[:64],
                churn_probability=prob_pct,
                predicted_churn=pred_flag,
                risk_category=risk,
                prediction_type="batch",
                model_name=model_name,
                model_version=model_version,
                threshold_used=threshold,
                top_factors=[
                    f"Contract: {row_data['Contract']}",
                    f"Tenure: {row_data['tenure']} mo",
                ],
                batch_job=job,
            )
        )

        results.append(
            {
                "row_number": valid_meta[i]["row_number"],
                "customer_id": cid,
                "tenure": int(row_data["tenure"]),
                "contract": str(row_data["Contract"]),
                "monthly_charges": round(float(row_data["MonthlyCharges"]), 2),
                "total_charges": round(float(row_data["TotalCharges"]), 2),
                "payment_method": str(row_data["PaymentMethod"]),
                "internet_service": str(row_data["InternetService"]),
                "churn_probability": prob_pct,
                "predicted_churn": "Yes" if pred_flag else "No",
                "risk_category": risk,
            }
        )

    PredictionRecord.objects.bulk_create(records_to_create, batch_size=500)

    # Lightweight Data Drift report comparing raw uploaded batch against X_train baseline
    drift_report = None
    try:
        baseline = model_loader.load_json_artifact("training_baseline.json")
        if baseline:
            drift_report = compute_batch_drift_report(df, baseline)
    except Exception:
        drift_report = None

    return {
        "batch_id": str(job.batch_id),
        "filename": filename,
        "total_rows": int(len(df)),
        "processed_rows": len(valid_rows),
        "failed_rows": len(invalid_rows),
        "threshold_used": threshold,
        "model_name": model_name,
        "summary": {
            "predicted_churners": churners,
            "predicted_non_churners": non_churners,
            "high_risk": high_count,
            "medium_risk": med_count,
            "low_risk": low_count,
        },
        "results": results,
        "invalid_rows": invalid_rows[:100],
        "truncated_errors": len(invalid_rows) > 100,
        "drift_report": drift_report,
    }


def generate_csv_template() -> str:
    """Return a clean sample CSV template using valid categorical values."""
    headers = [ID_COLUMN] + MODEL_FEATURES
    sample_1 = [
        "SAMPLE-001", 0, 5, 79.85, 399.25,
        "Female", "No", "No", "Yes", "No",
        "Fiber optic", "No", "No", "No", "No",
        "No", "No", "Month-to-month", "Yes", "Electronic check",
    ]
    sample_2 = [
        "SAMPLE-002", 0, 48, 54.60, 2620.80,
        "Male", "Yes", "Yes", "Yes", "No",
        "DSL", "Yes", "Yes", "Yes", "Yes",
        "No", "No", "Two year", "No", "Bank transfer (automatic)",
    ]
    out_df = pd.DataFrame([sample_1, sample_2], columns=headers)
    return out_df.to_csv(index=False)


def get_valid_categories_summary() -> Dict[str, List[str]]:
    return dict(CATEGORICAL_OPTIONS)
