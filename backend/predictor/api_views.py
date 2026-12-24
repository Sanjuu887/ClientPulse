"""
REST API views for all ClientPulse modules.
"""
from __future__ import annotations

import csv
import io
import logging
import uuid

import pandas as pd
from django.conf import settings
from django.db.models import Q
from django.http import HttpResponse
from rest_framework import status
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.response import Response

from src.data_utils import CATEGORICAL_OPTIONS, MODEL_FEATURES
from . import model_loader
from .models import BatchJob, PredictionRecord
from .serializers import ChurnInputSerializer
from .services import (
    analytics_service,
    batch_service,
    data_service,
    explainability_service,
    retention_service,
    roi_service,
)

logger = logging.getLogger("predictor")


# =============================================================================
# MODULE 01 — CUSTOMER ANALYTICS DASHBOARD
# =============================================================================

@api_view(["GET"])
def analytics_overview(request):
    """Return dynamic KPIs and chart data for the filtered customer cohort."""
    try:
        data = analytics_service.compute_overview_analytics(request.query_params.dict())
        return Response(data, status=status.HTTP_200_OK)
    except Exception as exc:
        logger.error("Analytics overview error: %s", exc, exc_info=True)
        return Response({"error": "Failed to compute dashboard analytics."}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# =============================================================================
# MODULE 02 — CUSTOMER EXPLORER
# =============================================================================

@api_view(["GET"])
def customers_list(request):
    """Return paginated, searchable, filterable, sortable customer records."""
    try:
        data = data_service.list_customers(request.query_params.dict())
        return Response(data, status=status.HTTP_200_OK)
    except Exception as exc:
        logger.error("Customer list error: %s", exc, exc_info=True)
        return Response({"error": "Failed to load customers."}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(["GET"])
def customer_detail(request, customer_id: str):
    """Return detailed profile, live prediction, explanation, and retention guidance."""
    customer, row_df = data_service.get_customer_by_id(customer_id)
    if customer is None or row_df is None:
        return Response({"error": f"Customer '{customer_id}' not found."}, status=status.HTTP_404_NOT_FOUND)

    explanation = explainability_service.explain_customer_input(row_df, top_n=10)
    prob_pct = customer.get("predicted_churn_probability") or 0.0
    risk_cat = customer.get("risk_category") or "Low"
    retention = retention_service.build_retention_recommendation(
        customer.get("attributes", {}), prob_pct, risk_cat
    )

    return Response(
        {
            "customer": customer,
            "explanation": explanation,
            "retention": retention,
            "model_name": model_loader.get_metadata().get("model_name", "Unknown"),
            "threshold_used": model_loader.get_threshold(),
        },
        status=status.HTTP_200_OK,
    )


# =============================================================================
# MODULE 03 — INDIVIDUAL CHURN PREDICTION
# =============================================================================

def _build_business_interpretation(prob_pct: float, pred_label: str, risk_cat: str, threshold_pct: float) -> str:
    if risk_cat == "High":
        return (
            f"A predicted churn probability of {prob_pct:.1f}% means the model estimates a relatively "
            f"high likelihood of churn for a customer with these characteristics (above the active "
            f"{threshold_pct:.0f}% alert cutoff). It is not a guarantee that the customer will leave; "
            f"review the contributing factors below before taking action."
        )
    if risk_cat == "Medium":
        return (
            f"A predicted churn probability of {prob_pct:.1f}% places this customer in the Medium risk tier "
            f"(model label: {pred_label}). Some characteristics resemble past churners, so monitoring "
            f"or proactive check-in is recommended. This estimate is not a guarantee."
        )
    return (
        f"A predicted churn probability of {prob_pct:.1f}% means the model estimates a relatively low "
        f"likelihood of churn — this profile resembles historically retained customers. "
        f"Predictions are probabilistic estimates, not guarantees."
    )


@api_view(["POST"])
@parser_classes([JSONParser])
def predict_churn(request):
    """
    Generate an individual churn prediction with risk tiering, SHAP/attribution
    explanations, rule-based retention guidance, and SQLite history persistence.
    Does not log raw customer payloads or PII.
    """
    request_id = str(uuid.uuid4())[:8]

    if not model_loader.MODEL_LOADED:
        logger.error("[%s] Prediction rejected: model not loaded", request_id)
        return Response(
            {"error": "Service temporarily unavailable. Model not loaded.", "request_id": request_id},
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    serializer = ChurnInputSerializer(data=request.data)
    if not serializer.is_valid():
        logger.warning("[%s] Prediction validation failed (%d fields)", request_id, len(serializer.errors))
        return Response(
            {"error": "Invalid customer input.", "details": serializer.errors, "request_id": request_id},
            status=status.HTTP_400_BAD_REQUEST,
        )

    data = serializer.validated_data
    customer_id = str(data.get("customerID", "")).strip()

    try:
        feature_row = {col: data[col] for col in MODEL_FEATURES}
        row_df = pd.DataFrame([feature_row])

        pred_out = model_loader.predict_dataframe(row_df)
        prob_01 = float(pred_out["probabilities"][0])
        prob_pct = round(prob_01 * 100.0, 2)
        pred_int = int(pred_out["predictions"][0])
        pred_label = "Yes" if pred_int == 1 else "No"
        risk_category = str(pred_out["risk_categories"][0])
        threshold = model_loader.get_threshold()

        explanation = explainability_service.explain_customer_input(row_df, top_n=10)
        retention = retention_service.build_retention_recommendation(feature_row, prob_pct, risk_category)
        top_factors = [item["label"] for item in explanation.get("contributions", [])[:3]]

        meta = model_loader.get_metadata()
        record = PredictionRecord.objects.create(
            request_id=request_id,
            customer_id=customer_id[:64],
            churn_probability=prob_pct,
            predicted_churn=(pred_int == 1),
            risk_category=risk_category,
            prediction_type="individual",
            model_name=meta.get("model_name", "Unknown"),
            model_version=meta.get("model_version", "unknown"),
            threshold_used=threshold,
            top_factors=top_factors,
        )

        logger.info(
            "[%s] Prediction completed | prediction_id=%s | class=%s | prob=%.2f%% | risk=%s",
            request_id,
            str(record.prediction_id)[:8],
            pred_label,
            prob_pct,
            risk_category,
        )

        return Response(
            {
                "prediction_id": str(record.prediction_id),
                "request_id": request_id,
                "customer_id": customer_id or None,
                "churn_prediction": pred_label,
                "churn_probability": prob_pct,
                "risk_category": risk_category,
                "threshold_used": round(threshold * 100.0, 1),
                "risk_thresholds": {
                    "low_max": round(model_loader.get_risk_thresholds()["low_max"] * 100.0, 1),
                    "medium_max": round(model_loader.get_risk_thresholds()["medium_max"] * 100.0, 1),
                },
                "top_factors": top_factors,
                "explanation": explanation,
                "business_interpretation": _build_business_interpretation(
                    prob_pct, pred_label, risk_category, threshold * 100.0
                ),
                "retention": retention,
                "model_name": meta.get("model_name", "Unknown"),
                "model_version": meta.get("model_version", "unknown"),
            },
            status=status.HTTP_200_OK,
        )

    except Exception as exc:
        logger.error("[%s] Prediction failed: %s", request_id, exc, exc_info=True)
        return Response(
            {"error": "Internal server error while generating prediction.", "request_id": request_id},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


# =============================================================================
# MODULE 04 — RISK INTELLIGENCE & EXPLAINABILITY
# =============================================================================

@api_view(["GET"])
def explainability_overview(request):
    """Return global feature importance, SHAP summary, and factor comparisons."""
    try:
        return Response(explainability_service.get_global_explainability_overview(), status=status.HTTP_200_OK)
    except Exception as exc:
        logger.error("Explainability overview error: %s", exc, exc_info=True)
        return Response({"error": "Failed to load explainability data."}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# =============================================================================
# MODULE 05 — MODEL PERFORMANCE LAB
# =============================================================================

@api_view(["GET"])
def model_performance(request):
    """Return actual cross-validation, test metrics, curves, and metadata."""
    comparison = model_loader.load_json_artifact("model_comparison.json")
    metadata = model_loader.get_metadata() or model_loader.load_json_artifact("model_metadata.json")
    if not comparison:
        return Response(
            {"error": "Model evaluation artifacts not found. Run python src/main.py to generate them."},
            status=status.HTTP_404_NOT_FOUND,
        )
    return Response(
        {
            "comparison": comparison,
            "metadata": metadata,
            "risk_thresholds": model_loader.get_risk_thresholds(),
        },
        status=status.HTTP_200_OK,
    )


@api_view(["GET"])
def model_calibration(request):
    """Return raw vs Sigmoid vs Isotonic calibration metrics on held-out test set."""
    adv = model_loader.load_json_artifact("advanced_evaluation.json")
    cal = adv.get("calibration")
    if not cal:
        return Response(
            {"error": "Calibration artifact not found. Run python src/advanced_ml.py first."},
            status=status.HTTP_404_NOT_FOUND,
        )
    return Response(
        {
            "model_name": adv.get("model_name", "XGBoost"),
            "evaluation_dataset": adv.get("evaluation_dataset", ""),
            "evaluation_rows": adv.get("evaluation_rows", 0),
            "calibration": cal,
        },
        status=status.HTTP_200_OK,
    )


@api_view(["GET"])
def model_lift_gains(request):
    """Return Lift and Cumulative Gains decile analysis on held-out test set."""
    adv = model_loader.load_json_artifact("advanced_evaluation.json")
    lg = adv.get("lift_and_gains")
    if not lg:
        return Response(
            {"error": "Lift/gains artifact not found. Run python src/advanced_ml.py first."},
            status=status.HTTP_404_NOT_FOUND,
        )
    return Response(lg, status=status.HTTP_200_OK)


@api_view(["GET", "POST"])
def model_roi_simulator(request):
    """Simulate Business Impact & ROI across thresholds 0.05..0.95."""
    params = request.data if request.method == "POST" and isinstance(request.data, dict) else request.query_params.dict()
    try:
        data = roi_service.simulate_roi(params)
        return Response(data, status=status.HTTP_200_OK)
    except FileNotFoundError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_404_NOT_FOUND)
    except Exception as exc:
        logger.error("ROI simulator error: %s", exc, exc_info=True)
        return Response({"error": "Failed to run ROI simulation."}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(["POST"])
@parser_classes([MultiPartParser, FormParser])
def batch_drift_report(request):
    """Upload a CSV and inspect PSI data drift against the training baseline."""
    uploaded = request.FILES.get("file")
    if not uploaded:
        return Response(
            {"error": "Please attach a CSV file using the 'file' field."},
            status=status.HTTP_400_BAD_REQUEST,
        )
    try:
        report = batch_service.compute_csv_drift_only(uploaded)
        return Response(report, status=status.HTTP_200_OK)
    except ValueError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
    except Exception as exc:
        logger.error("Batch drift calculation error: %s", exc, exc_info=True)
        return Response({"error": "Internal error calculating data drift report."}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(["GET"])
def retention_uplift_summary(request):
    """Return clearly labeled SIMULATED T-Learner uplift experiment summary."""
    uplift = model_loader.load_json_artifact("uplift_summary.json")
    if not uplift:
        return Response(
            {"error": "Uplift artifact not found. Run python src/uplift_model.py first."},
            status=status.HTTP_404_NOT_FOUND,
        )
    return Response(uplift, status=status.HTTP_200_OK)


# =============================================================================
# MODULE 06 — CUSTOMER SEGMENTATION
# =============================================================================

@api_view(["GET"])
def customer_segments(request):
    """Return K-Means Elbow/Silhouette evaluations, profiles, and scatter data."""
    seg = model_loader.load_json_artifact("segmentation.json")
    if not seg:
        return Response(
            {"error": "Segmentation artifact not found. Run python src/main.py to generate it."},
            status=status.HTTP_404_NOT_FOUND,
        )
    public_seg = {k: v for k, v in seg.items() if k != "customer_cluster_map"}
    return Response(public_seg, status=status.HTTP_200_OK)


# =============================================================================
# MODULE 07 — RETENTION INSIGHTS
# =============================================================================

@api_view(["GET"])
def retention_insights(request):
    """Return prioritized rule-based retention recommendations."""
    try:
        data = retention_service.list_retention_insights(request.query_params.dict())
        return Response(data, status=status.HTTP_200_OK)
    except Exception as exc:
        logger.error("Retention insights error: %s", exc, exc_info=True)
        return Response({"error": "Failed to generate retention insights."}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(["GET"])
def retention_export_csv(request):
    """Export filtered retention recommendations as CSV."""
    params = request.query_params.dict()
    params["page"] = 1
    params["page_size"] = 100
    # Gather up to 5000 rows directly from dataset
    df = data_service.get_dataset().copy()
    risk_filter = str(params.get("risk_category", "all")).strip()
    if risk_filter and risk_filter.lower() != "all":
        df = df[df["risk_category"] == risk_filter]
    df = df.sort_values("predicted_churn_prob", ascending=False).head(1500)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "CustomerID", "Tenure", "Contract", "MonthlyCharges", "PaymentMethod",
        "PredictedChurnProbPct", "RiskCategory", "Priority", "ContributingFactors",
        "PrimarySuggestedAction",
    ])
    for _, r in df.iterrows():
        prob = float(r["predicted_churn_prob"]) if pd.notna(r["predicted_churn_prob"]) else 0.0
        risk = str(r["risk_category"])
        rec = retention_service.build_retention_recommendation(r.to_dict(), prob, risk)
        prio_filter = str(params.get("priority", "all")).strip()
        if prio_filter and prio_filter.lower() != "all" and rec["priority"].lower() != prio_filter.lower():
            continue
        writer.writerow([
            r["customerID"], int(r["tenure"]), r["Contract"], f"{float(r['MonthlyCharges']):.2f}",
            r["PaymentMethod"], f"{prob:.2f}", risk, rec["priority"],
            "; ".join(rec["contributing_factors"]), rec["primary_action"],
        ])

    response = HttpResponse(output.getvalue(), content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="clientpulse_retention_insights.csv"'
    return response


# =============================================================================
# MODULE 08 — BATCH PREDICTION & PREDICTION HISTORY
# =============================================================================

@api_view(["POST"])
@parser_classes([MultiPartParser, FormParser])
def batch_predict(request):
    """Upload a CSV file, validate every row, predict, and persist results."""
    if not model_loader.MODEL_LOADED:
        return Response(
            {"error": "Service temporarily unavailable. Model not loaded."},
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    uploaded = request.FILES.get("file")
    if not uploaded:
        return Response(
            {"error": "Please attach a CSV file using the 'file' field."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    try:
        result = batch_service.process_batch_csv(uploaded)
        return Response(result, status=status.HTTP_200_OK)
    except ValueError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
    except Exception as exc:
        logger.error("Batch prediction failed: %s", exc, exc_info=True)
        return Response({"error": "Internal error processing batch CSV."}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(["GET"])
def batch_template_csv(request):
    """Download a sample CSV template matching the trained pipeline schema."""
    csv_text = batch_service.generate_csv_template()
    response = HttpResponse(csv_text, content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="clientpulse_batch_template.csv"'
    return response


@api_view(["GET"])
def batch_jobs_list(request):
    """Return recent batch prediction job summaries."""
    jobs = BatchJob.objects.all()[:25]
    data = [
        {
            "batch_id": str(j.batch_id),
            "filename": j.filename,
            "created_at": j.created_at.isoformat(),
            "total_rows": j.total_rows,
            "processed_rows": j.processed_rows,
            "failed_rows": j.failed_rows,
            "predicted_churners": j.predicted_churners,
            "predicted_non_churners": j.predicted_non_churners,
            "high_risk_count": j.high_risk_count,
            "medium_risk_count": j.medium_risk_count,
            "low_risk_count": j.low_risk_count,
            "model_name": j.model_name,
        }
        for j in jobs
    ]
    return Response({"jobs": data}, status=status.HTTP_200_OK)


def _filtered_history_qs(params):
    qs = PredictionRecord.objects.all()

    search = str(params.get("search", "")).strip()
    if search:
        qs = qs.filter(
            Q(customer_id__icontains=search)
            | Q(prediction_id__icontains=search)
            | Q(request_id__icontains=search)
        )

    pred_type = str(params.get("prediction_type", "")).strip()
    if pred_type and pred_type.lower() != "all":
        qs = qs.filter(prediction_type=pred_type.lower())

    risk = str(params.get("risk_category", "")).strip()
    if risk and risk.lower() != "all":
        qs = qs.filter(risk_category=risk)

    predicted_churn = str(params.get("predicted_churn", "")).strip().lower()
    if predicted_churn == "yes":
        qs = qs.filter(predicted_churn=True)
    elif predicted_churn == "no":
        qs = qs.filter(predicted_churn=False)

    sort_map = {
        "created_at": "created_at",
        "churn_probability": "churn_probability",
        "risk_category": "risk_category",
        "customer_id": "customer_id",
        "prediction_type": "prediction_type",
    }
    sort_field = sort_map.get(str(params.get("sort_by", "created_at")), "created_at")
    sort_dir = str(params.get("sort_dir", "desc")).lower()
    order_expr = sort_field if sort_dir == "asc" else f"-{sort_field}"
    return qs.order_by(order_expr)


@api_view(["GET"])
def prediction_history_list(request):
    """Return paginated, searchable, filterable prediction history."""
    params = request.query_params.dict()
    qs = _filtered_history_qs(params)

    try:
        page = max(1, int(params.get("page", 1)))
    except ValueError:
        page = 1
    try:
        page_size = min(100, max(5, int(params.get("page_size", 20))))
    except ValueError:
        page_size = 20

    total = qs.count()
    total_pages = max(1, (total + page_size - 1) // page_size)
    page = min(page, total_pages)
    start = (page - 1) * page_size
    end = start + page_size

    rows = [
        {
            "prediction_id": str(rec.prediction_id),
            "request_id": rec.request_id,
            "customer_id": rec.customer_id or "—",
            "created_at": rec.created_at.isoformat(),
            "churn_probability": round(rec.churn_probability, 2),
            "predicted_churn": "Yes" if rec.predicted_churn else "No",
            "risk_category": rec.risk_category,
            "prediction_type": rec.prediction_type,
            "model_name": rec.model_name,
            "model_version": rec.model_version,
            "threshold_used": rec.threshold_used,
            "top_factors": rec.top_factors,
            "batch_id": str(rec.batch_job.batch_id) if rec.batch_job_id else None,
        }
        for rec in qs[start:end]
    ]

    summary = {
        "total_records": PredictionRecord.objects.count(),
        "individual_count": PredictionRecord.objects.filter(prediction_type="individual").count(),
        "batch_count": PredictionRecord.objects.filter(prediction_type="batch").count(),
        "high_risk_count": PredictionRecord.objects.filter(risk_category="High").count(),
    }

    return Response(
        {
            "summary": summary,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "results": rows,
        },
        status=status.HTTP_200_OK,
    )


@api_view(["GET"])
def prediction_history_detail(request, prediction_id: str):
    """Return details for a single persisted prediction record."""
    try:
        rec = PredictionRecord.objects.get(prediction_id=prediction_id)
    except (PredictionRecord.DoesNotExist, ValueError):
        return Response({"error": "Prediction record not found."}, status=status.HTTP_404_NOT_FOUND)

    return Response(
        {
            "prediction_id": str(rec.prediction_id),
            "request_id": rec.request_id,
            "customer_id": rec.customer_id or "—",
            "created_at": rec.created_at.isoformat(),
            "churn_probability": round(rec.churn_probability, 2),
            "predicted_churn": "Yes" if rec.predicted_churn else "No",
            "risk_category": rec.risk_category,
            "prediction_type": rec.prediction_type,
            "model_name": rec.model_name,
            "model_version": rec.model_version,
            "threshold_used": rec.threshold_used,
            "top_factors": rec.top_factors,
            "batch_id": str(rec.batch_job.batch_id) if rec.batch_job_id else None,
        },
        status=status.HTTP_200_OK,
    )


@api_view(["GET"])
def prediction_history_export_csv(request):
    """Export filtered prediction history to CSV."""
    qs = _filtered_history_qs(request.query_params.dict())[:5000]
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "PredictionID", "CustomerID", "TimestampUTC", "ChurnProbabilityPct",
        "PredictedChurn", "RiskCategory", "PredictionType", "ModelName",
        "ModelVersion", "ThresholdUsed", "TopFactors",
    ])
    for rec in qs:
        writer.writerow([
            str(rec.prediction_id),
            rec.customer_id or "",
            rec.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            f"{rec.churn_probability:.2f}",
            "Yes" if rec.predicted_churn else "No",
            rec.risk_category,
            rec.prediction_type,
            rec.model_name,
            rec.model_version,
            rec.threshold_used,
            "; ".join(rec.top_factors or []),
        ])
    response = HttpResponse(output.getvalue(), content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="clientpulse_prediction_history.csv"'
    return response


# =============================================================================
# SYSTEM SETTINGS & METADATA
# =============================================================================

@api_view(["GET"])
def system_settings_api(request):
    """Return active model metadata, risk thresholds, dataset report, and options."""
    meta = model_loader.get_metadata()
    return Response(
        {
            "app_name": "ClientPulse",
            "full_name": "ClientPulse – Customer Churn Prediction & Retention Intelligence Platform",
            "model_loaded": model_loader.MODEL_LOADED,
            "model_metadata": meta,
            "risk_thresholds": model_loader.get_risk_thresholds(),
            "batch_limits": {
                "max_upload_mb": getattr(settings, "MAX_BATCH_UPLOAD_MB", 5),
                "max_rows": getattr(settings, "MAX_BATCH_ROWS", 5000),
            },
            "dataset_report": data_service.get_quality_report(),
            "categorical_options": CATEGORICAL_OPTIONS,
            "limitations": [
                "IBM Telco Customer Churn is a static historical snapshot (7,043 records), not a real-time feed.",
                "Predictions are probabilistic risk estimates, not guaranteed churn outcomes.",
                "Retention suggestions are rule-based guidance for human review; the dataset contains no campaign outcome labels.",
                "Estimated high-risk monthly charges reflect current monthly billing associated with flagged accounts, not guaranteed lost revenue.",
            ],
        },
        status=status.HTTP_200_OK,
    )
