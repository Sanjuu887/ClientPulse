"""
HTML template views for all ClientPulse platform pages.
"""
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie

from src.data_utils import CATEGORICAL_OPTIONS
from . import model_loader


def _base_context(active_page: str, page_title: str, page_subtitle: str) -> dict:
    meta = model_loader.get_metadata()
    return {
        "active_page": active_page,
        "page_title": page_title,
        "page_subtitle": page_subtitle,
        "model_loaded": model_loader.MODEL_LOADED,
        "model_name": meta.get("model_name", "Unavailable"),
        "model_version": meta.get("model_version", "—"),
        "risk_thresholds": model_loader.get_risk_thresholds(),
    }


@ensure_csrf_cookie
def home(request):
    """Module 01 — Customer Analytics Overview Dashboard."""
    ctx = _base_context(
        "overview",
        "Customer Analytics Overview",
        "Historical IBM Telco churn insights paired with live model-predicted risk tiers.",
    )
    return render(request, "pages/overview.html", ctx)


@ensure_csrf_cookie
def customers_page(request):
    """Module 02 — Customer Explorer."""
    ctx = _base_context(
        "customers",
        "Customer Explorer",
        "Search, filter, sort, and inspect real customer records alongside live churn scores.",
    )
    return render(request, "pages/customers.html", ctx)


@ensure_csrf_cookie
def prediction_page(request):
    """Module 03 — Individual Churn Prediction Workspace."""
    ctx = _base_context(
        "predict",
        "Individual Churn Prediction",
        "Estimate customer churn risk with probability breakdown, SHAP drivers, and retention actions.",
    )
    ctx["options"] = CATEGORICAL_OPTIONS
    return render(request, "pages/predict.html", ctx)


@ensure_csrf_cookie
def batch_page(request):
    """Module 08a — Batch CSV Prediction."""
    ctx = _base_context(
        "batch",
        "Batch Analysis",
        "Upload a customer CSV to validate rows, generate bulk churn predictions, and export results.",
    )
    return render(request, "pages/batch.html", ctx)


@ensure_csrf_cookie
def risk_intelligence_page(request):
    """Module 04 — Churn Risk Intelligence & Explainability."""
    ctx = _base_context(
        "risk",
        "Risk Intelligence & Explainability",
        "Global SHAP feature importance, driver comparisons, and individual prediction explanations.",
    )
    return render(request, "pages/risk_intelligence.html", ctx)


@ensure_csrf_cookie
def segments_page(request):
    """Module 06 — Customer Segmentation."""
    ctx = _base_context(
        "segments",
        "Customer Segments",
        "Independent K-Means clustering evaluated with Elbow and Silhouette diagnostics.",
    )
    return render(request, "pages/segments.html", ctx)


@ensure_csrf_cookie
def models_page(request):
    """Module 05 — ML Model Performance Lab."""
    ctx = _base_context(
        "models",
        "Model Performance Lab",
        "Cross-validation benchmarks, ROC/PR curves, confusion matrices, and threshold tuning.",
    )
    return render(request, "pages/models.html", ctx)


@ensure_csrf_cookie
def retention_page(request):
    """Module 07 — Retention Insights."""
    ctx = _base_context(
        "retention",
        "Retention Insights",
        "Prioritized, transparent rule-based actions for customers flagged as elevated churn risk.",
    )
    return render(request, "pages/retention.html", ctx)


@ensure_csrf_cookie
def history_page(request):
    """Module 08b — Prediction History."""
    ctx = _base_context(
        "history",
        "Prediction History",
        "Searchable SQLite audit log of individual and batch churn prediction requests.",
    )
    return render(request, "pages/history.html", ctx)


@ensure_csrf_cookie
def settings_page(request):
    """Platform Configuration, Model Metadata & Data Governance."""
    ctx = _base_context(
        "settings",
        "Settings & System Info",
        "Active model artifact metadata, risk tier configuration, dataset report, and limitations.",
    )
    return render(request, "pages/settings.html", ctx)


@ensure_csrf_cookie
def project_guide_page(request):
    """Full-width section-based ClientPulse technical documentation workspace."""
    from .services import analytics_service, data_service, roi_service

    meta = model_loader.get_metadata()
    comparison = model_loader.load_json_artifact("model_comparison.json")
    adv = model_loader.load_json_artifact("advanced_evaluation.json")
    seg = model_loader.load_json_artifact("segmentation.json")
    exp = model_loader.load_json_artifact("explainability.json")
    uplift = model_loader.load_json_artifact("uplift_summary.json")
    quality = data_service.get_quality_report()
    overview = analytics_service.compute_overview_analytics({})
    roi = roi_service.simulate_roi(
        {"offer_cost": 25, "contact_cost": 5, "success_rate_pct": 25, "remaining_tenure": 12}
    )

    ctx = _base_context(
        "guide",
        "ClientPulse Documentation",
        "Technical and product documentation for the Customer Churn Prediction & Retention Intelligence Platform.",
    )
    ctx.update(
        {
            "meta": meta,
            "overview_kpis": overview.get("kpis", {}),
            "comparison_models": sorted(
                (comparison.get("models") or {}).values(),
                key=lambda m: m.get("selection_score", 0),
                reverse=True,
            ),
            "calibration": (adv.get("calibration") or {}).get("methods", {}),
            "lift_highlights": (adv.get("lift_and_gains") or {}).get("highlights", {}),
            "lift_deciles": (adv.get("lift_and_gains") or {}).get("deciles", []),
            "seg": seg,
            "exp_top": (exp.get("global_importance") or [])[:8],
            "exp_method": exp.get("method", "SHAP TreeExplainer"),
            "uplift": uplift,
            "quality": quality,
            "roi": roi,
            "roi_opt_profit_fmt": f"${roi['optimal_business']['net_profit']:,.0f}",
            "roi_curr_profit_fmt": f"${roi['current_operating']['net_profit']:,.0f}",
            "hr_charges_fmt": f"${overview.get('kpis', {}).get('estimated_high_risk_monthly_charges', 0):,.0f}",
        }
    )
    return render(request, "pages/guide.html", ctx)
