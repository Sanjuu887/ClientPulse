"""URL routing for ClientPulse web pages and REST API endpoints."""
from django.urls import path

from . import api_views, health, views

urlpatterns = [
    # Web Application Pages (all 10 sidebar items)
    path("", views.home, name="home"),
    path("customers/", views.customers_page, name="customers"),
    path("predict-ui/", views.prediction_page, name="predict_ui"),
    path("batch/", views.batch_page, name="batch"),
    path("risk-intelligence/", views.risk_intelligence_page, name="risk_intelligence"),
    path("segments/", views.segments_page, name="segments"),
    path("models/", views.models_page, name="models"),
    path("retention/", views.retention_page, name="retention"),
    path("history/", views.history_page, name="history"),
    path("settings/", views.settings_page, name="settings"),
    path("guide/", views.project_guide_page, name="guide"),

    # Backwards-compatible root endpoints
    path("health/", health.health_check, name="health"),
    path("predict/", api_views.predict_churn, name="predict"),

    # Structured REST API endpoints
    path("api/analytics/overview/", api_views.analytics_overview, name="api_analytics_overview"),
    path("api/customers/", api_views.customers_list, name="api_customers_list"),
    path("api/customers/<str:customer_id>/", api_views.customer_detail, name="api_customer_detail"),
    path("api/predict/", api_views.predict_churn, name="api_predict"),
    path("api/batch/predict/", api_views.batch_predict, name="api_batch_predict"),
    path("api/batch/drift/", api_views.batch_drift_report, name="api_batch_drift"),
    path("api/batch/template/", api_views.batch_template_csv, name="api_batch_template"),
    path("api/batch/jobs/", api_views.batch_jobs_list, name="api_batch_jobs"),
    path("api/explainability/", api_views.explainability_overview, name="api_explainability"),
    path("api/models/performance/", api_views.model_performance, name="api_model_performance"),
    path("api/models/calibration/", api_views.model_calibration, name="api_model_calibration"),
    path("api/models/lift/", api_views.model_lift_gains, name="api_model_lift"),
    path("api/models/roi/", api_views.model_roi_simulator, name="api_model_roi"),
    path("api/segments/", api_views.customer_segments, name="api_segments"),
    path("api/retention/", api_views.retention_insights, name="api_retention"),
    path("api/retention/uplift/", api_views.retention_uplift_summary, name="api_retention_uplift"),
    path("api/retention/export/", api_views.retention_export_csv, name="api_retention_export"),
    path("api/history/", api_views.prediction_history_list, name="api_history_list"),
    path("api/history/export/", api_views.prediction_history_export_csv, name="api_history_export"),
    path("api/history/<str:prediction_id>/", api_views.prediction_history_detail, name="api_history_detail"),
    path("api/settings/", api_views.system_settings_api, name="api_settings"),
]
