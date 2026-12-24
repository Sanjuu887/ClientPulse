from django.contrib import admin

from .models import BatchJob, PredictionRecord


@admin.register(BatchJob)
class BatchJobAdmin(admin.ModelAdmin):
    list_display = (
        "batch_id", "filename", "created_at", "processed_rows",
        "failed_rows", "predicted_churners", "high_risk_count",
    )
    search_fields = ("filename", "batch_id")
    readonly_fields = ("batch_id", "created_at")


@admin.register(PredictionRecord)
class PredictionRecordAdmin(admin.ModelAdmin):
    list_display = (
        "prediction_id", "customer_id", "created_at",
        "churn_probability", "predicted_churn", "risk_category", "prediction_type",
    )
    list_filter = ("risk_category", "prediction_type", "predicted_churn")
    search_fields = ("customer_id", "prediction_id", "request_id")
    readonly_fields = ("prediction_id", "created_at")
