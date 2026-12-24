"""
Database models for ClientPulse prediction history and batch job summaries.

Intentionally stores minimal non-sensitive metadata (no full raw customer
payloads or unnecessary personally identifiable attributes).
"""
import uuid
from django.db import models


class BatchJob(models.Model):
    """Summary record for a CSV batch prediction job."""

    batch_id = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    filename = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    total_rows = models.PositiveIntegerField(default=0)
    processed_rows = models.PositiveIntegerField(default=0)
    failed_rows = models.PositiveIntegerField(default=0)

    predicted_churners = models.PositiveIntegerField(default=0)
    predicted_non_churners = models.PositiveIntegerField(default=0)
    high_risk_count = models.PositiveIntegerField(default=0)
    medium_risk_count = models.PositiveIntegerField(default=0)
    low_risk_count = models.PositiveIntegerField(default=0)

    model_name = models.CharField(max_length=100, default="")
    model_version = models.CharField(max_length=50, default="")
    threshold_used = models.FloatField(default=0.5)
    error_summary = models.JSONField(default=list, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Batch {str(self.batch_id)[:8]} ({self.filename}) - {self.processed_rows}/{self.total_rows}"


class PredictionRecord(models.Model):
    """Persisted record for an individual or batch churn prediction."""

    PREDICTION_TYPE_CHOICES = [
        ("individual", "Individual"),
        ("batch", "Batch"),
    ]

    RISK_CATEGORY_CHOICES = [
        ("Low", "Low"),
        ("Medium", "Medium"),
        ("High", "High"),
    ]

    prediction_id = models.UUIDField(default=uuid.uuid4, unique=True, editable=False, db_index=True)
    request_id = models.CharField(max_length=32, blank=True, default="", db_index=True)
    customer_id = models.CharField(max_length=64, blank=True, default="", db_index=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    churn_probability = models.FloatField(help_text="Predicted churn probability (0-100%)")
    predicted_churn = models.BooleanField(default=False, db_index=True)
    risk_category = models.CharField(max_length=16, choices=RISK_CATEGORY_CHOICES, db_index=True)
    prediction_type = models.CharField(max_length=16, choices=PREDICTION_TYPE_CHOICES, default="individual", db_index=True)

    model_name = models.CharField(max_length=100, blank=True, default="")
    model_version = models.CharField(max_length=50, blank=True, default="")
    threshold_used = models.FloatField(default=0.5)
    top_factors = models.JSONField(default=list, blank=True)

    batch_job = models.ForeignKey(
        BatchJob,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="predictions",
    )

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        cid = self.customer_id or "anonymous"
        return f"{str(self.prediction_id)[:8]} | {cid} | {self.churn_probability:.1f}% ({self.risk_category})"
