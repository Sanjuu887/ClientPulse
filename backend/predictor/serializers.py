"""
DRF serializers for ClientPulse API input validation.

Exposes human-readable categorical choices matching the exact 19-feature
trained preprocessing pipeline.
"""
from __future__ import annotations

from rest_framework import serializers

from src.data_utils import CATEGORICAL_OPTIONS


class ChurnInputSerializer(serializers.Serializer):
    """Validate individual customer churn prediction input matching the ML pipeline."""

    customerID = serializers.CharField(
        required=False,
        allow_blank=True,
        max_length=64,
        help_text="Optional customer identifier stored only for prediction history tracking.",
    )
    gender = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["gender"])
    SeniorCitizen = serializers.CharField(
        help_text="Senior citizen flag: 'Yes'/'No' or '1'/'0'."
    )
    Partner = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["Partner"])
    Dependents = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["Dependents"])
    tenure = serializers.IntegerField(min_value=0, max_value=120)
    PhoneService = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["PhoneService"])
    MultipleLines = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["MultipleLines"])
    InternetService = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["InternetService"])
    OnlineSecurity = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["OnlineSecurity"])
    OnlineBackup = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["OnlineBackup"])
    DeviceProtection = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["DeviceProtection"])
    TechSupport = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["TechSupport"])
    StreamingTV = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["StreamingTV"])
    StreamingMovies = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["StreamingMovies"])
    Contract = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["Contract"])
    PaperlessBilling = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["PaperlessBilling"])
    PaymentMethod = serializers.ChoiceField(choices=CATEGORICAL_OPTIONS["PaymentMethod"])
    MonthlyCharges = serializers.FloatField(min_value=0.0, max_value=10000.0)
    TotalCharges = serializers.FloatField(min_value=0.0, max_value=1000000.0, required=False, allow_null=True)

    def validate_SeniorCitizen(self, value):
        val = str(value).strip().lower()
        if val in {"1", "1.0", "yes", "true"}:
            return 1
        if val in {"0", "0.0", "no", "false"}:
            return 0
        raise serializers.ValidationError("Expected 'Yes', 'No', 1, or 0.")

    def validate(self, data):
        tenure = data.get("tenure", 0)
        monthly = data.get("MonthlyCharges", 0.0)
        total = data.get("TotalCharges")

        # Auto-derive sensible TotalCharges when omitted for brand-new customers
        if total is None:
            data["TotalCharges"] = 0.0 if tenure == 0 else round(monthly * tenure, 2)
            total = data["TotalCharges"]

        if tenure >= 1 and total < monthly * 0.5:
            raise serializers.ValidationError(
                {
                    "TotalCharges": (
                        "Total charges appear inconsistent with tenure and monthly charges. "
                        "For active customers (tenure >= 1), total charges should generally be "
                        "at least close to one monthly charge."
                    )
                }
            )

        # Normalize dependent service consistency when no phone / no internet
        if data.get("PhoneService") == "No" and data.get("MultipleLines") == "Yes":
            raise serializers.ValidationError(
                {"MultipleLines": "Cannot select 'Yes' for Multiple Lines when Phone Service is 'No'."}
            )

        if data.get("InternetService") == "No":
            for field in [
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
            ]:
                if data.get(field) == "Yes":
                    raise serializers.ValidationError(
                        {field: f"Cannot select 'Yes' for {field} when Internet Service is 'No'."}
                    )

        return data
