"""
Health check endpoint for monitoring and load balancer probes.
"""
from datetime import datetime, timezone

from django.http import JsonResponse


def health_check(request):
    """Return live health status, model metadata, and dataset availability."""
    from . import model_loader
    from .services import data_service

    meta = model_loader.get_metadata()
    dataset_rows = data_service.get_dataset_row_count()

    status_code = 200 if model_loader.MODEL_LOADED else 503
    response_data = {
        "status": "healthy" if model_loader.MODEL_LOADED else "degraded",
        "service": "ClientPulse",
        "model_loaded": model_loader.MODEL_LOADED,
        "model_name": meta.get("model_name", "unknown"),
        "model_version": meta.get("model_version", "unknown"),
        "feature_count": len(model_loader.get_feature_names()),
        "dataset_rows": dataset_rows,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    if not model_loader.MODEL_LOADED and model_loader.MODEL_ERROR:
        response_data["model_error"] = str(model_loader.MODEL_ERROR)

    return JsonResponse(response_data, status=status_code)
