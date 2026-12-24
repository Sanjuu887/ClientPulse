"""
Singleton ML model pipeline & artifact loader for ClientPulse.

Loads the serialized scikit-learn Pipeline once at startup and provides
consistent prediction, risk tiering, and artifact metadata access.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from django.conf import settings

logger = logging.getLogger("predictor")

# Ensure repository root is importable for shared `src` helpers
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import MODEL_FEATURES, clean_feature_types  # noqa: E402


def _resolve_path(env_val: str, default_rel: str) -> Path:
    raw = env_val or default_rel
    if raw.startswith("./"):
        return (PROJECT_ROOT / raw[2:]).resolve()
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()


MODEL_PATH = _resolve_path(getattr(settings, "MODEL_PATH", os.getenv("MODEL_PATH", "")), "best_churn_model.pkl")
ARTIFACTS_DIR = _resolve_path(getattr(settings, "ARTIFACTS_DIR", ""), "artifacts")
DATASET_PATH = _resolve_path(getattr(settings, "DATASET_PATH", ""), "data/telco_churn.csv")

MODEL_LOADED: bool = False
MODEL_ERROR: Optional[str] = None

model: Any = None
scaler: Any = None
metadata: Dict[str, Any] = {}
background_df: Optional[pd.DataFrame] = None
_artifact_cache: Dict[str, Dict[str, Any]] = {}


def load_model() -> bool:
    """Load the serialized Pipeline bundle and metadata from disk."""
    global MODEL_LOADED, MODEL_ERROR, model, scaler, metadata, background_df

    try:
        logger.info("Loading model pipeline from: %s", MODEL_PATH)
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

        bundle = joblib.load(MODEL_PATH)
        if isinstance(bundle, dict):
            pipeline = bundle.get("pipeline") or bundle.get("model")
            if pipeline is None:
                raise ValueError("Model bundle missing 'pipeline'/'model' key")
            model = pipeline
            scaler = bundle.get("scaler")
            metadata = dict(bundle.get("metadata") or {})
            bg_rows = bundle.get("background_rows") or []
            if bg_rows:
                background_df = clean_feature_types(pd.DataFrame(bg_rows))
            else:
                background_df = None
        else:
            model = bundle
            scaler = None
            metadata = {}
            background_df = None

        # Clear JSON artifact cache on reload
        _artifact_cache.clear()

        MODEL_LOADED = True
        MODEL_ERROR = None
        logger.info(
            "Model loaded successfully: %s (v%s, threshold=%.2f)",
            metadata.get("model_name", model.__class__.__name__),
            metadata.get("model_version", "unknown"),
            get_threshold(),
        )
        return True

    except Exception as exc:
        MODEL_LOADED = False
        MODEL_ERROR = str(exc)
        logger.error("Failed to load model: %s", exc, exc_info=True)
        return False


def get_model() -> Any:
    """Return the loaded Pipeline/model instance."""
    return model


def get_scaler() -> Any:
    """Return legacy scaler if present (None for self-contained v2 Pipeline)."""
    return scaler


def get_metadata() -> Dict[str, Any]:
    """Return model metadata dictionary."""
    return metadata


def get_feature_names() -> List[str]:
    """Return expected raw input feature names in order."""
    return list(metadata.get("feature_list", MODEL_FEATURES))


def get_threshold() -> float:
    """Return the validation-selected classification threshold."""
    return float(metadata.get("selected_threshold", 0.50))


def get_risk_thresholds() -> Dict[str, float]:
    """Return configured risk tier probability cutoffs (0-1 scale)."""
    cfg = getattr(settings, "CHURN_RISK_THRESHOLDS", None) or metadata.get("risk_thresholds") or {}
    return {
        "low_max": float(cfg.get("low_max", 0.35)),
        "medium_max": float(cfg.get("medium_max", 0.65)),
    }


def classify_risk(probability_01: float) -> str:
    """Map a churn probability in [0, 1] to Low, Medium, or High risk category."""
    tiers = get_risk_thresholds()
    if probability_01 >= tiers["medium_max"]:
        return "High"
    if probability_01 >= tiers["low_max"]:
        return "Medium"
    return "Low"


def get_background_df() -> Optional[pd.DataFrame]:
    """Return compact background sample dataframe used for explainability."""
    return background_df


def load_json_artifact(filename: str) -> Dict[str, Any]:
    """Load and cache a JSON artifact from the artifacts directory."""
    if filename in _artifact_cache:
        return _artifact_cache[filename]

    path = ARTIFACTS_DIR / filename
    if not path.exists():
        logger.warning("Artifact not found: %s", path)
        return {}

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    _artifact_cache[filename] = data
    return data


def predict_dataframe(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    Generate churn probabilities, binary classes, and risk categories for a dataframe.
    """
    if not MODEL_LOADED or model is None:
        raise RuntimeError("Model is not loaded.")

    expected_features = get_feature_names()
    cleaned = clean_feature_types(df[expected_features].copy())

    if scaler is not None:
        transformed = scaler.transform(cleaned)
        probs = model.predict_proba(transformed)[:, 1]
    else:
        probs = model.predict_proba(cleaned)[:, 1]

    threshold = get_threshold()
    preds = (probs >= threshold).astype(int)
    tiers = get_risk_thresholds()
    risks = np.where(
        probs >= tiers["medium_max"],
        "High",
        np.where(probs >= tiers["low_max"], "Medium", "Low"),
    )

    return {
        "probabilities": probs,
        "predictions": preds,
        "risk_categories": risks,
    }


# Auto-load on startup
load_model()
