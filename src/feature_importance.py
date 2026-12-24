"""
Feature importance analysis helper for ClientPulse.
Reads generated explainability artifacts or computes importance directly
from the saved model bundle.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    from .data_utils import resolve_project_root
except ImportError:
    from data_utils import resolve_project_root


def analyze_feature_importance(artifacts_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """Return global feature importance sorted descending from the saved artifact."""
    art_path = (Path(artifacts_dir) if artifacts_dir else resolve_project_root() / "artifacts") / "explainability.json"
    if not art_path.exists():
        raise FileNotFoundError(f"Explainability artifact not found: {art_path}. Run python src/main.py first.")

    with open(art_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    df = pd.DataFrame(data["global_importance"])
    return df.sort_values(by="importance", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    importance_df = analyze_feature_importance()
    print("\nClientPulse Global Feature Importance")
    print("=" * 60)
    print(importance_df[["feature", "label", "importance", "mean_impact_churn", "mean_impact_retained"]].to_string(index=False))
