"""
Customer segmentation module using K-Means clustering.

Fixes the row-alignment bug present in the original implementation and evaluates
k=2..8 using both the Elbow method (inertia) and Silhouette score.
Clustering is strictly independent of the Churn target column; historical churn
rates are computed only post-hoc to profile the resulting clusters.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

try:
    from .data_utils import ID_COLUMN, TARGET_COLUMN, load_telco_data
except ImportError:
    from data_utils import ID_COLUMN, TARGET_COLUMN, load_telco_data

CLUSTER_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]


def _describe_cluster(profile: Dict[str, Any], overall_means: Dict[str, float]) -> Dict[str, str]:
    """Generate an evidence-based label and description from actual centroid metrics."""
    tenure = profile["avg_tenure"]
    monthly = profile["avg_monthly_charges"]
    total = profile["avg_total_charges"]

    t_tier = "Long-Tenure" if tenure >= overall_means["tenure"] * 1.15 else (
        "Early-Tenure" if tenure <= overall_means["tenure"] * 0.75 else "Mid-Tenure"
    )
    m_tier = "High-Spend" if monthly >= overall_means["MonthlyCharges"] * 1.1 else (
        "Low-Spend" if monthly <= overall_means["MonthlyCharges"] * 0.8 else "Mid-Spend"
    )

    label = f"{t_tier}, {m_tier}"
    desc = (
        f"Average tenure of {tenure:.1f} months with ${monthly:.2f}/mo average charges "
        f"and ${total:,.0f} cumulative total charges."
    )
    return {"label": label, "description": desc}


def run_customer_segmentation(
    csv_path: str | Path | None = None,
    k_range: range = range(2, 9),
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate K-Means clustering across k values and return complete segmentation report.
    """
    df, _ = load_telco_data(csv_path)

    # Align features with ID and target BEFORE dropping rows with missing TotalCharges
    # (prevents the row-count mismatch bug present in the original implementation).
    # Churn is carried along solely for post-hoc profiling — never passed to KMeans.
    aligned = df[[ID_COLUMN] + CLUSTER_FEATURES + [TARGET_COLUMN]].copy()
    aligned["TotalCharges"] = pd.to_numeric(aligned["TotalCharges"], errors="coerce")
    dropped_rows = int(aligned[CLUSTER_FEATURES].isna().any(axis=1).sum())
    aligned = aligned.dropna(subset=CLUSTER_FEATURES).reset_index(drop=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(aligned[CLUSTER_FEATURES])

    # Evaluate k using Elbow (inertia) and Silhouette score (subsampled cleanly for speed)
    sil_idx = np.random.RandomState(random_state).choice(
        len(X_scaled), size=min(2500, len(X_scaled)), replace=False
    )

    evaluations: List[Dict[str, Any]] = []
    fitted_by_k: Dict[int, KMeans] = {}

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled[sil_idx], labels[sil_idx])
        evaluations.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(sil), 4),
            }
        )
        fitted_by_k[k] = km

    # Choose optimal k based on silhouette score, preferring >= 3 for actionable segmentation
    eligible = [e for e in evaluations if e["k"] >= 3]
    best_eval = max(eligible, key=lambda e: e["silhouette"])
    best_k = best_eval["k"]
    best_km = fitted_by_k[best_k]

    aligned["cluster"] = best_km.labels_.astype(int)
    aligned["churn_flag"] = (aligned[TARGET_COLUMN] == "Yes").astype(int)

    overall_means = {
        col: float(aligned[col].mean()) for col in CLUSTER_FEATURES
    }

    profiles: List[Dict[str, Any]] = []
    for cid in sorted(aligned["cluster"].unique()):
        sub = aligned[aligned["cluster"] == cid]
        prof: Dict[str, Any] = {
            "cluster_id": int(cid),
            "size": int(len(sub)),
            "share_pct": round(float(len(sub) / len(aligned) * 100), 2),
            "avg_tenure": round(float(sub["tenure"].mean()), 1),
            "avg_monthly_charges": round(float(sub["MonthlyCharges"].mean()), 2),
            "avg_total_charges": round(float(sub["TotalCharges"].mean()), 2),
            "historical_churn_rate_pct": round(float(sub["churn_flag"].mean() * 100), 2),
            "historical_churned_count": int(sub["churn_flag"].sum()),
        }
        meta = _describe_cluster(prof, overall_means)
        prof["label"] = meta["label"]
        prof["description"] = meta["description"]
        profiles.append(prof)

    # Sort cluster profiles deterministically by average tenure ascending
    profiles.sort(key=lambda p: p["avg_tenure"])
    remap = {p["cluster_id"]: new_id for new_id, p in enumerate(profiles)}
    aligned["cluster"] = aligned["cluster"].map(remap)
    for new_id, p in enumerate(profiles):
        p["cluster_id"] = new_id

    # Sample scatter points evenly per cluster for responsive interactive plots
    rng = np.random.RandomState(random_state)
    scatter_points: List[Dict[str, Any]] = []
    per_cluster = max(120, 600 // best_k)
    for p in profiles:
        sub = aligned[aligned["cluster"] == p["cluster_id"]]
        sample_n = min(per_cluster, len(sub))
        sample_sub = sub.iloc[rng.choice(len(sub), size=sample_n, replace=False)]
        for _, row in sample_sub.iterrows():
            scatter_points.append(
                {
                    "customer_id": row[ID_COLUMN],
                    "tenure": int(row["tenure"]),
                    "monthly_charges": round(float(row["MonthlyCharges"]), 2),
                    "total_charges": round(float(row["TotalCharges"]), 2),
                    "cluster_id": int(row["cluster"]),
                    "churn": row[TARGET_COLUMN],
                }
            )

    customer_assignments = {
        str(row[ID_COLUMN]): int(row["cluster"])
        for _, row in aligned[[ID_COLUMN, "cluster"]].iterrows()
    }

    return {
        "features": CLUSTER_FEATURES,
        "selected_k": int(best_k),
        "selected_silhouette": float(best_eval["silhouette"]),
        "total_clustered_customers": int(len(aligned)),
        "dropped_missing_rows": dropped_rows,
        "target_used_in_clustering": False,
        "evaluations": evaluations,
        "profiles": profiles,
        "scatter_points": scatter_points,
        "customer_cluster_map": customer_assignments,
    }


def customer_segmentation(path: str) -> pd.DataFrame:
    """Backward-compatible helper returning aligned cluster dataframe."""
    df, _ = load_telco_data(path)
    aligned = df[[ID_COLUMN] + CLUSTER_FEATURES].copy()
    aligned["TotalCharges"] = pd.to_numeric(aligned["TotalCharges"], errors="coerce")
    aligned = aligned.dropna(subset=CLUSTER_FEATURES).reset_index(drop=True)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(aligned[CLUSTER_FEATURES])
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    aligned["Cluster"] = kmeans.fit_predict(scaled)
    return aligned[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Cluster"]]
