"""
Experimental SIMULATED Uplift Modeling (T-Learner) for ClientPulse.

IMPORTANT ETHICAL & TECHNICAL NOTICE:
    The IBM Telco Customer Churn dataset does NOT contain real randomized
    retention campaign treatment assignments or outcomes. This module builds
    a clearly documented, reproducible SIMULATED randomized experiment to
    demonstrate causal uplift methodology (T-Learner + CATE) for portfolio
    and educational purposes ONLY.

    Do NOT interpret simulated CATE scores as real causal evidence or actual
    campaign effectiveness.

Methodology:
    1. Assign synthetic random treatment T in {0, 1} with P(T=1) = 0.50 (seed=42).
    2. Simulate heterogeneous treatment effect (HTE) on churn probability:
         - Stronger churn reduction for Month-to-month contracts, early tenure,
           high monthly charges, and missing Tech Support / Online Security.
         - Near-zero effect for long-tenure low-risk customers.
         - Mild negative ("nuisance/backfire") effect for a small share of
           ultra-long-tenure low-charge accounts to represent Sleeping Dogs.
    3. Split strictly into stratified train/test sets (on T and simulated outcome).
    4. Train two separate scikit-learn Pipelines (T-Learner):
         - Model_T1: P(stay | T=1, X) trained on treated training rows
         - Model_T0: P(stay | T=0, X) trained on control training rows
    5. Estimate CATE(x) = P_T1(stay | x) - P_T0(stay | x) on held-out test rows.
    6. Group customers into Persuadables, Sure Things, Lost Causes, Sleeping Dogs.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_utils import ID_COLUMN, MODEL_FEATURES, TARGET_COLUMN, load_telco_data, resolve_project_root
from preprocess import build_preprocessor


def _true_simulated_hte(df: pd.DataFrame) -> np.ndarray:
    """
    Documented synthetic ground-truth reduction in churn probability when treated
    (positive value = customer is more likely to stay because of outreach).
    """
    effect = np.zeros(len(df), dtype=float)
    tenure = pd.to_numeric(df["tenure"], errors="coerce").fillna(0.0).to_numpy()
    monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0).to_numpy()
    contract = df["Contract"].astype(str).to_numpy()
    tech = df["TechSupport"].astype(str).to_numpy()
    sec = df["OnlineSecurity"].astype(str).to_numpy()

    effect += np.where(contract == "Month-to-month", 0.14, np.where(contract == "One year", 0.04, -0.02))
    effect += np.where(tenure <= 12, 0.08, np.where(tenure <= 24, 0.03, -0.03))
    effect += np.where(monthly >= 75.0, 0.06, np.where(monthly <= 35.0, -0.03, 0.0))
    effect += np.where(tech == "No", 0.04, 0.0)
    effect += np.where(sec == "No", 0.03, 0.0)

    # Cap treatment effect realistically in [-0.08, 0.30]
    return np.clip(effect, -0.08, 0.30)


def _assign_uplift_group(control_churn_prob: float, cate: float) -> str:
    """
    Assign one of the four classic uplift quadrants.
      - High baseline churn risk: >= 0.35
      - Positive treatment uplift: >= 0.05 (5 pp retention lift)
      - Negative/nuisance uplift: <= -0.01
    """
    high_risk = control_churn_prob >= 0.35
    if high_risk and cate >= 0.05:
        return "Persuadables"
    if high_risk and cate < 0.05:
        return "Lost Causes"
    if not high_risk and cate <= -0.01:
        return "Sleeping Dogs"
    return "Sure Things"


def _compute_uplift_deciles(
    treatment: np.ndarray,
    stay_outcome: np.ndarray,
    est_cate: np.ndarray,
) -> List[Dict[str, Any]]:
    """Compute observed incremental retention lift per predicted-uplift decile on test set."""
    order = np.argsort(est_cate)[::-1]
    t_s = treatment[order]
    y_s = stay_outcome[order]
    c_s = est_cate[order]
    n = len(order)

    rows: List[Dict[str, Any]] = []
    cum_treated_n = 0
    cum_control_n = 0
    cum_treated_y = 0
    cum_control_y = 0

    for d in range(1, 11):
        pct = d * 10
        start = int(round(n * ((d - 1) * 10 / 100.0)))
        end = max(start + 1, min(int(round(n * (pct / 100.0))), n))

        bt = t_s[start:end]
        by = y_s[start:end]
        bc = c_s[start:end]

        t_mask = bt == 1
        c_mask = bt == 0
        t_rate = float(by[t_mask].mean()) if t_mask.any() else 0.0
        c_rate = float(by[c_mask].mean()) if c_mask.any() else 0.0
        obs_uplift = (t_rate - c_rate) * 100.0

        cum_treated_n += int(t_mask.sum())
        cum_control_n += int(c_mask.sum())
        cum_treated_y += int(by[t_mask].sum())
        cum_control_y += int(by[c_mask].sum())

        cum_t_rate = cum_treated_y / max(cum_treated_n, 1)
        cum_c_rate = cum_control_y / max(cum_control_n, 1)
        # Cumulative incremental retained customers (Qini-style curve scaled by treated count)
        cum_qini = cum_treated_y - (cum_control_y * (cum_treated_n / max(cum_control_n, 1)))

        rows.append(
            {
                "decile": d,
                "top_pct": pct,
                "customers": int(end - start),
                "mean_predicted_cate_pct": round(float(bc.mean() * 100.0), 2),
                "observed_uplift_pct": round(float(obs_uplift), 2),
                "cumulative_uplift_pct": round(float((cum_t_rate - cum_c_rate) * 100.0), 2),
                "cumulative_qini": round(float(cum_qini), 2),
            }
        )

    return rows


def run_simulated_uplift_experiment(random_state: int = 42) -> Dict[str, Any]:
    """Run the reproducible simulated T-Learner experiment and return summary JSON."""
    rng = np.random.RandomState(random_state)
    df, _ = load_telco_data()

    base_churn = (df[TARGET_COLUMN] == "Yes").astype(float).to_numpy()
    # Smooth baseline churn probability using contract/tenure-anchored blend so simulation is realistic
    true_hte = _true_simulated_hte(df)
    treatment = rng.binomial(1, 0.5, size=len(df))

    # Construct baseline probability around actual churn label (noisy observational proxy)
    base_prob = np.clip(0.18 + 0.35 * base_churn + 0.10 * (df["Contract"] == "Month-to-month").to_numpy(), 0.03, 0.92)
    sim_churn_prob = np.clip(base_prob - treatment * true_hte, 0.01, 0.98)
    sim_churn = rng.binomial(1, sim_churn_prob)
    sim_stay = 1 - sim_churn  # positive target = customer stays

    # Stratify split on treatment x simulated outcome to preserve balance in both groups
    strata = treatment * 2 + sim_stay
    idx_train, idx_test = train_test_split(
        np.arange(len(df)),
        test_size=0.3,
        stratify=strata,
        random_state=random_state,
    )

    X_train = df.iloc[idx_train][MODEL_FEATURES].copy()
    X_test = df.iloc[idx_test][MODEL_FEATURES].copy()
    t_train, t_test = treatment[idx_train], treatment[idx_test]
    y_train, y_test = sim_stay[idx_train], sim_stay[idx_test]
    hte_test = true_hte[idx_test]

    # T-Learner: two independent pipelines for Treated (T=1) and Control (T=0)
    model_t1 = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1200, random_state=random_state)),
        ]
    )
    model_t0 = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1200, random_state=random_state)),
        ]
    )

    mask_t1 = t_train == 1
    mask_t0 = t_train == 0
    model_t1.fit(X_train.loc[X_train.index[mask_t1]], y_train[mask_t1])
    model_t0.fit(X_train.loc[X_train.index[mask_t0]], y_train[mask_t0])

    # Evaluate strictly on held-out test set
    p_stay_t1 = model_t1.predict_proba(X_test)[:, 1]
    p_stay_t0 = model_t0.predict_proba(X_test)[:, 1]
    est_cate = p_stay_t1 - p_stay_t0
    control_churn_prob = 1.0 - p_stay_t0

    groups = [_assign_uplift_group(float(cr), float(u)) for cr, u in zip(control_churn_prob, est_cate)]
    group_defs = {
        "Persuadables": "High churn risk + positive estimated treatment effect. Highest priority for retention outreach.",
        "Sure Things": "Low churn risk and likely to stay without intervention. Avoid unnecessary discount offers.",
        "Lost Causes": "High churn risk but low estimated treatment benefit. Focus on lower-cost or structural review.",
        "Sleeping Dogs": "Low churn risk with slightly negative estimated uplift. Outreach may waste budget or annoy.",
    }

    group_summary: List[Dict[str, Any]] = []
    for gname in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        gmask = np.array([g == gname for g in groups])
        cnt = int(gmask.sum())
        group_summary.append(
            {
                "group": gname,
                "count": cnt,
                "share_pct": round(float(cnt / len(groups) * 100.0), 1),
                "avg_est_cate_pct": round(float(est_cate[gmask].mean() * 100.0), 2) if cnt else 0.0,
                "avg_control_churn_prob_pct": round(float(control_churn_prob[gmask].mean() * 100.0), 1) if cnt else 0.0,
                "avg_monthly_charges": round(
                    float(pd.to_numeric(X_test["MonthlyCharges"], errors="coerce").to_numpy()[gmask].mean()), 2
                ) if cnt else 0.0,
                "recommendation": group_defs[gname],
            }
        )

    deciles = _compute_uplift_deciles(t_test, y_test, est_cate)
    cate_corr = float(np.corrcoef(est_cate, hte_test)[0, 1])
    ate_est = float(est_cate.mean() * 100.0)
    ate_obs = float(
        (y_test[t_test == 1].mean() - y_test[t_test == 0].mean()) * 100.0
    )

    # Compact sample of held-out test customers for UI exploration
    test_ids = df.iloc[idx_test][ID_COLUMN].astype(str).to_numpy()
    sample_order = np.argsort(est_cate)[::-1]
    sample_rows = []
    for idx in sample_order[:30]:
        sample_rows.append(
            {
                "customer_id": str(test_ids[idx]),
                "contract": str(X_test["Contract"].iloc[idx]),
                "tenure": int(X_test["tenure"].iloc[idx]),
                "monthly_charges": round(float(X_test["MonthlyCharges"].iloc[idx]), 2),
                "est_cate_pct": round(float(est_cate[idx] * 100.0), 2),
                "baseline_churn_prob_pct": round(float(control_churn_prob[idx] * 100.0), 1),
                "group": groups[idx],
            }
        )

    # Also build balanced scatter points (up to 400 test points)
    scatter_idx = rng.choice(len(groups), size=min(400, len(groups)), replace=False)
    scatter_points = [
        {
            "customer_id": str(test_ids[i]),
            "churn_prob_pct": round(float(control_churn_prob[i] * 100.0), 1),
            "cate_pct": round(float(est_cate[i] * 100.0), 2),
            "group": groups[i],
        }
        for i in scatter_idx
    ]

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_simulated": True,
        "simulation_disclaimer": (
            "SIMULATED EXPERIMENT ONLY: The IBM Telco dataset has no real randomized retention "
            "campaign treatments or outcomes. Treatment assignment and heterogeneous effects "
            "were synthetically generated (seed=42) to demonstrate T-Learner uplift modeling. "
            "Never interpret these values as real causal proof."
        ),
        "model_architecture": "T-Learner (2 independent LogisticRegression Pipelines for T=1 and T=0)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "metrics": {
            "estimated_ate_pct": round(ate_est, 2),
            "observed_test_ate_pct": round(ate_obs, 2),
            "cate_vs_true_hte_corr": round(cate_corr, 3),
            "top_decile_observed_uplift_pct": deciles[0]["observed_uplift_pct"],
            "bottom_decile_observed_uplift_pct": deciles[-1]["observed_uplift_pct"],
        },
        "assumptions": [
            "50/50 random treatment assignment (seed=42) independent of customer attributes.",
            "Simulated HTE bonuses: Month-to-month (+14 pp), One year (+4 pp), Two year (-2 pp).",
            "Tenure adjustments: <=12 mo (+8 pp), 13–24 mo (+3 pp), >24 mo (-3 pp).",
            "Charges/Support adjustments: Monthly >= $75 (+6 pp), <= $35 (-3 pp), No Tech Support (+4 pp), No Online Security (+3 pp).",
            "True simulated effect clipped to [-8 pp, +30 pp].",
        ],
        "groups": group_summary,
        "deciles": deciles,
        "scatter_points": scatter_points,
        "top_persuadables_sample": sample_rows,
    }


def main() -> None:
    root = resolve_project_root()
    art_dir = root / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("ClientPulse - Simulated Uplift Modeling (T-Learner, Experimental)")
    print("=" * 68)
    report = run_simulated_uplift_experiment(random_state=42)
    out_path = art_dir / "uplift_summary.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"      Train: {report['train_rows']} | Held-out Test: {report['test_rows']}")
    print(f"      Estimated ATE: {report['metrics']['estimated_ate_pct']}% | Observed Test ATE: {report['metrics']['observed_test_ate_pct']}%")
    print(f"      Corr(est CATE, true sim HTE): {report['metrics']['cate_vs_true_hte_corr']}")
    print(f"      Top decile uplift: {report['metrics']['top_decile_observed_uplift_pct']}% | Bottom decile: {report['metrics']['bottom_decile_observed_uplift_pct']}%")
    for g in report["groups"]:
        print(f"      - {g['group']:14s}: {g['count']:4d} ({g['share_pct']:4.1f}%) | avg CATE: {g['avg_est_cate_pct']:+.2f} pp")
    print(f"      Saved: {out_path}")


if __name__ == "__main__":
    main()

