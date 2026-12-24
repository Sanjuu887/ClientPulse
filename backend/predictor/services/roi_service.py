"""
Business Impact & ROI Simulator service for ClientPulse.

Statistically rigorous separation (zero test-set selection leakage):
    1. THRESHOLD SELECTION (prospective decision rule):
       Sweeps thresholds 0.05..0.95 strictly on 5-fold out-of-fold (OOF)
       validation predictions from X_train (5,634 rows) to choose the
       profit-maximizing threshold under the user's campaign assumptions.

    2. FINAL RETROSPECTIVE EVALUATION (untouched held-out test set):
       Evaluates BOTH the existing operating threshold (0.32) AND the
       OOF-selected threshold on X_test (1,409 rows). The held-out test
       set is NEVER used to select the recommended threshold.

Financial formula (transparent, zero double-counting):
    CLV_i          = MonthlyCharges_i * remaining_tenure_months
    targeted       = count(y_prob >= threshold)  [capped by budget if budget > 0]
    TP, FP, FN     = confusion matrix counts among targeted customers
    expected_saved = TP * (success_rate_pct / 100)
    retained_value = sum_{i in TP} (MonthlyCharges_i * remaining_tenure_months * success_rate)
                     [or expected_saved * (monthly_override * remaining_tenure) if overridden]
    campaign_cost  = targeted * (offer_cost + contact_cost)   # paid ONCE per targeted customer
    net_profit     = retained_value - campaign_cost

Note: All financial outputs are SIMULATED ESTIMATES combining model predictions
with assumed campaign costs and success rates — not proven real-world savings.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from .. import model_loader


def _metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    monthly: np.ndarray,
    threshold: float,
    offer_cost: float,
    contact_cost: float,
    success_rate: float,
    remaining_tenure: float,
    monthly_override: Optional[float],
    budget: float,
) -> Dict[str, Any]:
    per_customer_cost = offer_cost + contact_cost
    candidates_idx = np.where(y_prob >= threshold)[0]

    budget_capped = False
    if budget > 0 and per_customer_cost > 0:
        max_affordable = int(math.floor(budget / per_customer_cost))
        if len(candidates_idx) > max_affordable:
            # Target highest-probability customers first when constrained by budget
            sorted_cands = candidates_idx[np.argsort(y_prob[candidates_idx])[::-1]]
            candidates_idx = sorted_cands[:max_affordable]
            budget_capped = True

    targeted_mask = np.zeros(len(y_true), dtype=bool)
    targeted_mask[candidates_idx] = True

    tp_mask = targeted_mask & (y_true == 1)
    fp_mask = targeted_mask & (y_true == 0)
    fn_mask = (~targeted_mask) & (y_true == 1)

    tp = int(tp_mask.sum())
    fp = int(fp_mask.sum())
    fn = int(fn_mask.sum())
    targeted = tp + fp
    total_actual_churners = tp + fn

    precision = tp / targeted if targeted > 0 else 0.0
    recall = tp / total_actual_churners if total_actual_churners > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    expected_saved = tp * success_rate
    if monthly_override is not None and monthly_override > 0:
        avg_clv = float(monthly_override * remaining_tenure)
        retained_value = float(expected_saved * avg_clv)
    else:
        tp_charges = monthly[tp_mask]
        avg_clv = float(tp_charges.mean() * remaining_tenure) if tp > 0 else float(monthly.mean() * remaining_tenure)
        retained_value = float((tp_charges * remaining_tenure * success_rate).sum())

    # Each targeted customer (TP or FP) incurs offer_cost + contact_cost exactly once
    campaign_cost = float(targeted * per_customer_cost)
    net_profit = float(retained_value - campaign_cost)
    roi_pct = float(net_profit / campaign_cost * 100.0) if campaign_cost > 0 else 0.0

    return {
        "threshold": round(float(threshold), 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "targeted": targeted,
        "budget_capped": budget_capped,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "expected_saved": round(expected_saved, 2),
        "avg_clv_per_saved": round(avg_clv, 2),
        "campaign_cost": round(campaign_cost, 2),
        "retained_value": round(retained_value, 2),
        "net_profit": round(net_profit, 2),
        "roi_pct": round(roi_pct, 1),
    }


def _sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    monthly: np.ndarray,
    thresholds: np.ndarray,
    offer_cost: float,
    contact_cost: float,
    success_rate: float,
    remaining_tenure: float,
    monthly_override: Optional[float],
    budget: float,
) -> List[Dict[str, Any]]:
    return [
        _metrics_at_threshold(
            y_true, y_prob, monthly, float(t),
            offer_cost, contact_cost, success_rate, remaining_tenure,
            monthly_override, budget,
        )
        for t in thresholds
    ]


def simulate_roi(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Select optimal business threshold STRICTLY on 5-fold OOF validation data (X_train),
    then evaluate both the existing 0.32 threshold and the OOF-selected threshold on
    the untouched held-out test set (X_test).
    """
    adv = model_loader.load_json_artifact("advanced_evaluation.json")
    oof_cohort = adv.get("roi_oof_cohort")
    test_cohort = adv.get("roi_test_cohort")
    if not oof_cohort or not test_cohort:
        raise FileNotFoundError(
            "OOF and test ROI cohorts not found. Run python src/advanced_ml.py first."
        )

    def _float_param(key: str, default: float, min_v: float, max_v: float) -> float:
        raw = params.get(key, default)
        if raw in (None, ""):
            return default
        try:
            return max(min_v, min(max_v, float(raw)))
        except (TypeError, ValueError):
            return default

    offer_cost = _float_param("offer_cost", 25.0, 0.0, 5000.0)
    contact_cost = _float_param("contact_cost", 5.0, 0.0, 1000.0)
    success_rate_pct = _float_param("success_rate_pct", 25.0, 1.0, 100.0)
    remaining_tenure = _float_param("remaining_tenure", 12.0, 1.0, 72.0)
    budget = _float_param("budget", 0.0, 0.0, 10_000_000.0)

    raw_override = params.get("monthly_charges_override")
    monthly_override: Optional[float] = None
    if raw_override not in (None, "", "0", 0):
        try:
            val = float(raw_override)
            if val > 0:
                monthly_override = min(val, 10000.0)
        except (TypeError, ValueError):
            monthly_override = None

    current_thr = float(oof_cohort.get("current_operating_threshold", model_loader.get_threshold()))
    success_rate = success_rate_pct / 100.0
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)

    # -------------------------------------------------------------------------
    # STEP 1: Select optimal business threshold STRICTLY on OOF validation data
    # -------------------------------------------------------------------------
    oof_y = np.asarray(oof_cohort["y_true"], dtype=int)
    oof_p = np.asarray(oof_cohort["y_prob"], dtype=float)
    oof_m = np.asarray(oof_cohort["monthly_charges"], dtype=float)

    oof_curve = _sweep_thresholds(
        oof_y, oof_p, oof_m, thresholds,
        offer_cost, contact_cost, success_rate, remaining_tenure,
        monthly_override, budget,
    )
    oof_best = max(oof_curve, key=lambda r: r["net_profit"])
    recommended_thr = float(oof_best["threshold"])
    oof_current = _metrics_at_threshold(
        oof_y, oof_p, oof_m, current_thr,
        offer_cost, contact_cost, success_rate, remaining_tenure,
        monthly_override, budget,
    )

    # -------------------------------------------------------------------------
    # STEP 2: Evaluate BOTH 0.32 and the OOF-selected cutoff on untouched X_test
    #         (Test set is NEVER used to choose recommended_thr!)
    # -------------------------------------------------------------------------
    test_y = np.asarray(test_cohort["y_true"], dtype=int)
    test_p = np.asarray(test_cohort["y_prob"], dtype=float)
    test_m = np.asarray(test_cohort["monthly_charges"], dtype=float)

    test_current = _metrics_at_threshold(
        test_y, test_p, test_m, current_thr,
        offer_cost, contact_cost, success_rate, remaining_tenure,
        monthly_override, budget,
    )
    test_at_oof_optimal = _metrics_at_threshold(
        test_y, test_p, test_m, recommended_thr,
        offer_cost, contact_cost, success_rate, remaining_tenure,
        monthly_override, budget,
    )
    test_retrospective_curve = _sweep_thresholds(
        test_y, test_p, test_m, thresholds,
        offer_cost, contact_cost, success_rate, remaining_tenure,
        monthly_override, budget,
    )

    # Break-even precision insight (uses average OOF churner CLV as an explanatory benchmark)
    ref_monthly = float(monthly_override) if monthly_override is not None else float(oof_m[oof_y == 1].mean())
    ref_benefit_per_tp = ref_monthly * remaining_tenure * success_rate
    per_customer_cost = offer_cost + contact_cost
    breakeven_precision_pct = (
        round(min(100.0, (per_customer_cost / ref_benefit_per_tp) * 100.0), 1)
        if ref_benefit_per_tp > 0
        else 100.0
    )

    return {
        "threshold_selection_source": "5-fold OOF validation on X_train (held-out test set NOT used for selection)",
        "selection_cohort_size": int(len(oof_y)),
        "evaluation_cohort_name": test_cohort.get("cohort_name", "Held-out stratified test set (X_test)"),
        "evaluation_cohort_size": int(len(test_y)),
        # Backwards-compatible aliases
        "cohort_name": test_cohort.get("cohort_name", "Held-out stratified test set (X_test)"),
        "cohort_size": int(len(test_y)),
        "cohort_avg_monthly_charges": round(float(test_m.mean()), 2),
        "breakeven_precision_pct": breakeven_precision_pct,
        "assumptions": {
            "offer_cost": offer_cost,
            "contact_cost": contact_cost,
            "per_customer_total_cost": round(per_customer_cost, 2),
            "success_rate_pct": success_rate_pct,
            "remaining_tenure": remaining_tenure,
            "monthly_charges_override": monthly_override,
            "using_actual_charges": monthly_override is None,
            "budget": budget,
        },
        "current_operating_threshold": current_thr,
        "recommended_threshold": recommended_thr,
        # Validation (selection) results — 5,634 OOF rows
        "oof_current": oof_current,
        "oof_optimal": oof_best,
        "oof_profit_difference": round(oof_best["net_profit"] - oof_current["net_profit"], 2),
        # Untouched held-out test results — 1,409 rows (retrospective evaluation only!)
        "current_operating": test_current,
        "optimal_business": test_at_oof_optimal,
        "profit_difference": round(test_at_oof_optimal["net_profit"] - test_current["net_profit"], 2),
        # Curves: OOF curve drives selection; test curve is strictly retrospective reference
        "oof_curve": oof_curve,
        "curve": test_retrospective_curve,
        "formula_summary": (
            "Expected Net Profit = (TP × Avg CLV × Campaign Success Rate) "
            "− (Targeted × [Offer Cost + Contact Cost])"
        ),
        "disclaimer": (
            "RETROSPECTIVE SIMULATION ONLY: Recommended threshold is selected strictly on "
            "5-fold OOF validation data (X_train), then evaluated once on the untouched "
            "held-out test set (X_test). Financial values assume fixed campaign costs and "
            "success rates — they are planning estimates, not guaranteed future profits."
        ),
    }
