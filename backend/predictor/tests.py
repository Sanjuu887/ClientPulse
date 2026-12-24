"""
Comprehensive automated test suite for ClientPulse covering:
- ML data loading, schema validation, leakage-free preprocessing, pipeline & clustering
- Django page rendering (all 10 sidebar routes)
- REST API endpoints (analytics, customers, predict, batch, models, explainability, segments, retention, history, settings, health)
- End-to-end integration & SQLite persistence
"""
from __future__ import annotations

from unittest.mock import patch

import pandas as pd
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase
from django.urls import reverse

from src.clustering import run_customer_segmentation
from src.data_utils import MODEL_FEATURES, load_telco_data
from src.preprocess import build_preprocessor, split_dataset
from predictor import model_loader
from predictor.models import BatchJob, PredictionRecord
from predictor.serializers import ChurnInputSerializer


VALID_CUSTOMER_PAYLOAD = {
    "customerID": "TEST-1001",
    "gender": "Female",
    "SeniorCitizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "tenure": 4,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 92.50,
    "TotalCharges": 370.00,
}


class MLPipelineTests(TestCase):
    """Tests for data loading, preprocessing, leakage prevention, and model artifact."""

    def test_dataset_loads_and_preserves_schema(self):
        df, report = load_telco_data()
        self.assertEqual(report["raw_rows"], 7043)
        self.assertEqual(report["missing_total_charges_coerced"], 11)
        self.assertEqual(report["duplicate_ids_removed"], 0)
        self.assertEqual(len(MODEL_FEATURES), 19)
        self.assertNotIn("customerID", MODEL_FEATURES)
        self.assertNotIn("Churn", MODEL_FEATURES)
        self.assertEqual(len(df), 7043)

    def test_stratified_split_and_preprocessor_no_leakage(self):
        df, _ = load_telco_data()
        X_train, X_test, y_train, y_test = split_dataset(df, test_size=0.2, random_state=42)
        self.assertAlmostEqual(y_train.mean(), y_test.mean(), places=2)

        pre = build_preprocessor()
        X_tr_t = pre.fit_transform(X_train)
        X_te_t = pre.transform(X_test)
        self.assertEqual(X_tr_t.shape[1], X_te_t.shape[1])
        self.assertFalse(pd.isna(X_tr_t).any())
        self.assertFalse(pd.isna(X_te_t).any())

    def test_loaded_model_artifact_matches_feature_schema(self):
        self.assertTrue(model_loader.MODEL_LOADED, msg=f"Model failed to load: {model_loader.MODEL_ERROR}")
        self.assertEqual(model_loader.get_feature_names(), MODEL_FEATURES)
        meta = model_loader.get_metadata()
        self.assertIn("model_name", meta)
        self.assertIn("selected_threshold", meta)
        self.assertIn("metrics", meta)

        row_df = pd.DataFrame([{k: v for k, v in VALID_CUSTOMER_PAYLOAD.items() if k in MODEL_FEATURES}])
        row_df["SeniorCitizen"] = 0
        out = model_loader.predict_dataframe(row_df)
        prob = float(out["probabilities"][0])
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        self.assertIn(str(out["risk_categories"][0]), {"Low", "Medium", "High"})

    def test_segmentation_excludes_target_and_aligns_rows(self):
        seg = run_customer_segmentation(k_range=range(2, 5), random_state=42)
        self.assertFalse(seg["target_used_in_clustering"])
        self.assertEqual(seg["dropped_missing_rows"], 11)
        self.assertEqual(seg["total_clustered_customers"], 7032)
        self.assertEqual(sum(p["size"] for p in seg["profiles"]), 7032)


class PageRenderingTests(TestCase):
    """Verify every sidebar navigation route renders cleanly with HTTP 200."""

    def setUp(self):
        self.client = Client()

    def test_all_ten_pages_render(self):
        routes = [
            "home", "customers", "predict_ui", "batch",
            "risk_intelligence", "segments", "models",
            "retention", "history", "settings", "guide",
        ]
        for name in routes:
            with self.subTest(route=name):
                res = self.client.get(reverse(name))
                self.assertEqual(res.status_code, 200)
                self.assertContains(res, "ClientPulse")

    def test_project_guide_uses_section_docs_without_interview_prep(self):
        res = self.client.get(reverse("guide"))
        self.assertEqual(res.status_code, 200)
        for sec_id in [
            "landing", "project-overview", "problem-statement", "how-it-works",
            "dataset", "preprocessing", "eda", "model-training", "model-evaluation",
            "calibration", "shap", "segmentation", "churn-risk", "roi", "lift-gains",
            "drift", "uplift", "architecture", "backend-apis", "frontend",
            "structure", "setup", "testing", "deployment", "limitations",
        ]:
            self.assertContains(res, f'id="sec-{sec_id}"')
        self.assertNotContains(res, "Interview Preparation")
        self.assertNotContains(res, "Interview Questions")

    def test_overview_links_to_project_guide(self):
        res = self.client.get(reverse("home"))
        self.assertContains(res, "Explore Complete Project Guide")


class SerializerValidationTests(TestCase):
    """Validate input checks and business rules."""

    def test_valid_payload(self):
        ser = ChurnInputSerializer(data=VALID_CUSTOMER_PAYLOAD)
        self.assertTrue(ser.is_valid(), ser.errors)
        self.assertEqual(ser.validated_data["SeniorCitizen"], 0)

    def test_rejects_negative_tenure(self):
        bad = dict(VALID_CUSTOMER_PAYLOAD, tenure=-3)
        ser = ChurnInputSerializer(data=bad)
        self.assertFalse(ser.is_valid())
        self.assertIn("tenure", ser.errors)

    def test_rejects_inconsistent_internet_addons(self):
        bad = dict(VALID_CUSTOMER_PAYLOAD, InternetService="No", OnlineSecurity="Yes")
        ser = ChurnInputSerializer(data=bad)
        self.assertFalse(ser.is_valid())
        self.assertIn("OnlineSecurity", ser.errors)

    def test_rejects_inconsistent_total_charges(self):
        bad = dict(VALID_CUSTOMER_PAYLOAD, tenure=12, MonthlyCharges=100.0, TotalCharges=10.0)
        ser = ChurnInputSerializer(data=bad)
        self.assertFalse(ser.is_valid())
        self.assertIn("TotalCharges", ser.errors)


class BackendAPITests(TestCase):
    """Test all REST endpoints, SQLite persistence, and batch CSV validation."""

    def setUp(self):
        self.client = Client()

    def test_health_endpoint(self):
        res = self.client.get(reverse("health"))
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["dataset_rows"], 7043)

    def test_analytics_overview_and_filters(self):
        res = self.client.get(reverse("api_analytics_overview"))
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["kpis"]["total_customers"], 7043)
        self.assertIn("by_contract", data["charts"])

        res_filt = self.client.get(reverse("api_analytics_overview"), {"contract": "Month-to-month"})
        self.assertEqual(res_filt.status_code, 200)
        filt_total = res_filt.json()["kpis"]["total_customers"]
        self.assertGreater(filt_total, 0)
        self.assertLess(filt_total, 7043)

    def test_customers_list_and_detail(self):
        res = self.client.get(reverse("api_customers_list"), {"page_size": 10, "contract": "Two year"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(len(data["results"]), 10)
        cid = data["results"][0]["customer_id"]

        detail = self.client.get(reverse("api_customer_detail", args=[cid]))
        self.assertEqual(detail.status_code, 200)
        d = detail.json()
        self.assertEqual(d["customer"]["customer_id"], cid)
        self.assertIn("explanation", d)
        self.assertIn("retention", d)

        missing = self.client.get(reverse("api_customer_detail", args=["DOES-NOT-EXIST"]))
        self.assertEqual(missing.status_code, 404)

    def test_individual_prediction_persists_history(self):
        before = PredictionRecord.objects.count()
        res = self.client.post(
            reverse("api_predict"),
            data=VALID_CUSTOMER_PAYLOAD,
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertIn(d["churn_prediction"], {"Yes", "No"})
        self.assertIn(d["risk_category"], {"Low", "Medium", "High"})
        self.assertIn("explanation", d)
        self.assertIn("retention", d)
        self.assertEqual(PredictionRecord.objects.count(), before + 1)

        # Verify history endpoint returns the logged record
        hist = self.client.get(reverse("api_history_list"), {"search": "TEST-1001"})
        self.assertEqual(hist.status_code, 200)
        self.assertEqual(hist.json()["total"], 1)

        # Verify detail endpoint works
        pid = d["prediction_id"]
        hdet = self.client.get(reverse("api_history_detail", args=[pid]))
        self.assertEqual(hdet.status_code, 200)
        self.assertEqual(hdet.json()["customer_id"], "TEST-1001")

    def test_predict_validation_and_model_offline(self):
        bad = self.client.post(
            reverse("predict"),
            data={"tenure": 5},
            content_type="application/json",
        )
        self.assertEqual(bad.status_code, 400)

        with patch("predictor.model_loader.MODEL_LOADED", False):
            offline = self.client.post(
                reverse("predict"),
                data=VALID_CUSTOMER_PAYLOAD,
                content_type="application/json",
            )
            self.assertEqual(offline.status_code, 503)

    def test_batch_csv_mixed_valid_and_invalid_rows(self):
        header = "customerID," + ",".join(MODEL_FEATURES)
        row_ok = "BATCH-1,0,3,85.0,255.0,Female,No,No,Yes,No,Fiber optic,No,No,No,No,No,No,Month-to-month,Yes,Electronic check"
        row_bad = "BATCH-BAD,0,-5,85.0,255.0,Female,No,No,Yes,No,Fiber optic,No,No,No,No,No,No,Month-to-month,Yes,Electronic check"
        content = f"{header}\n{row_ok}\n{row_bad}\n".encode("utf-8")

        upload = SimpleUploadedFile("sample.csv", content, content_type="text/csv")
        res = self.client.post(reverse("api_batch_predict"), {"file": upload})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertEqual(d["processed_rows"], 1)
        self.assertEqual(d["failed_rows"], 1)
        self.assertEqual(len(d["invalid_rows"]), 1)
        self.assertEqual(d["invalid_rows"][0]["customer_id"], "BATCH-BAD")
        self.assertEqual(BatchJob.objects.count(), 1)

    def test_batch_rejects_non_csv(self):
        upload = SimpleUploadedFile("notes.txt", b"hello", content_type="text/plain")
        res = self.client.post(reverse("api_batch_predict"), {"file": upload})
        self.assertEqual(res.status_code, 400)

    def test_models_explainability_segments_retention_settings_endpoints(self):
        for name in [
            "api_model_performance",
            "api_model_calibration",
            "api_model_lift",
            "api_model_roi",
            "api_explainability",
            "api_segments",
            "api_retention",
            "api_retention_uplift",
            "api_settings",
            "api_batch_template",
            "api_retention_export",
            "api_history_export",
        ]:
            with self.subTest(endpoint=name):
                res = self.client.get(reverse(name))
                self.assertEqual(res.status_code, 200)

    def test_calibration_and_lift_endpoints_real_values(self):
        cal = self.client.get(reverse("api_model_calibration")).json()
        self.assertEqual(cal["evaluation_rows"], 1409)
        for k in ["raw", "sigmoid", "isotonic"]:
            self.assertIn(k, cal["calibration"]["methods"])
            self.assertGreater(cal["calibration"]["methods"][k]["brier_score"], 0.0)
            self.assertLess(cal["calibration"]["methods"][k]["brier_score"], 0.5)

        lift = self.client.get(reverse("api_model_lift")).json()
        self.assertEqual(lift["total_customers"], 1409)
        self.assertEqual(len(lift["deciles"]), 10)
        self.assertGreater(lift["highlights"]["top_20"]["cumulative_lift"], 1.5)

    def test_roi_simulator_preserves_032_and_respects_budget(self):
        res = self.client.post(
            reverse("api_model_roi"),
            data={"offer_cost": 25, "contact_cost": 5, "success_rate_pct": 25, "remaining_tenure": 12},
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertAlmostEqual(d["current_operating_threshold"], 0.32, places=2)
        self.assertEqual(d["selection_cohort_size"], 5634)
        self.assertEqual(d["evaluation_cohort_size"], 1409)
        self.assertEqual(d["selection_cohort_size"] + d["evaluation_cohort_size"], 7043)
        self.assertEqual(len(d["oof_curve"]), 91)  # 0.05..0.95 step 0.01
        self.assertEqual(len(d["curve"]), 91)

        # Recommended threshold must match OOF curve argmax (strictly zero test-set selection leakage)
        oof_argmax = max(d["oof_curve"], key=lambda r: r["net_profit"])["threshold"]
        self.assertAlmostEqual(d["recommended_threshold"], oof_argmax, places=2)
        self.assertGreaterEqual(d["oof_optimal"]["net_profit"], d["oof_current"]["net_profit"])

        # Exact financial formula & zero double-counting checks on test output
        for pt in [d["current_operating"], d["optimal_business"], d["oof_optimal"]]:
            self.assertEqual(pt["targeted"], pt["tp"] + pt["fp"])
            self.assertAlmostEqual(pt["campaign_cost"], pt["targeted"] * 30.0, places=2)
            self.assertAlmostEqual(pt["expected_saved"], pt["tp"] * 0.25, places=2)
            self.assertAlmostEqual(pt["net_profit"], pt["retained_value"] - pt["campaign_cost"], delta=0.05)

        capped = self.client.post(
            reverse("api_model_roi"),
            data={"offer_cost": 50, "contact_cost": 10, "success_rate_pct": 30, "remaining_tenure": 12, "budget": 3000},
            content_type="application/json",
        ).json()
        # Max targeted = floor(3000 / 60) = 50
        self.assertLessEqual(capped["current_operating"]["targeted"], 50)
        self.assertLessEqual(capped["oof_optimal"]["targeted"], 50)

    def test_roi_simulator_never_selects_from_held_out_test_set(self):
        """Synthetic proof: when OOF peaks at ~0.70 and test peaks at ~0.20, simulator picks OOF."""
        synthetic_adv = {
            "roi_oof_cohort": {
                "cohort_name": "Synthetic OOF",
                "current_operating_threshold": 0.32,
                "y_true": [0, 0, 0, 0, 1, 1],
                "y_prob": [0.10, 0.20, 0.30, 0.40, 0.75, 0.85],
                "monthly_charges": [100.0] * 6,
            },
            "roi_test_cohort": {
                "cohort_name": "Synthetic Test",
                "current_operating_threshold": 0.32,
                "y_true": [1, 1, 1, 0, 0, 0],
                "y_prob": [0.15, 0.20, 0.25, 0.70, 0.80, 0.90],
                "monthly_charges": [100.0] * 6,
            },
        }
        with patch("predictor.model_loader.load_json_artifact", return_value=synthetic_adv):
            res = self.client.post(
                reverse("api_model_roi"),
                data={"offer_cost": 20, "contact_cost": 5, "success_rate_pct": 30, "remaining_tenure": 10},
                content_type="application/json",
            )
        self.assertEqual(res.status_code, 200)
        d = res.json()
        # OOF profit peaks strictly above 0.40 (where only the 2 true churners at 0.75/0.85 are targeted)
        self.assertGreater(d["recommended_threshold"], 0.40)
        # Meanwhile test optimal would have been <= 0.15 — proving test labels were NOT used!
        test_argmax = max(d["curve"], key=lambda r: r["net_profit"])["threshold"]
        self.assertLessEqual(test_argmax, 0.20)
        self.assertNotAlmostEqual(d["recommended_threshold"], test_argmax, places=2)
        # Reported `optimal_business` must be X_test evaluated AT the OOF-selected cutoff
        self.assertAlmostEqual(d["optimal_business"]["threshold"], d["recommended_threshold"], places=2)
        self.assertEqual(d["optimal_business"]["tp"], 0)  # honest out-of-sample result!

    def test_batch_drift_endpoint_handles_unseen_and_missing(self):
        header = "customerID," + ",".join(MODEL_FEATURES)
        row_1 = "D-1,0,3,90.0,270.0,Female,No,No,Yes,No,Fiber optic,No,No,No,No,No,No,Month-to-month,Yes,Crypto transfer"
        row_2 = "D-2,1,60,40.0,,Male,Yes,Yes,Yes,Yes,DSL,Yes,Yes,Yes,Yes,No,No,Two year,No,Bank transfer (automatic)"
        content = f"{header}\n{row_1}\n{row_2}\n".encode("utf-8")
        upload = SimpleUploadedFile("drift_test.csv", content, content_type="text/csv")
        res = self.client.post(reverse("api_batch_drift"), {"file": upload})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertIn(d["overall_status"], {"Low Drift", "Moderate Drift", "High Drift"})
        self.assertGreaterEqual(d["unseen_categories_count"], 1)
        self.assertIsNotNone(d["small_sample_warning"])
        self.assertEqual(len(d["features"]), 19)

    def test_uplift_endpoint_marked_simulated_with_all_quadrants(self):
        res = self.client.get(reverse("api_retention_uplift"))
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertTrue(d["is_simulated"])
        groups = {g["group"]: g["count"] for g in d["groups"]}
        for g in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
            self.assertGreater(groups[g], 0)
