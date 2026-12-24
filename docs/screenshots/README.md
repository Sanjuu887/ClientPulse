# ClientPulse Screenshots

Real desktop screenshots captured from the running local application (`http://127.0.0.1:8000`) at `1440×900` using headless Chrome (Selenium).

## Screenshot Checklist

- [x] `01_overview_dashboard.png` — Overview Dashboard (KPIs, filters, charts, Project Guide button)
- [x] `02_customer_explorer.png` — Customer Explorer with slide-over Customer Profile & SHAP drawer
- [x] `03_individual_prediction.png` — Individual Churn Prediction (submitted high-risk sample, gauge, SHAP drivers, retention actions)
- [x] `04_batch_analysis_drift.png` — Batch Analysis & PSI Data Drift Report (30 real IBM Telco rows without `Churn` label)
- [x] `05_risk_intelligence.png` — Risk Intelligence (global SHAP importance, summary plot, cohort comparison)
- [x] `06_customer_segments.png` — Customer Segments (K-Means Elbow, Silhouette, cluster scatter, post-hoc churn rates)
- [x] `07_model_performance_lab.png` — Model Performance Lab (5-model benchmark, ROC & PR curves)
- [x] `08_roi_simulator.png` — Business Impact & ROI Simulator (OOF-selected `0.15` vs existing `0.32`, untouched test evaluation)
- [x] `09_retention_insights.png` — Retention Insights (simulated T-Learner uplift quadrants & decile uplift chart)
- [x] `10_project_guide.png` — Built-in 22-section interactive Project Guide

## Manual Recapture Steps (Optional)

1. Start the server: `.\.venv\Scripts\python.exe backend\manage.py runserver 127.0.0.1:8000`
2. Open each route at `1440×900` (zoom 100%) in Chrome/Edge.
3. For `04_batch_analysis_drift.png`, upload a CSV with all 19 feature columns (template available at `/api/batch/template/`).
4. Replace the matching PNG file in this folder.
