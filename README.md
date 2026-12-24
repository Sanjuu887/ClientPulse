# ClientPulse – Customer Churn Prediction & Retention Intelligence Platform

ClientPulse is a machine learning-powered customer churn prediction and retention intelligence platform built for the telecommunications industry.

It helps businesses identify customers who may leave, understand the factors behind their churn risk, and make better customer retention decisions.

The platform combines machine learning, explainable AI, customer segmentation and business impact analysis in one interactive web application.

## Project Links & Dataset

- **Live Demo:** [ClientPulse – Customer Churn Intelligence Platform](https://clientpulse-8ykf.onrender.com/)
- **Dataset:** [IBM Telco Customer Churn Dataset – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

**Dataset Size:** 7,043 customer records  
**Input Features:** 19  
**Selected Model:** XGBoost

---

## 1. Project Overview

Customer churn happens when customers stop using a company's products or services.

For telecom companies, losing customers affects recurring revenue and increases the effort required to acquire new customers.

ClientPulse uses historical customer data to predict churn risk and understand customer behaviour.

### Key Features

- **Customer Analytics:** Interactive dashboard with customer KPIs and charts.
- **Churn Prediction:** Predicts individual customer churn probabilities using 19 input features.
- **Batch Analysis:** Upload CSV files and generate predictions for multiple customers.
- **SHAP Explainability:** Explains the factors influencing churn predictions.
- **Customer Segmentation:** Groups customers using K-Means clustering.
- **Model Performance:** Compares models and displays evaluation metrics.
- **Probability Calibration:** Evaluates the reliability of predicted probabilities.
- **Lift Analysis:** Identifies how effectively high-risk customers can be targeted.
- **ROI Simulator:** Estimates the potential financial impact of retention campaigns.
- **Data Drift Monitoring:** Uses PSI to identify changes in incoming customer data.
- **Experimental Uplift Modeling:** Demonstrates a simulated T-Learner approach.
- **Project Guide:** Provides interactive documentation explaining the complete project.

### Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Backend | Django, Django REST Framework |
| Frontend | HTML, CSS, JavaScript |
| Visualization | Chart.js |
| Database | SQLite |
| Deployment | Render, Gunicorn, WhiteNoise |

---

## 2. Machine Learning & Results

### Dataset and Preprocessing

The project uses the IBM Telco Customer Churn dataset.

| Dataset Information | Value |
|---|---|
| Total Records | 7,043 |
| Training Records | 5,634 |
| Testing Records | 1,409 |
| Churned Customers | 1,869 |
| Historical Churn Rate | 26.54% |
| Model Input Features | 19 |

Preprocessing includes missing-value handling, numerical scaling and categorical encoding.

A Scikit-learn ColumnTransformer and Pipeline are used to keep preprocessing inside the training and cross-validation process and prevent data leakage.

### Model Training

Five models were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Calibrated SVM
- XGBoost

XGBoost was selected based on its cross-validation composite score.

The model uses stratified cross-validation and out-of-fold predictions for threshold selection.

### Model Performance

Results on the untouched held-out test dataset:

| Metric | Result |
|---|---|
| Accuracy | 77.22% |
| Precision | 55.19% |
| Recall | 75.40% |
| F1-Score | 0.6373 |
| ROC-AUC | 0.8472 |
| PR-AUC | 0.6630 |

The operating classification threshold is 0.32, selected using training-data OOF predictions.

### Advanced Analysis

- **Probability Calibration:** Compares raw XGBoost, Sigmoid and Isotonic probability estimates. The raw model and Sigmoid achieved a Brier Score of 0.1347.
- **Lift Analysis:** Targeting the top 20% highest-risk customers captures 51.34% of actual churners in the test dataset, with 2.57× lift.
- **ROI Simulation:** An OOF-selected threshold of 0.15 produces an estimated test-set net profit of $52,710 compared with $48,031 at the existing 0.32 threshold, under the default campaign assumptions.
- **SHAP Explainability:** Identifies important churn-related model features, including Contract Type, Tenure and Internet Service.
- **K-Means Segmentation:** Groups customers into four segments using tenure, MonthlyCharges and TotalCharges.
- **Data Drift:** Uses Population Stability Index to compare incoming customer data against the training distribution.
- **Uplift Modeling:** Includes an experimental T-Learner using simulated treatment data. It does not establish real-world causal effectiveness.

---

## 3. Application Screenshots

### Overview Dashboard

![Overview Dashboard](docs/screenshots/01_overview_dashboard.png)

### Model Performance and ROI Simulator

![Model Performance and ROI Simulator](docs/screenshots/02_model_performance_roi.png)

### Customer Segmentation

![Customer Segmentation](docs/screenshots/03_customer_segments.png)

### Interactive Project Guide

![Interactive Project Guide](docs/screenshots/04_project_guide.png)

---

## 4. Installation and Execution

### Prerequisites

- Python 3.11 or compatible version.
- Git.
- Windows PowerShell or a compatible terminal.

### Clone the Repository

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ClientPulse
```

### Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
pip install -r requirements.txt
```

### Apply Database Migrations

```powershell
python backend\manage.py migrate
```

### Run the Application

```powershell
python backend\manage.py runserver 127.0.0.1:8000
```

Open:

http://127.0.0.1:8000

### Run Tests

```powershell
python backend\manage.py check
python backend\manage.py test predictor
```

The latest reported backend test run completed with 24 passing tests.

### Deployment

The repository includes Render deployment configuration through render.yaml and build.sh.

The application is prepared for deployment, but a live deployment has not yet been completed.

### Limitations

- The project uses a static historical dataset, not live customer data.
- Actual retention campaign outcomes are not available in the dataset.
- ROI results are estimates based on user-defined campaign assumptions.
- Uplift modeling uses simulated treatment data.
- PSI identifies input distribution changes but does not independently establish model accuracy degradation.

---

**ClientPulse – Turning Customer Data into Churn Insights and Better Retention Decisions.**
