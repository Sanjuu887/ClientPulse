#!/usr/bin/env bash
# Build script for ClientPulse Render deployment

set -o errexit

echo "=== Installing dependencies ==="
pip install --upgrade pip
pip install -r requirements.txt

echo "=== Checking ML model artifact ==="
if [ -f "best_churn_model.pkl" ]; then
    echo "Model artifact found: best_churn_model.pkl"
else
    echo "ERROR: best_churn_model.pkl not found!"
    exit 1
fi

echo "=== Checking generated ML evaluation artifacts ==="
if [ -d "artifacts" ] && [ -f "artifacts/model_comparison.json" ] && [ -f "artifacts/segmentation.json" ]; then
    echo "Evaluation and segmentation artifacts verified."
else
    echo "Generating missing ML artifacts..."
    python src/main.py
fi

echo "=== Collecting static files ==="
cd backend
python manage.py collectstatic --noinput

echo "=== Running database migrations ==="
python manage.py migrate --noinput

echo "=== ClientPulse build complete ==="
