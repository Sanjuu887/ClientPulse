"""
Leakage-free preprocessing and stratified data splitting for ClientPulse.

All statistical transformations (imputation, scaling, one-hot encoding) are built
as a scikit-learn ColumnTransformer so they are fitted strictly on training folds
and serialized inside the final model Pipeline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .data_utils import (
        CATEGORICAL_FEATURES,
        MODEL_FEATURES,
        NUMERIC_FEATURES,
        TARGET_COLUMN,
        load_telco_data,
    )
except ImportError:
    from data_utils import (
        CATEGORICAL_FEATURES,
        MODEL_FEATURES,
        NUMERIC_FEATURES,
        TARGET_COLUMN,
        load_telco_data,
    )


def build_preprocessor(
    numeric_features: List[str] | None = None,
    categorical_features: List[str] | None = None,
) -> ColumnTransformer:
    """
    Create a leakage-free ColumnTransformer for Telco churn features.

    Why ColumnTransformer + Pipeline?
        Putting imputation, scaling, and one-hot encoding inside a Pipeline
        guarantees they are fitted ONLY on training data inside every CV fold,
        and serialized alongside the classifier so inference matches training.

    Numeric features receive median imputation and standard scaling.
    Categorical features receive most-frequent imputation and one-hot encoding
    with unknown-category tolerance for safe production inference.
    """
    num_cols = numeric_features if numeric_features is not None else NUMERIC_FEATURES
    cat_cols = categorical_features if categorical_features is not None else CATEGORICAL_FEATURES

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform a stratified train/test split on the cleaned dataframe.

    The test set is strictly held out until final evaluation. Threshold tuning
    and hyperparameter search happen exclusively within the training set via
    stratified cross-validation.
    """
    X = df[MODEL_FEATURES].copy()
    y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0}).astype(int)

    # Stratified split preserves the ~26.5% churn ratio across both train and test sets,
    # avoiding distorted minority-class metrics from an unbalanced random split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def load_and_split_data(
    csv_path: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series], pd.DataFrame, Dict[str, object]]:
    """Load the dataset, validate schema, and return stratified splits plus report."""
    df, quality_report = load_telco_data(csv_path)
    splits = split_dataset(df, test_size=test_size, random_state=random_state)
    return splits, df, quality_report
