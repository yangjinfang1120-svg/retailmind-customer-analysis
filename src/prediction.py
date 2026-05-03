"""Modeling utilities for customer value prediction."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FEATURE_COLUMNS = [
    "recency",
    "frequency",
    "monetary",
    "R_score",
    "F_score",
    "M_score",
    "total_orders",
    "total_items",
    "avg_quantity",
    "avg_unit_price",
    "avg_order_value",
    "max_order_value",
    "distinct_products",
    "distinct_countries",
    "segment",
    "primary_country",
]

NUMERIC_FEATURES = [
    "recency",
    "frequency",
    "monetary",
    "R_score",
    "F_score",
    "M_score",
    "total_orders",
    "total_items",
    "avg_quantity",
    "avg_unit_price",
    "avg_order_value",
    "max_order_value",
    "distinct_products",
    "distinct_countries",
]

CATEGORICAL_FEATURES = ["segment", "primary_country"]


def label_high_value_customers(
    df: pd.DataFrame,
    amount_col: str = "monetary",
    quantile: float = 0.75,
) -> tuple[pd.DataFrame, float]:
    """Label customers whose cumulative spend is above the configured threshold."""
    labeled = df.copy()
    threshold = labeled[amount_col].quantile(quantile)
    labeled["high_value_flag"] = (labeled[amount_col] >= threshold).astype(int)
    return labeled, float(threshold)


def build_baseline_pipeline(random_state: int = 42) -> Pipeline:
    """Create the same preprocessing and model pipeline used in the notebook."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=random_state,
        class_weight="balanced",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def train_baseline_classifier(
    model_df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Train the project baseline classifier and return train/test splits."""
    X = model_df[FEATURE_COLUMNS]
    y = model_df["high_value_flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_baseline_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)
    return pipeline, X_train, X_test, y_train, y_test


def evaluate_classifier(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, object]:
    """Compute the same summary metrics displayed in the notebook."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    return {
        "classification_report": classification_report(y_test, y_pred, digits=4),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def build_prediction_output(
    pipeline: Pipeline,
    model_df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate a customer-level prediction output table for downstream use."""
    output = model_df.copy()
    output["predicted_high_value_probability"] = pipeline.predict_proba(
        output[FEATURE_COLUMNS]
    )[:, 1]
    output["predicted_high_value_flag"] = pipeline.predict(output[FEATURE_COLUMNS])

    columns = [
        "CustomerID",
        "segment",
        "recency",
        "frequency",
        "monetary",
        "high_value_flag",
        "predicted_high_value_flag",
        "predicted_high_value_probability",
    ]
    return output[columns].sort_values(
        "predicted_high_value_probability", ascending=False
    )
