from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


def build_model_specs(random_state: int = 42) -> dict[str, Pipeline]:
    """Build the current baseline model registry used in experiments."""
    scaled_models = {"Linear Regression", "SVR"}
    estimators = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=5,
            random_state=random_state,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=140,
            max_depth=16,
            min_samples_leaf=3,
            n_jobs=1,
            random_state=random_state,
        ),
        "SVR": SVR(C=10.0, epsilon=0.1, kernel="rbf"),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=160,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
        ),
    }

    specs: dict[str, Pipeline] = {}
    for model_name, estimator in estimators.items():
        if model_name in scaled_models:
            specs[model_name] = Pipeline(
                [
                    (
                        "preprocess",
                        ColumnTransformer(
                            [("scale", StandardScaler(), slice(0, None))],
                            remainder="drop",
                        ),
                    ),
                    ("model", estimator),
                ]
            )
        else:
            specs[model_name] = Pipeline([("model", estimator)])

    return specs


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split sequential data without shuffling."""
    split_idx = int(len(X) * (1 - test_size))
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]


def run_model(
    base_pipeline: Pipeline,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    svr_max_train_samples: int = 8000,
) -> tuple[Pipeline, np.ndarray, int]:
    """Fit a cloned pipeline and return predictions plus the effective train size."""
    pipeline = clone(base_pipeline)
    train_count = len(X_train)

    if model_name == "SVR" and len(X_train) > svr_max_train_samples:
        sampled_index = np.linspace(0, len(X_train) - 1, svr_max_train_samples, dtype=int)
        X_fit = X_train.iloc[sampled_index]
        y_fit = y_train.iloc[sampled_index]
        train_count = len(X_fit)
    else:
        X_fit = X_train
        y_fit = y_train

    pipeline.fit(X_fit, y_fit)
    predictions = pipeline.predict(X_test)
    return pipeline, predictions, train_count
