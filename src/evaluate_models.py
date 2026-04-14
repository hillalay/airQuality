from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute the core regression metrics used across experiments."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(math.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def compute_feature_importance(
    trained_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    horizon: int,
    model_name: str,
    sample_cap: int = 3000,
) -> pd.DataFrame:
    """Estimate permutation importance for the best model of a given horizon."""
    sample_size = min(len(X_test), sample_cap)
    sample_index = np.linspace(0, len(X_test) - 1, sample_size, dtype=int)
    X_sample = X_test.iloc[sample_index]
    y_sample = y_test.iloc[sample_index]

    importance = permutation_importance(
        trained_pipeline,
        X_sample,
        y_sample,
        n_repeats=5,
        random_state=42,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    return pd.DataFrame(
        {
            "horizon": horizon,
            "model": model_name,
            "feature": X_test.columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)


def summarize_best_models(results_df: pd.DataFrame) -> pd.DataFrame:
    """Return the best row per horizon ordered by RMSE."""
    return results_df.sort_values(["horizon", "RMSE", "model"]).groupby("horizon").first()
