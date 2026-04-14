from __future__ import annotations

import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_regression


def select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    top_k: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select the top-k features using mutual information scores."""
    selector = SelectKBest(score_func=mutual_info_regression, k=min(top_k, X_train.shape[1]))
    selector.fit(X_train, y_train)
    support = selector.get_support()

    selected = pd.DataFrame(
        {
            "feature": X_train.columns,
            "score": selector.scores_,
            "selected": support,
        }
    ).sort_values(["selected", "score"], ascending=[False, False])

    selected_columns = selected.loc[selected["selected"], "feature"].tolist()
    return X_train[selected_columns], X_test[selected_columns], selected


def build_comparison_row(
    horizon: int,
    baseline_best: pd.Series,
    selected_best: pd.Series,
) -> dict[str, object]:
    """Build a compact comparison row for baseline vs selected-feature results."""
    return {
        "horizon": horizon,
        "baseline_best_model": baseline_best["model"],
        "baseline_best_rmse": baseline_best["RMSE"],
        "selected_best_model": selected_best["model"],
        "selected_best_rmse": selected_best["RMSE"],
        "rmse_delta": selected_best["RMSE"] - baseline_best["RMSE"],
    }
