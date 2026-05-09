from __future__ import annotations
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.base import clone
import pandas as pd
import numpy as np

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


CLASS_TARGET = "air_quality_label"
REGRESSION_TARGET = "PM2.5"
LEAKAGE_COLUMNS = ["PM2.5", "air_quality_class", "air_quality_label"]
TIME_COLUMNS = ["year", "month", "day", "hour"]
STATION_PREFIX = "station_"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run cross-validation, LOSO, and overfitting checks for the PM2.5 project."
    )
    parser.add_argument("--classification-data",
                        default="data/processed/air_quality_with_classes.csv")
    parser.add_argument(
        "--regression-data", default="data/processed/air_quality_all_clean_encoded.csv")
    parser.add_argument("--output-dir", default="results/validation")
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional chronological row cap for quick validation. 0 means use all rows.",
    )
    parser.add_argument(
        "--loso-max-train-rows",
        type=int,
        default=120000,
        help="Cap LOSO training rows per fold for runtime. 0 means no cap.",
    )
    parser.add_argument(
        "--regression-horizon",
        type=int,
        default=1,
        help="Forecast horizon used for validation checks.",
    )
    return parser.parse_args()


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    sort_cols = [col for col in TIME_COLUMNS if col in df.columns]
    if sort_cols:
        return df.sort_values(sort_cols).reset_index(drop=True)
    return df.reset_index(drop=True)


def convert_bool_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    bool_cols = result.select_dtypes(include=["bool"]).columns.tolist()
    if bool_cols:
        result[bool_cols] = result[bool_cols].astype(int)
    return result


def apply_row_cap(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if max_rows and len(df) > max_rows:
        return df.iloc[:max_rows].copy()
    return df


def station_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.startswith(STATION_PREFIX)]


def station_name_from_row(row: pd.Series, station_cols: list[str]) -> str:
    active = row[station_cols].astype(float)
    if active.max() <= 0:
        return "onehot_reference_station"
    return active.idxmax().replace(STATION_PREFIX, "")


def add_station_group(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    cols = station_columns(result)
    if not cols:
        result["_station_group"] = "station_unavailable"
        return result
    result["_station_group"] = result[cols].apply(
        lambda row: station_name_from_row(row, cols), axis=1
    )
    return result


def chronological_split(
    X: pd.DataFrame, y: pd.Series, test_size: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    split_idx = int(len(X) * (1.0 - test_size))
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]


def classification_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    df = sort_chronologically(convert_bool_columns(df))
    if CLASS_TARGET not in df.columns:
        raise ValueError(
            f"Missing classification target column: {CLASS_TARGET}")
    df = add_station_group(df)
    y = df[CLASS_TARGET].astype(int)
    groups = df["_station_group"].copy()
    drop_cols = [col for col in [*LEAKAGE_COLUMNS,
                                 "_station_group"] if col in df.columns]
    X = df.drop(columns=drop_cols)
    return X, y, groups


def regression_frame(
    df: pd.DataFrame, horizon: int
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    df = add_station_group(sort_chronologically(convert_bool_columns(df)))
    target_col = f"target_t_plus_{horizon}"
    df[target_col] = df.groupby("_station_group")[
        REGRESSION_TARGET].shift(-horizon)
    df = df.dropna(subset=[target_col]).copy()
    y = df[target_col]
    groups = df["_station_group"].copy()
    drop_cols = [target_col, "_station_group"]
    X = df.drop(columns=[col for col in drop_cols if col in df.columns])
    return X, y, groups


def sample_training_rows(
    X: pd.DataFrame, y: pd.Series, max_rows: int
) -> tuple[pd.DataFrame, pd.Series]:
    if not max_rows or len(X) <= max_rows:
        return X, y
    idx = np.linspace(0, len(X) - 1, max_rows, dtype=int)
    return X.iloc[idx], y.iloc[idx]


def classification_metrics(
    model: HistGradientBoostingClassifier, X: pd.DataFrame, y: pd.Series
) -> dict[str, float]:
    pred = model.predict(X)
    row = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(precision_score(y, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }
    try:
        proba = model.predict_proba(X)
        row["roc_auc_ovr_macro"] = float(
            roc_auc_score(y, proba, multi_class="ovr", average="macro")
        )
    except Exception:
        row["roc_auc_ovr_macro"] = math.nan
    return row


def regression_metrics(
    model: RandomForestRegressor, X: pd.DataFrame, y: pd.Series
) -> dict[str, float]:
    pred = model.predict(X)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)),
    }


def run_classification_validation(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv_splits: int,
    test_size: float,
    loso_max_train_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model = HistGradientBoostingClassifier(random_state=42)

    cv_rows: list[dict[str, object]] = []
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        fold_model = clone(model)
        start = time.perf_counter()
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        train_time = time.perf_counter() - start
        row = {"fold": fold, "train_rows": len(
            train_idx), "test_rows": len(test_idx)}
        row["training_time_sec"] = train_time
        row.update(classification_metrics(
            fold_model, X.iloc[test_idx], y.iloc[test_idx]))
        cv_rows.append(row)

    X_train, X_test, y_train, y_test = chronological_split(X, y, test_size)
    holdout_model = clone(model).fit(X_train, y_train)
    overfit_row = {
        "model": "HistGradientBoostingClassifier",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    for prefix, X_part, y_part in [
        ("train", X_train, y_train),
        ("test", X_test, y_test),
    ]:
        metrics = classification_metrics(holdout_model, X_part, y_part)
        overfit_row.update(
            {f"{prefix}_{key}": value for key, value in metrics.items()})

    loso_rows: list[dict[str, object]] = []
    for station in sorted(groups.unique()):
        train_mask = groups != station
        test_mask = groups == station
        X_train_fold, y_train_fold = sample_training_rows(
            X.loc[train_mask], y.loc[train_mask], loso_max_train_rows
        )
        fold_model = clone(model)
        start = time.perf_counter()
        fold_model.fit(X_train_fold, y_train_fold)
        train_time = time.perf_counter() - start
        row = {
            "held_out_station": station,
            "train_rows": len(X_train_fold),
            "test_rows": int(test_mask.sum()),
            "training_time_sec": train_time,
        }
        row.update(classification_metrics(
            fold_model, X.loc[test_mask], y.loc[test_mask]))
        loso_rows.append(row)

    return pd.DataFrame(cv_rows), pd.DataFrame([overfit_row]), pd.DataFrame(loso_rows)


def run_regression_validation(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv_splits: int,
    test_size: float,
    loso_max_train_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model = RandomForestRegressor(
        n_estimators=80,
        max_depth=16,
        min_samples_leaf=3,
        n_jobs=1,
        random_state=42,
    )

    cv_rows: list[dict[str, object]] = []
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        fold_model = clone(model)
        start = time.perf_counter()
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        train_time = time.perf_counter() - start
        row = {"fold": fold, "train_rows": len(
            train_idx), "test_rows": len(test_idx)}
        row["training_time_sec"] = train_time
        row.update(regression_metrics(
            fold_model, X.iloc[test_idx], y.iloc[test_idx]))
        cv_rows.append(row)

    X_train, X_test, y_train, y_test = chronological_split(X, y, test_size)
    holdout_model = clone(model).fit(X_train, y_train)
    overfit_row = {
        "model": "RandomForestRegressor",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    for prefix, X_part, y_part in [
        ("train", X_train, y_train),
        ("test", X_test, y_test),
    ]:
        metrics = regression_metrics(holdout_model, X_part, y_part)
        overfit_row.update(
            {f"{prefix}_{key}": value for key, value in metrics.items()})

    loso_rows: list[dict[str, object]] = []
    for station in sorted(groups.unique()):
        train_mask = groups != station
        test_mask = groups == station
        X_train_fold, y_train_fold = sample_training_rows(
            X.loc[train_mask], y.loc[train_mask], loso_max_train_rows
        )
        fold_model = clone(model)
        start = time.perf_counter()
        fold_model.fit(X_train_fold, y_train_fold)
        train_time = time.perf_counter() - start
        row = {
            "held_out_station": station,
            "train_rows": len(X_train_fold),
            "test_rows": int(test_mask.sum()),
            "training_time_sec": train_time,
        }
        row.update(regression_metrics(
            fold_model, X.loc[test_mask], y.loc[test_mask]))
        loso_rows.append(row)

    return pd.DataFrame(cv_rows), pd.DataFrame([overfit_row]), pd.DataFrame(loso_rows)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    class_df = apply_row_cap(
        pd.read_csv(args.classification_data), max_rows=args.max_rows
    )
    X_cls, y_cls, groups_cls = classification_frame(class_df)
    cls_cv, cls_overfit, cls_loso = run_classification_validation(
        X_cls,
        y_cls,
        groups_cls,
        cv_splits=args.cv_splits,
        test_size=args.test_size,
        loso_max_train_rows=args.loso_max_train_rows,
    )
    cls_cv.to_csv(output_dir / "classification_timeseries_cv.csv", index=False)
    cls_overfit.to_csv(
        output_dir / "classification_overfitting_check.csv", index=False)
    cls_loso.to_csv(output_dir / "classification_loso.csv", index=False)

    reg_df = apply_row_cap(pd.read_csv(
        args.regression_data), max_rows=args.max_rows)
    X_reg, y_reg, groups_reg = regression_frame(
        reg_df, horizon=args.regression_horizon)
    reg_cv, reg_overfit, reg_loso = run_regression_validation(
        X_reg,
        y_reg,
        groups_reg,
        cv_splits=args.cv_splits,
        test_size=args.test_size,
        loso_max_train_rows=args.loso_max_train_rows,
    )
    reg_cv.to_csv(output_dir / "regression_timeseries_cv.csv", index=False)
    reg_overfit.to_csv(
        output_dir / "regression_overfitting_check.csv", index=False)
    reg_loso.to_csv(output_dir / "regression_loso.csv", index=False)

    print(f"Validation outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
