from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DEPS = PROJECT_ROOT / ".pydeps"
if LOCAL_DEPS.exists():
    sys.path.append(str(LOCAL_DEPS))

import pandas as pd
from sklearn.pipeline import Pipeline
from create_targets import add_targets, get_feature_columns
from evaluate_models import compute_feature_importance, evaluate_predictions
from feature_selection import build_comparison_row, select_features
from preprocess import load_dataset
from train_models import build_model_specs, chronological_split, run_model

HORIZONS = (1, 8, 24)
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "pilot_clean_encoded.csv"
OUTPUT_DIRNAME = PROJECT_ROOT / "results" / "pilot"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PM2.5 multi-horizon regression experiments."
    )
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA_PATH),
        help="Input CSV path. Defaults to the pilot dataset for faster iteration.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIRNAME),
        help="Directory where result files will be written.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Chronological test split ratio.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=12,
        help="Number of features to keep during mutual-information selection.",
    )
    parser.add_argument(
        "--svr-max-train-samples",
        type=int,
        default=8000,
        help="Cap the SVR training size so experiments stay tractable.",
    )
    return parser.parse_args()


def build_report(
    dataset_name: str,
    baseline_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    feature_rankings: dict[int, pd.DataFrame],
    importance_df: pd.DataFrame,
) -> str:
    lines: list[str] = []
    lines.append("# Models / Experimental Results / Comparison")
    lines.append("")
    lines.append(f"Dataset used for the experiments: `{dataset_name}`.")
    lines.append(
        "Targets were created as PM2.5 forecasts for t+1, t+8, and t+24 hours using chronological ordering."
    )
    lines.append(
        "A chronological 80/20 train-test split was used to avoid leaking future observations into training."
    )
    lines.append("")
    lines.append("## Models")
    lines.append(
        "The following regressors were evaluated: Linear Regression, Decision Tree Regressor, Random Forest Regressor, SVR, and Gradient Boosting Regressor."
    )
    lines.append(
        "MAE, RMSE, and R2 were reported for each horizon. Lower MAE/RMSE and higher R2 indicate better performance."
    )
    lines.append("")
    lines.append("## Experimental Results")
    for horizon in HORIZONS:
        baseline_best = (
            baseline_df[baseline_df["horizon"] == horizon]
            .sort_values("RMSE", ascending=True)
            .iloc[0]
        )
        selected_best = (
            selected_df[selected_df["horizon"] == horizon]
            .sort_values("RMSE", ascending=True)
            .iloc[0]
        )
        lines.append(
            f"For t+{horizon}, the best baseline model was {baseline_best['model']} with RMSE={baseline_best['RMSE']:.3f}, "
            f"MAE={baseline_best['MAE']:.3f}, and R2={baseline_best['R2']:.3f}."
        )
        lines.append(
            f"After feature selection, the best model was {selected_best['model']} with RMSE={selected_best['RMSE']:.3f}, "
            f"MAE={selected_best['MAE']:.3f}, and R2={selected_best['R2']:.3f}."
        )
    lines.append("")
    lines.append("## Comparison")
    for _, row in comparison_df.iterrows():
        direction = "improved" if row["rmse_delta"] < 0 else "worsened"
        lines.append(
            f"For t+{int(row['horizon'])}, feature selection {direction} the best RMSE by {abs(row['rmse_delta']):.3f} "
            f"({row['baseline_best_model']} -> {row['selected_best_model']})."
        )
    lines.append("")
    lines.append("## Selected Features")
    for horizon in HORIZONS:
        top_features = feature_rankings[horizon].head(5)["feature"].tolist()
        lines.append(f"Top selected features for t+{horizon}: {', '.join(top_features)}.")
    lines.append("")
    lines.append("## Best-Model Interpretation")
    best_row = comparison_df.sort_values("selected_best_rmse", ascending=True).iloc[0]
    best_importance = importance_df[
        (importance_df["horizon"] == best_row["horizon"])
        & (importance_df["model"] == best_row["selected_best_model"])
    ].head(5)
    top_pairs = ", ".join(
        f"{row.feature} ({row.importance_mean:.3f})" for row in best_importance.itertuples()
    )
    lines.append(
        f"The strongest selected-model result came from {best_row['selected_best_model']} at t+{int(best_row['horizon'])}. "
        f"The most influential features according to permutation importance were {top_pairs}."
    )
    lines.append("")
    lines.append("These paragraphs can be adapted directly into the report's Models, Experimental Results, and Comparison sections.")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = add_targets(load_dataset(data_path), HORIZONS)
    feature_columns = get_feature_columns(df, HORIZONS)
    model_specs = build_model_specs()

    baseline_rows: list[dict[str, object]] = []
    selected_rows: list[dict[str, object]] = []
    selection_tables: list[pd.DataFrame] = []
    importance_tables: list[pd.DataFrame] = []
    trained_selected_models: dict[int, tuple[str, Pipeline, pd.DataFrame, pd.Series]] = {}
    feature_rankings: dict[int, pd.DataFrame] = {}

    for horizon in HORIZONS:
        target_name = f"target_t_plus_{horizon}"
        horizon_df = df.dropna(subset=[target_name]).copy()
        X = horizon_df[feature_columns]
        y = horizon_df[target_name]
        X_train, X_test, y_train, y_test = chronological_split(X, y, args.test_size)

        X_train_sel, X_test_sel, selected_table = select_features(
            X_train, y_train, X_test, args.top_k
        )
        selected_table.insert(0, "horizon", horizon)
        selection_tables.append(selected_table)
        feature_rankings[horizon] = selected_table[selected_table["selected"]].copy()

        best_selected_rmse = float("inf")
        best_selected_bundle: tuple[str, Pipeline, pd.DataFrame, pd.Series] | None = None

        for model_name, pipeline in model_specs.items():
            trained_model, predictions, train_count = run_model(
                pipeline,
                model_name,
                X_train,
                y_train,
                X_test,
                args.svr_max_train_samples,
            )
            metrics = evaluate_predictions(y_test, predictions)
            baseline_rows.append(
                {
                    "dataset": data_path.name,
                    "variant": "baseline",
                    "horizon": horizon,
                    "model": model_name,
                    "train_rows": train_count,
                    "test_rows": len(X_test),
                    **metrics,
                }
            )

            trained_selected, selected_predictions, selected_train_count = run_model(
                pipeline,
                model_name,
                X_train_sel,
                y_train,
                X_test_sel,
                args.svr_max_train_samples,
            )
            selected_metrics = evaluate_predictions(y_test, selected_predictions)
            selected_rows.append(
                {
                    "dataset": data_path.name,
                    "variant": "selected",
                    "horizon": horizon,
                    "model": model_name,
                    "train_rows": selected_train_count,
                    "test_rows": len(X_test_sel),
                    "selected_feature_count": X_train_sel.shape[1],
                    **selected_metrics,
                }
            )

            if selected_metrics["RMSE"] < best_selected_rmse:
                best_selected_rmse = selected_metrics["RMSE"]
                best_selected_bundle = (model_name, trained_selected, X_test_sel, y_test)

        if best_selected_bundle is None:
            raise RuntimeError(f"No selected model was trained for horizon {horizon}.")
        trained_selected_models[horizon] = best_selected_bundle

    baseline_df = pd.DataFrame(baseline_rows).sort_values(["horizon", "RMSE", "model"])
    selected_df = pd.DataFrame(selected_rows).sort_values(["horizon", "RMSE", "model"])
    selection_df = pd.concat(selection_tables, ignore_index=True)

    comparison_rows: list[dict[str, object]] = []
    for horizon in HORIZONS:
        baseline_best = baseline_df[baseline_df["horizon"] == horizon].iloc[0]
        selected_best = selected_df[selected_df["horizon"] == horizon].iloc[0]
        comparison_rows.append(build_comparison_row(horizon, baseline_best, selected_best))

        model_name, trained_model, X_test_sel, y_test = trained_selected_models[horizon]
        importance_tables.append(
            compute_feature_importance(
                trained_model, X_test_sel, y_test, horizon=horizon, model_name=model_name
            )
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("horizon")
    importance_df = pd.concat(importance_tables, ignore_index=True)

    baseline_df.to_csv(output_dir / "baseline_metrics.csv", index=False)
    selected_df.to_csv(output_dir / "selected_metrics.csv", index=False)
    comparison_df.to_csv(output_dir / "feature_selection_comparison.csv", index=False)
    selection_df.to_csv(output_dir / "selected_features.csv", index=False)
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)

    report_text = build_report(
        dataset_name=data_path.name,
        baseline_df=baseline_df,
        selected_df=selected_df,
        comparison_df=comparison_df,
        feature_rankings=feature_rankings,
        importance_df=importance_df,
    )
    (output_dir / "report_draft.md").write_text(report_text, encoding="utf-8")

    print(f"Saved results to {output_dir.resolve()}")
    print("")
    print("Best selected-model RMSE values by horizon:")
    print(selected_df.groupby("horizon").first()[["model", "RMSE", "MAE", "R2"]].to_string())


if __name__ == "__main__":
    main()
