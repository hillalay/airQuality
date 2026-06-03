from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RUNTIME_SUMMARY_PATH = Path("results") / "runtime_summary.csv"
RUNTIME_FIGURE_PATH = Path("results") / "runtime_comparison.png"


def format_duration(seconds: float) -> str:
    if seconds >= 60:
        minutes = int(seconds // 60)
        remaining_seconds = int(round(seconds % 60))
        return f"{minutes}m {remaining_seconds:02d}s"
    return f"{seconds:.2f}s"


def _runtime_from_row(row: pd.Series) -> float | None:
    if "runtime_seconds" in row and pd.notna(row["runtime_seconds"]):
        return float(row["runtime_seconds"])

    training = row.get("training_time_sec")
    testing = row.get("testing_time_sec")
    if pd.notna(training) and pd.notna(testing):
        return float(training) + float(testing)
    if pd.notna(training):
        return float(training)
    return None


def _collect_classification_rows(csv_path: Path) -> list[dict[str, object]]:
    df = pd.read_csv(csv_path)
    rows: list[dict[str, object]] = []
    for _, row in df.iterrows():
        runtime_seconds = _runtime_from_row(row)
        if runtime_seconds is None:
            continue

        metric_name = "macro_f1" if "macro_f1" in df.columns else "accuracy"
        rows.append(
            {
                "model": row["model"],
                "task_type": "classification",
                "horizon": "",
                "experiment_name": csv_path.parent.name,
                "main_metric_name": metric_name,
                "main_metric_value": float(row[metric_name]),
                "runtime_seconds": runtime_seconds,
            }
        )
    return rows


def _collect_regression_rows(csv_path: Path) -> list[dict[str, object]]:
    df = pd.read_csv(csv_path)
    if "runtime_seconds" not in df.columns:
        return []

    rows: list[dict[str, object]] = []
    for _, row in df.iterrows():
        if pd.isna(row["runtime_seconds"]):
            continue

        variant = row.get("variant", csv_path.stem.replace("_metrics", ""))
        horizon = row.get("horizon", "")
        rows.append(
            {
                "model": row["model"],
                "task_type": "regression",
                "horizon": horizon,
                "experiment_name": f"{csv_path.parent.name}_{variant}_t+{horizon}",
                "main_metric_name": "RMSE",
                "main_metric_value": float(row["RMSE"]),
                "runtime_seconds": float(row["runtime_seconds"]),
            }
        )
    return rows


def _is_auxiliary_result(csv_path: Path) -> bool:
    auxiliary_tokens = ("sample", "check")
    return any(
        any(token in part.lower() for token in auxiliary_tokens)
        for part in csv_path.parts
    )


def collect_runtime_summary(extra_result_dirs: list[Path] | None = None) -> pd.DataFrame:
    search_dirs = [
        (Path("results"), False),
        (Path("model_results"), False),
        (Path("model_results_full"), False),
    ]
    if extra_result_dirs:
        search_dirs.extend((result_dir, True) for result_dir in extra_result_dirs)

    rows: list[dict[str, object]] = []
    seen_files: set[Path] = set()
    for result_dir, include_auxiliary in search_dirs:
        if not result_dir.exists():
            continue

        for csv_path in result_dir.rglob("classification_results.csv"):
            if not include_auxiliary and _is_auxiliary_result(csv_path):
                continue
            resolved = csv_path.resolve()
            if resolved in seen_files:
                continue
            seen_files.add(resolved)
            rows.extend(_collect_classification_rows(csv_path))

        for file_name in ("baseline_metrics.csv", "selected_metrics.csv"):
            for csv_path in result_dir.rglob(file_name):
                if not include_auxiliary and _is_auxiliary_result(csv_path):
                    continue
                resolved = csv_path.resolve()
                if resolved in seen_files:
                    continue
                seen_files.add(resolved)
                rows.extend(_collect_regression_rows(csv_path))

    columns = [
        "model",
        "task_type",
        "horizon",
        "experiment_name",
        "main_metric_name",
        "main_metric_value",
        "runtime_seconds",
    ]
    summary_df = pd.DataFrame(rows, columns=columns)
    if summary_df.empty:
        return summary_df

    return summary_df.sort_values(
        ["task_type", "experiment_name", "runtime_seconds", "model"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)


def save_runtime_summary_and_plot(
    extra_result_dirs: list[Path] | None = None,
    summary_path: Path = RUNTIME_SUMMARY_PATH,
    figure_path: Path = RUNTIME_FIGURE_PATH,
) -> pd.DataFrame:
    summary_df = collect_runtime_summary(extra_result_dirs=extra_result_dirs)

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)

    if not summary_df.empty:
        plot_runtime_comparison(summary_df, figure_path)

    return summary_df


def plot_runtime_comparison(summary_df: pd.DataFrame, output_path: Path) -> None:
    plot_df = summary_df.copy()
    plot_df["runtime_seconds"] = plot_df["runtime_seconds"].astype(float)
    plot_df["label"] = plot_df.apply(
        lambda row: f"{row['model']} ({row['experiment_name']})", axis=1
    )
    plot_df = plot_df.sort_values("runtime_seconds", ascending=True)

    width = max(10, min(18, 0.45 * len(plot_df) + 8))
    height = max(5, min(16, 0.38 * len(plot_df) + 2))
    fig, ax = plt.subplots(figsize=(width, height))

    colors = np.where(
        plot_df["runtime_seconds"] == plot_df["runtime_seconds"].max(),
        "#b23a48",
        "#3f7cac",
    )
    ax.barh(plot_df["label"], plot_df["runtime_seconds"], color=colors)

    max_runtime = float(plot_df["runtime_seconds"].max())
    min_runtime = float(plot_df["runtime_seconds"].min())
    use_log_scale = min_runtime > 0 and max_runtime / min_runtime >= 100
    if use_log_scale:
        ax.set_xscale("log")
        ax.set_xlabel("Runtime / calisma suresi (seconds, log scale)")
        ax.set_xlim(left=min_runtime / 1.5, right=max_runtime * 1.8)
    else:
        ax.set_xlabel("Runtime / calisma suresi (seconds)")
        ax.set_xlim(left=0, right=max_runtime * 1.15)

    offset = 1.08 if use_log_scale else max_runtime * 0.015
    for bar, runtime in zip(ax.patches, plot_df["runtime_seconds"], strict=True):
        x_position = runtime * offset if use_log_scale else runtime + offset
        ax.text(
            x_position,
            bar.get_y() + bar.get_height() / 2,
            format_duration(float(runtime)),
            va="center",
            fontsize=9,
        )

    ax.set_ylabel("Model")
    ax.set_title("Model Runtime Comparison", pad=14)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    note = (
        "Scores can be close, but models with much longer runtimes are less practical. "
        "The x-axis uses log scale."
        if use_log_scale
        else "Scores can be close, but models with much longer runtimes are less practical."
    )
    fig.text(0.01, 0.01, note, fontsize=9)

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
