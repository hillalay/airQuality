from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset and apply the project preprocessing defaults."""
    df = pd.read_csv(csv_path)
    if "No" in df.columns:
        df = df.drop(columns=["No"])

    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
    if bool_cols:
        df[bool_cols] = df[bool_cols].astype(int)

    return sort_dataset(df)


def sort_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Sort rows chronologically, grouped by station when encoded station columns exist."""
    sort_cols = [col for col in ["year", "month", "day", "hour"] if col in df.columns]
    station_cols = [col for col in df.columns if col.startswith("station_")]

    if station_cols:
        result = df.copy()
        result["_station_group"] = result[station_cols].idxmax(axis=1)
        return result.sort_values(["_station_group", *sort_cols]).reset_index(drop=True)

    if sort_cols:
        return df.sort_values(sort_cols).reset_index(drop=True)

    return df.copy()
