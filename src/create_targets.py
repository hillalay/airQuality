from __future__ import annotations

import pandas as pd


TARGET_COLUMN = "PM2.5"


def add_targets(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 8, 24),
    target_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Create shifted PM2.5 targets for each requested forecasting horizon."""
    station_group = "_station_group" if "_station_group" in df.columns else None
    result = df.copy()

    for horizon in horizons:
        target_name = f"target_t_plus_{horizon}"
        if station_group:
            result[target_name] = result.groupby(station_group)[target_column].shift(-horizon)
        else:
            result[target_name] = result[target_column].shift(-horizon)

    return result


def get_feature_columns(df: pd.DataFrame, horizons: tuple[int, ...]) -> list[str]:
    """Return modeling feature columns after excluding helper and target columns."""
    excluded = {"_station_group", *[f"target_t_plus_{horizon}" for horizon in horizons]}
    return [col for col in df.columns if col not in excluded]
