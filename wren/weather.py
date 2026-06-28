"""Weather-station soil data loading, aggregation, and temporal matching to NDMI.

Consolidated from the ``MoistureLSTM`` notebook.
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd


SOIL_COLS = ["soil_moisture", "soil_temperature"]
# Meteorological drivers used as predictors (soil temperature tracks air
# temperature + season; soil moisture responds to humidity/air temperature).
WEATHER_FEATURE_COLS = ["air_temperature", "relative_humidity"]


def load_weather(csv_path: str) -> pd.DataFrame:
    """Load the pivoted sensor CSV."""
    return pd.read_csv(csv_path)


def daily_means(df: pd.DataFrame, value_cols: List[str] = SOIL_COLS) -> pd.DataFrame:
    """Collapse sub-daily readings to one row per station/day (mean)."""
    keep = ["station_name", "year", "month", "day"] + value_cols
    return (
        df[keep]
        .groupby(["station_name", "year", "month", "day"])[value_cols]
        .mean()
        .reset_index()
    )


def match_ndmi_to_weather(ndmi_items: List[Dict], daily: pd.DataFrame,
                          station_name: str, value_cols: List[str] = SOIL_COLS
                          ) -> List[Dict]:
    """Pair each preprocessed NDMI image with that day's station soil readings.

    ``ndmi_items`` is the output of :func:`wren.preprocessing.process_folder`.
    Returns a list of dicts holding the NDMI chunk and matched soil values.
    """
    matched: List[Dict] = []
    skipped_nan = 0
    for item in ndmi_items:
        m = daily[
            (daily["station_name"] == station_name)
            & (daily["year"] == item["year"])
            & (daily["month"] == item["month"])
            & (daily["day"] == item["day"])
        ]
        if m.empty:
            continue
        values = {col: float(m[col].iloc[0]) for col in value_cols}
        # The sensor record has occasional gaps; a day with only NaN readings
        # stays NaN after averaging. Training on a NaN target poisons the MSE
        # loss (it becomes NaN, and every metric collapses to null), so drop
        # any sample with a missing label.
        if any(math.isnan(v) for v in values.values()):
            skipped_nan += 1
            continue
        entry = {
            "ndmi": item["ndmi"],
            "valid_mask": item["valid_mask"],
            "year": item["year"], "month": item["month"], "day": item["day"],
        }
        entry.update(values)
        matched.append(entry)
    msg = f"Matched {len(matched)} / {len(ndmi_items)} NDMI images to '{station_name}' soil data."
    if skipped_nan:
        msg += f" ({skipped_nan} dropped for missing soil readings.)"
    print(msg)
    return matched
