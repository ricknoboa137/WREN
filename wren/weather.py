"""Weather-station soil data loading, aggregation, and temporal matching to NDMI.

Consolidated from the ``MoistureLSTM`` notebook.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


SOIL_COLS = ["soil_moisture", "soil_temperature"]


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
    for item in ndmi_items:
        m = daily[
            (daily["station_name"] == station_name)
            & (daily["year"] == item["year"])
            & (daily["month"] == item["month"])
            & (daily["day"] == item["day"])
        ]
        if m.empty:
            continue
        entry = {
            "ndmi": item["ndmi"],
            "valid_mask": item["valid_mask"],
            "year": item["year"], "month": item["month"], "day": item["day"],
        }
        for col in value_cols:
            entry[col] = float(m[col].iloc[0])
        matched.append(entry)
    print(f"Matched {len(matched)} / {len(ndmi_items)} NDMI images to '{station_name}' soil data.")
    return matched
