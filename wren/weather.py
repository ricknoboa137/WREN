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


# --- Daily station table with the extra variables (rain, soil profile, drought) --------
EXTRA_SUFFIX = "_extra_daily.csv"
# Inputs known on the date of the last image (the "weather v2" vector of the models).
AUX_V2 = ["air_temperature", "relative_humidity", "soil_moisture", "soil_temperature",
          "soil_moisture_30", "soil_moisture_60", "drought_index", "water_deficit_35",
          "rain_7d", "rain_30d", "rain_since_previous", "gap_days"]
INTERVAL_NAMES = ["rain", "t_mean", "rh_mean", "vpd_mean", "gdd", "sm_change", "sm30_change",
                  "drought_index_change", "water_deficit_change"]


def extra_csv_for(weather_csv: str) -> str:
    """data/weather/x_weather_daily.csv -> data/weather/x_extra_daily.csv"""
    return weather_csv.replace("_weather_daily.csv", EXTRA_SUFFIX)


def load_daily_table(weather_csv: str, extra_csv: str = None) -> pd.DataFrame:
    """One row per calendar day (index: datetime.date), every station variable.

    Base variables are the daily means of scripts/download_weather.py; the extra
    file (scripts/download_extra_weather.py) adds daily rain (mm, missing when the
    hourly record is incomplete), soil moisture at 20-75 cm, the drought index and
    the soil water deficit. Adds the vapor-pressure deficit (kPa) and growing
    degree days (base 5 C). Days without readings are NaN.
    """
    import datetime as _dt
    b = pd.read_csv(weather_csv)
    b["date"] = [_dt.date(int(y), int(m), int(d)) for y, m, d in zip(b.year, b.month, b.day)]
    cols = ["air_temperature", "relative_humidity", "soil_moisture", "soil_temperature"]
    t = b.groupby("date")[cols].mean()
    x = pd.read_csv(extra_csv or extra_csv_for(weather_csv))
    x["date"] = pd.to_datetime(x["date"]).dt.date
    t = t.join(x.set_index("date").drop(columns=["precipitation_hours"], errors="ignore"), how="outer")
    t = t.rename(columns={"precipitation": "rain"})
    days = [t.index.min() + _dt.timedelta(days=k) for k in range((t.index.max() - t.index.min()).days + 1)]
    t = t.reindex(days)
    T, RH = t["air_temperature"], t["relative_humidity"]
    t["vpd"] = 0.6108 * np.exp(17.27 * T / (T + 237.3)) * (1 - RH / 100.0)
    t["gdd"] = (T - 5.0).clip(lower=0)
    return t


def _window(t: pd.DataFrame, d0, d1) -> pd.DataFrame:
    """Days in (d0, d1]."""
    import datetime as _dt
    return t.loc[d0 + _dt.timedelta(days=1):d1]


def rain_sum(t: pd.DataFrame, d0, d1, min_frac: float = 0.8) -> float:
    """Rain (mm) over (d0, d1]; days without a full record are filled with the mean of
    the recorded days of the window, and the window is NaN if under min_frac recorded."""
    r = _window(t, d0, d1)["rain"]
    n = len(r)
    if n == 0:
        return 0.0
    ok = r.notna().sum()
    if ok < min_frac * n:
        return float("nan")
    return float(r.sum() * n / ok)


def _value(t, d, col):
    return float(t[col].get(d, np.nan)) if col in t else float("nan")


def aux_v2(t: pd.DataFrame, d_prev, d_last, d_target) -> List[float]:
    """The AUX_V2 vector of one sample (all known on the date of the last image)."""
    import datetime as _dt
    v = [_value(t, d_last, c) for c in AUX_V2[:8]]
    v += [rain_sum(t, d_last - _dt.timedelta(days=7), d_last),
          rain_sum(t, d_last - _dt.timedelta(days=30), d_last),
          rain_sum(t, d_prev, d_last),
          float((d_target - d_last).days)]
    return v


def interval_summary(t: pd.DataFrame, d0, d1) -> List[float]:
    """INTERVAL_NAMES summaries of the weather over (d0, d1]."""
    s = _window(t, d0, d1)
    ch = lambda c: _value(t, d1, c) - _value(t, d0, c)
    return [rain_sum(t, d0, d1), float(s.air_temperature.mean()), float(s.relative_humidity.mean()),
            float(s.vpd.mean()), float(s.gdd.sum(min_count=1)), ch("soil_moisture"), ch("soil_moisture_30"),
            ch("drought_index"), ch("water_deficit_35")]
