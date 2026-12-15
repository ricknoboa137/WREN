"""Download the extra station variables used by the decomposed forecaster.

Source: the Hungarian drought-monitoring network (https://aszalymonitoring.vizugy.hu,
free, no account), the same service as scripts/download_weather.py. For each
station it writes data/weather/<station>_extra_daily.csv with one row per day:

    precipitation       daily sum of the hourly rainfall (Csapadek60, mm), missing
                        on days with fewer than 20 hourly readings; the number of
                        hourly readings is in precipitation_hours
    soil_moisture_20 .. soil_moisture_75   daily mean soil moisture (V/V %) at 20,
                        30, 45, 60 and 75 cm
    drought_index       daily drought index of the network (Aszalyindex)
    water_deficit_35, water_deficit_80     daily soil water deficit (mm, Vizhiany)

Variables are matched by name and level from getvariables at run time.

Usage (base Anaconda env):
    C:/Users/User/anaconda3/python.exe scripts/download_extra_weather.py \
        --station Csolnok --fromdate 2020-10-01 --todate 2026-12-13
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from download_weather import entries, http_json, resolve_station  # noqa: E402

EXTRA = {   # column -> (API name, level, daily aggregation)
    "precipitation":    ("Csapadek60", None, "sum"),
    "soil_moisture_20": ("Talajnedvess\u00e9g", "20 cm", "mean"),
    "soil_moisture_30": ("Talajnedvess\u00e9g", "30 cm", "mean"),
    "soil_moisture_45": ("Talajnedvess\u00e9g", "45 cm", "mean"),
    "soil_moisture_60": ("Talajnedvess\u00e9g", "60 cm", "mean"),
    "soil_moisture_75": ("Talajnedvess\u00e9g", "75 cm", "mean"),
    "drought_index":    ("Asz\u00e1lyindex", None, "mean"),
    "water_deficit_35": ("V\u00edzhi\u00e1ny", "35 cm", "mean"),
    "water_deficit_80": ("V\u00edzhi\u00e1ny", "80 cm", "mean"),
}


def resolve():
    data = http_json({"view": "getvariables"})
    rows = data["entries"] if isinstance(data, dict) else data
    out = {}
    for col, (name, level, _) in EXTRA.items():
        m = [v for v in rows if v.get("name") == name and (v.get("level") or None) == level]
        if not m:
            raise SystemExit(f"API has no variable '{name}' (level={level}) for {col}")
        out[col] = int(m[0]["varid"])
    return out


def fetch(statid, varid, d0, d1):
    """All readings of one variable over [d0, d1], by year -> DataFrame(date, value)."""
    rec = []
    for y in range(d0.year, d1.year + 1):
        frm, to = max(d0, datetime.date(y, 1, 1)), min(d1, datetime.date(y, 12, 31))
        resp = http_json({"view": "getmeas", "varid": str(varid), "statid": statid,
                          "fromdate": frm.isoformat(), "todate": to.isoformat()})
        for r in entries(resp):
            try:
                rec.append((r["date"][:10], float(r["value"])))
            except (KeyError, TypeError, ValueError):
                continue
        time.sleep(0.5)                       # be polite to a public service
    df = pd.DataFrame(rec, columns=["date", "value"])
    df["date"] = pd.to_datetime(df["date"]).dt.date        # daily variables come as 2026-9-7
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", required=True)
    ap.add_argument("--fromdate", default="2020-10-01")
    ap.add_argument("--todate", default=str(datetime.date.today() - datetime.timedelta(days=1)))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d0, d1 = (datetime.date.fromisoformat(x) for x in (a.fromdate, a.todate))
    statid, _, _ = resolve_station(a.station)
    varids = resolve()
    print("station", a.station, statid, "varids", varids)
    cols = {}
    for col, (_, _, agg) in EXTRA.items():
        df = fetch(statid, varids[col], d0, d1)
        if df.empty:
            print(f"  {col}: no data"); continue
        g = df.groupby("date")["value"]
        cols[col] = g.sum() if agg == "sum" else g.mean()
        if col == "precipitation":
            cols["precipitation_hours"] = g.count()
        print(f"  {col}: {len(df)} readings, {g.ngroups} days")
    out = pd.DataFrame(cols)
    out.index.name = "date"
    # a daily rain sum with missing hours undercounts: keep days with >= 20 hourly readings
    if "precipitation" in out:
        out.loc[out["precipitation_hours"].fillna(0) < 20, "precipitation"] = float("nan")
    out = out.sort_index()
    path = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "data", "weather", f"{a.station.lower()}_extra_daily.csv")
    out.to_csv(path, float_format="%.4f")
    print("wrote", path, out.shape)


if __name__ == "__main__":
    main()
