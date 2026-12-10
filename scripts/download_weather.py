"""Extend the Csolnok weather-station series from the aszalymonitoring API.

The soil/meteorology record used by WREN comes from the Hungarian drought-
monitoring network (https://aszalymonitoring.vizugy.hu). The data are free and
need no account. The service exposes a small documented JSON API at
``api.php`` (POST, ``view=...``):

    view=getvariables -> measured parameters: varid, name, level, unit, minfreq
    view=getstations  -> stations: statid, name, eovx, eovy
    view=getmeas      -> readings for one parameter:
                         varid (required), statid, fromdate, todate (YYYY-mm-dd)

Readings are hourly. This script collapses them to a daily mean per variable
(exactly reproducing the original dataset: mean of the 24 hourly values), then
appends any *new* days to the pivoted CSV that ``wren`` already consumes, in the
identical column order, leaving every existing row untouched (append-only).

The four variables WREN uses map to these varids. The mapping is *verified at
runtime* against ``getvariables`` (name + measurement level) rather than
trusted blindly -- the server is the source of truth, not this comment.

Usage (base Anaconda env has requests + pandas; no geo stack needed):
    C:/Users/User/anaconda3/python.exe scripts/download_weather.py \
        --csv "C:/Users/User/Documents/Projects/SoilSensor/pivoted_all_data.csv" \
        --station Csolnok --todate 2026-12-31

With no --fromdate it resumes from the day after the station's last row in the
CSV; with no --todate it fetches up to yesterday.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import sys
import time

import requests

API = "https://aszalymonitoring.vizugy.hu/api.php"

# CSV column -> (expected variable name, expected level) used both to pick the
# varid from getvariables and to assert the server still means what we think.
WREN_VARS = {
    "air_temperature":   ("Leveg\u0151h\u0151m\u00e9rs\u00e9klet", None),    # Levegohomerseklet
    "relative_humidity": ("Relat\u00edv p\u00e1ratartalom", None),           # Relativ paratartalom
    "soil_temperature":  ("Talajh\u0151m\u00e9rs\u00e9klet", "10 cm"),       # Talajhomerseklet 10 cm
    "soil_moisture":     ("Talajnedvess\u00e9g", "10 cm"),                    # Talajnedvesseg 10 cm
}
# Column order of the pivoted CSV (header must match this exactly).
CSV_COLS = [
    "station_id", "station_name", "timestamp", "year", "month", "day",
    "station_eovx", "station_eovy",
    "air_temperature", "relative_humidity", "soil_temperature", "soil_moisture",
]
VALUE_COLS = ["air_temperature", "relative_humidity", "soil_temperature", "soil_moisture"]


def http_json(data):
    """POST to the API with light retry; returns the decoded JSON."""
    for attempt in range(4):
        try:
            r = requests.post(API, data=data, timeout=90,
                              headers={"User-Agent": "WREN-research/1.0"})
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def entries(resp):
    """Return the list under 'entries', tolerating the API's shape drift.

    getmeas wraps the readings for one station in a single-element list. PHP's
    json_encode serialises a gapless run of readings as a JSON array but a run
    with missing hours as an object keyed by stringified index; normalise both
    to a plain list.
    """
    e = resp["entries"] if isinstance(resp, dict) else resp
    if not e:
        return []
    inner = e[0]
    if isinstance(inner, dict):
        return list(inner.values())
    return inner


def resolve_variables():
    """Map each WREN column to the server's current varid, verifying name+level."""
    data = http_json({"view": "getvariables"})
    rows = data["entries"] if isinstance(data, dict) else data
    out = {}
    for col, (name, level) in WREN_VARS.items():
        match = [v for v in rows if v.get("name") == name
                 and (v.get("level") or None) == level]
        if not match:
            raise SystemExit(f"API has no variable '{name}' (level={level}) for column {col}")
        out[col] = int(match[0]["varid"])
    return out


def resolve_station(name):
    data = http_json({"view": "getstations"})
    rows = data["entries"] if isinstance(data, dict) else data
    match = [s for s in rows if s.get("name") == name]
    if not match:
        raise SystemExit(f"Station '{name}' not found in getstations")
    s = match[0]
    # eovx/eovy come as '259084.000000'; store as the integer the CSV uses.
    return s["statid"], int(float(s["eovx"])), int(float(s["eovy"]))


def daily_means(statid, varid, d0, d1):
    """Fetch one variable over [d0, d1] (chunked by year) -> {date -> mean}."""
    sums, counts = {}, {}
    y = d0.year
    while y <= d1.year:
        frm = max(d0, datetime.date(y, 1, 1))
        to = min(d1, datetime.date(y, 12, 31))
        resp = http_json({"view": "getmeas", "varid": str(varid), "statid": statid,
                          "fromdate": frm.isoformat(), "todate": to.isoformat()})
        for r in entries(resp):
            try:
                val = float(r["value"])
                day = r["date"][:10]               # 'YYYY-MM-DD'
            except (KeyError, TypeError, ValueError):
                continue
            sums[day] = sums.get(day, 0.0) + val
            counts[day] = counts.get(day, 0) + 1
        time.sleep(0.5)                            # be polite to a public service
        y += 1
    return {day: sums[day] / counts[day] for day in sums}


def existing_station_dates(csv_path, station_name):
    """Set of 'YYYY-MM-DD' already present for the station, and the max date."""
    seen, last = set(), None
    try:
        fh = open(csv_path, "r", encoding="utf-8", newline="")
    except FileNotFoundError:
        return seen, last
    with fh:
        rd = csv.DictReader(fh)
        for row in rd:
            if row.get("station_name") != station_name:
                continue
            try:
                d = datetime.date(int(row["year"]), int(row["month"]), int(row["day"]))
            except (ValueError, KeyError, TypeError):
                continue
            seen.add(d.isoformat())
            if last is None or d > last:
                last = d
    return seen, last


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=r"C:/Users/User/Documents/Projects/SoilSensor/pivoted_all_data.csv",
                    help="Pivoted daily CSV to append to (the file wren reads).")
    ap.add_argument("--station", default="Csolnok", help="Station name (default Csolnok).")
    ap.add_argument("--fromdate", default=None, help="YYYY-MM-DD; default = day after the station's last row.")
    ap.add_argument("--todate", default=None, help="YYYY-MM-DD; default = yesterday.")
    ap.add_argument("--manifest", default=None, help="Optional CSV log of appended days.")
    ap.add_argument("--dry-run", action="store_true", help="Fetch and report, but do not write the CSV.")
    args = ap.parse_args()

    today = datetime.date.today()
    d1 = datetime.date.fromisoformat(args.todate) if args.todate else today - datetime.timedelta(days=1)

    seen, last = existing_station_dates(args.csv, args.station)
    if args.fromdate:
        d0 = datetime.date.fromisoformat(args.fromdate)
    elif last is not None:
        d0 = last + datetime.timedelta(days=1)
    else:
        d0 = datetime.date(2020, 1, 1)

    print(f"Station '{args.station}': {len(seen)} days already in CSV"
          + (f" (last {last})" if last else "") + ".")
    if d0 > d1:
        print(f"Nothing to do: requested start {d0} is after end {d1}.")
        return
    print(f"Fetching {d0} -> {d1} from the aszalymonitoring API...")

    varids = resolve_variables()
    statid, eovx, eovy = resolve_station(args.station)
    print("Resolved varids:", varids)
    print(f"Resolved statid {statid}  EOV ({eovx}, {eovy})")

    per_col = {}
    for col in VALUE_COLS:
        per_col[col] = daily_means(statid, varids[col], d0, d1)
        print(f"  {col}: {len(per_col[col])} daily means")

    # Union of days across variables, excluding days already in the CSV.
    all_days = sorted(set().union(*[set(m) for m in per_col.values()]))
    new_rows = []
    for day in all_days:
        if day in seen:
            continue
        d = datetime.date.fromisoformat(day)
        vals = {c: per_col[c].get(day) for c in VALUE_COLS}
        if all(v is None for v in vals.values()):
            continue
        ts = f"{d.month}/{d.day}/{d.year} 8:30"       # match the existing convention
        row = {
            "station_id": statid, "station_name": args.station, "timestamp": ts,
            "year": d.year, "month": d.month, "day": d.day,
            "station_eovx": eovx, "station_eovy": eovy,
        }
        for c in VALUE_COLS:
            row[c] = "" if vals[c] is None else repr(vals[c])
        new_rows.append(row)

    print(f"\n{len(new_rows)} new day(s) to append"
          + (f" ({new_rows[0]['timestamp']} .. {new_rows[-1]['timestamp']})" if new_rows else "") + ".")
    if args.dry_run:
        print("Dry run: not writing.")
        return
    if not new_rows:
        return

    # Verify the header matches the schema we are appending in.
    with open(args.csv, "r", encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh))
    if header != CSV_COLS:
        raise SystemExit(f"CSV header does not match expected schema:\n  {header}")

    with open(args.csv, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        w.writerows(new_rows)
    print(f"Appended {len(new_rows)} rows to {args.csv}")

    if args.manifest:
        with open(args.manifest, "a", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            for r in new_rows:
                w.writerow([r["station_name"], r["timestamp"]])
        print(f"Manifest updated: {args.manifest}")


if __name__ == "__main__":
    main()
