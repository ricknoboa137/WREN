"""Extend the Csolnok NDMI series from Sentinel-2 L2A (Microsoft Planetary Computer).

No account or credentials required: MPC serves Sentinel-2 L2A as cloud-optimized
GeoTIFFs with anonymous SAS signing, and we read only the field window of each band.

For every acquisition in the requested window with scene cloud cover < CLOUD_MAX
and the field itself at least FIELD_CLEAR_MIN clear (per the Scene Classification
Layer), it computes NDMI = (B08 - B11) / (B08 + B11) on BOA reflectance (the
per-scene offset/scale are read from the product metadata XML, not assumed),
reprojects to Hungarian EOV (EPSG:23700) at 10 m over the field + buffer, and
writes ``<product_id>_EOV_NDMI.tif`` (single-band float32, nodata = NaN).

Usage (project env with rasterio/geopandas/requests):
    C:/Users/User/anaconda3/envs/tf210/python.exe scripts/download_ndmi.py \
        --out "C:/Users/User/Documents/Projects/LandCoverNDMI/NDMI_CSOLNOK_new" \
        --start 2024-11-11 --end 2026-12-09
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.features import rasterize
from rasterio.transform import Affine, from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
EOV = "EPSG:23700"
RES = 10.0
BUFFER = 400.0            # metres around the field bounding box
CLOUD_MAX = 20            # scene-level eo:cloud_cover (%)
FIELD_CLEAR_MIN = 0.80    # fraction of in-field pixels that must be clear (SCL)
CLEAR_SCL = {2, 4, 5, 6, 7}   # dark, vegetation, bare, water, unclassified
PREFER_TILE = "34TCT"     # field's native UTM zone; 33TYN is the fallback
NDMI_B_NIR, NDMI_B_SWIR = "B08", "B11"
# MTD band_id indices for the physical bands used (0=B01 .. 7=B08 .. 11=B11).
MTD_BAND_ID = {"B08": 7, "B11": 11}


def http_json(url, method="post", **kw):
    for attempt in range(4):
        try:
            r = (requests.post if method == "post" else requests.get)(url, timeout=90, **kw)
            r.raise_for_status()
            return r.json()
        except Exception as e:                       # transient network / throttling
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


_token = {"val": None, "exp": 0.0}


def sign(href):
    """Append a cached per-container SAS token to a blob href.

    MPC rate-limits the per-asset /sign endpoint, so we fetch ONE collection
    token (valid ~1 h) and reuse it for every blob, refreshing near expiry.
    """
    now = time.time()
    if not _token["val"] or now > _token["exp"] - 120:
        d = http_json(TOKEN, method="get")
        _token["val"] = d["token"]
        try:
            _token["exp"] = datetime.datetime.fromisoformat(
                d["msft:expiry"].replace("Z", "+00:00")).timestamp()
        except Exception:
            _token["exp"] = now + 1800
    sep = "&" if "?" in href else "?"
    return href + sep + _token["val"]


def search(bbox, start, end):
    feats, body, url = [], {
        "collections": ["sentinel-2-l2a"], "bbox": bbox,
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": CLOUD_MAX}}, "limit": 100,
    }, STAC
    while url:
        d = http_json(url, json=body)
        feats += d.get("features", [])
        nxt = [l for l in d.get("links", []) if l.get("rel") == "next"]
        if nxt and len(feats) < 5000:
            url, body = nxt[0]["href"], nxt[0].get("body", body)
        else:
            url = None
    return feats


def parse_offsets(meta_url):
    """Read BOA add-offset per band and the quantification value from MTD_MSIL2A.xml."""
    txt = requests.get(meta_url, timeout=90).text
    root = ET.fromstring(txt)
    offsets, quant = {}, 10000.0
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "BOA_ADD_OFFSET":
            try:
                offsets[int(el.attrib.get("band_id"))] = float(el.text)
            except (TypeError, ValueError):
                pass
        elif tag in ("BOA_QUANTIFICATION_VALUE", "QUANTIFICATION_VALUE"):
            try:
                quant = float(el.text)
            except (TypeError, ValueError):
                pass
    return offsets, quant


def read_to_grid(signed_url, dst_transform, dst_w, dst_h, aoi_src_bounds, resampling,
                 dtype="float32"):
    """Windowed read of the AOI from a remote COG, reprojected to the EOV target grid."""
    with rasterio.open("/vsicurl/" + signed_url) as src:
        win = window_from_bounds(*aoi_src_bounds, src.transform)
        arr = src.read(1, window=win, boundless=True, fill_value=0).astype(dtype)
        win_tf = src.window_transform(win)
        src_crs = src.crs
    dst = np.zeros((dst_h, dst_w), dtype=dtype)
    reproject(source=arr, destination=dst, src_transform=win_tf, src_crs=src_crs,
              dst_transform=dst_transform, dst_crs=EOV, resampling=resampling,
              src_nodata=0, dst_nodata=0)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapefile", default=r"C:/Users/User/Documents/Projects/LandCoverNDMI/ThematicMaps/Hatar_73_tomb.shp")
    ap.add_argument("--existing", default=r"C:/Users/User/Documents/Projects/LandCoverNDMI/NDMI_CSOLNOK")
    ap.add_argument("--out", default=r"C:/Users/User/Documents/Projects/LandCoverNDMI/NDMI_CSOLNOK_new")
    ap.add_argument("--start", default="2024-11-11")
    ap.add_argument("--end", default="2026-12-09")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Field geometry in EOV + target grid over field+buffer.
    fld = gpd.read_file(args.shapefile)
    fld = fld.set_crs(EOV) if fld.crs is None else fld.to_crs(EOV)
    xmin, ymin, xmax, ymax = fld.total_bounds
    xmin, ymin = np.floor((xmin - BUFFER) / RES) * RES, np.floor((ymin - BUFFER) / RES) * RES
    xmax, ymax = np.ceil((xmax + BUFFER) / RES) * RES, np.ceil((ymax + BUFFER) / RES) * RES
    W, H = int((xmax - xmin) / RES), int((ymax - ymin) / RES)
    target_tf = Affine(RES, 0, xmin, 0, -RES, ymax)
    field_mask = rasterize([(g, 1) for g in fld.geometry], out_shape=(H, W),
                           transform=target_tf, fill=0, dtype="uint8").astype(bool)
    n_field = int(field_mask.sum())
    bbox_ll = list(transform_bounds(EOV, "EPSG:4326", xmin, ymin, xmax, ymax))
    print(f"Target grid {W}x{H} EOV@10m, {n_field} in-field px. bbox(ll)={[round(x,4) for x in bbox_ll]}")

    # Dates already present (skip to avoid duplicates / resume a partial run).
    have = set()
    for folder in (args.existing, args.out):
        if os.path.isdir(folder):
            for fn in os.listdir(folder):
                m = re.search(r"_(\d{8})T\d{6}_", fn)
                if m:
                    have.add(m.group(1))
    print(f"{len(have)} acquisition dates already present (existing + out).")

    feats = search(bbox_ll, args.start, args.end)
    by_date = {}
    for f in feats:
        p = f["properties"]
        dt = p["datetime"][:10].replace("-", "")
        if dt in have:
            continue
        cur = by_date.get(dt)
        if cur is None or (p.get("s2:mgrs_tile") == PREFER_TILE and
                           cur["properties"].get("s2:mgrs_tile") != PREFER_TILE):
            by_date[dt] = f
    dates = sorted(by_date)
    print(f"{len(feats)} scene-items -> {len(dates)} new candidate dates.\n")

    rows, kept, skipped = [], 0, 0
    for i, dt in enumerate(dates, 1):
        f = by_date[dt]
        p = f["properties"]
        pid, tile, cloud = f["id"], p.get("s2:mgrs_tile"), p.get("eo:cloud_cover")
        src_epsg = p.get("proj:epsg", 32634)
        aoi_src = transform_bounds(EOV, f"EPSG:{src_epsg}", xmin, ymin, xmax, ymax)
        try:
            offsets, quant = parse_offsets(sign(f["assets"]["product-metadata"]["href"]))
            off_nir = offsets.get(MTD_BAND_ID[NDMI_B_NIR], 0.0)
            off_swir = offsets.get(MTD_BAND_ID[NDMI_B_SWIR], 0.0)
            nir = read_to_grid(sign(f["assets"][NDMI_B_NIR]["href"]), target_tf, W, H, aoi_src, Resampling.bilinear)
            swir = read_to_grid(sign(f["assets"][NDMI_B_SWIR]["href"]), target_tf, W, H, aoi_src, Resampling.bilinear)
            scl = read_to_grid(sign(f["assets"]["SCL"]["href"]), target_tf, W, H, aoi_src, Resampling.nearest).astype("uint8")
        except Exception as e:
            print(f"[{i}/{len(dates)}] {dt} {tile}: read failed ({e}); skip")
            rows.append([dt, tile, cloud, "", "read_failed"]); skipped += 1
            continue

        valid = (nir > 0) & (swir > 0)
        clear = np.isin(scl, list(CLEAR_SCL))
        field_clear = float((field_mask & clear & valid).sum()) / max(n_field, 1)
        if field_clear < FIELD_CLEAR_MIN:
            print(f"[{i}/{len(dates)}] {dt} {tile}: field clear {field_clear:.0%} < {FIELD_CLEAR_MIN:.0%}; skip")
            rows.append([dt, tile, cloud, f"{field_clear:.3f}", "cloudy_aoi"]); skipped += 1
            continue

        nir_r = (nir + off_nir) / quant
        swir_r = (swir + off_swir) / quant
        denom = nir_r + swir_r
        ndmi = np.where((denom != 0) & valid, (nir_r - swir_r) / np.where(denom == 0, 1, denom), np.nan).astype("float32")
        ndmi = np.clip(ndmi, -1.0, 1.0).astype("float32")
        ndmi[~valid] = np.nan

        out_path = os.path.join(args.out, f"{pid}_EOV_NDMI.tif")
        with rasterio.open(out_path, "w", driver="GTiff", height=H, width=W, count=1,
                           dtype="float32", crs=EOV, transform=target_tf, nodata=np.nan,
                           compress="deflate", predictor=3) as dst:
            dst.write(ndmi, 1)
        print(f"[{i}/{len(dates)}] {dt} {tile} cloud={cloud:.1f}% field_clear={field_clear:.0%} -> {os.path.basename(out_path)}")
        rows.append([dt, tile, cloud, f"{field_clear:.3f}", "kept"]); kept += 1

    man = os.path.join(args.out, "manifest.csv")
    new_file = not os.path.exists(man)
    with open(man, "a", newline="") as fh:
        wtr = csv.writer(fh)
        if new_file:
            wtr.writerow(["date", "tile", "scene_cloud_pct", "field_clear_frac", "status"])
        wtr.writerows(rows)
    print(f"\nDONE  kept={kept}  skipped={skipped}  -> {args.out}")


if __name__ == "__main__":
    main()
