"""NDMI raster preprocessing: crop/zoom to the field of interest with a true
null outside the crop.

This module consolidates and fixes the preprocessing that was duplicated across
``Weather_Stations_DataAnalysis.ipynb`` and ``MoistureLSTM.ipynb``.

The fix
-------
The old code masked the field with ``rasterio.mask.mask(..., nodata=1)`` (or
``0``). Because NDMI values are physically bounded to ``[-1, 1]``, filling the
outside of the field with ``1.0`` (max moisture) or ``0.0`` makes the null area
indistinguishable from real, very-wet pixels. Here every pixel outside the field
polygon is set to ``NaN`` (``config.NODATA``) -- an unambiguous *null* -- and a
boolean ``valid_mask`` is carried alongside the data so downstream code (loss,
metrics, normalization) can ignore the null region instead of training on it.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.transform import Affine

from . import config as C


# --- Field geometry -----------------------------------------------------------
def load_field(shapefile_path: str, source_crs: str = C.FIELD_CRS,
               target_crs: Optional[str] = None) -> gpd.GeoDataFrame:
    """Read the field boundary shapefile, ensuring it has a CRS.

    The ``Hatar_73_tomb`` shapefile ships without a ``.prj``; we assign
    ``source_crs`` (EOV / EPSG:23700) and optionally reproject to ``target_crs``.
    """
    bnd = gpd.read_file(shapefile_path)
    if bnd.crs is None:
        bnd = bnd.set_crs(source_crs, allow_override=True)
    if target_crs is not None and str(bnd.crs) != str(target_crs):
        bnd = bnd.to_crs(target_crs)
    return bnd


# --- Filename -> date ----------------------------------------------------------
def parse_timestamp(filename: str) -> Optional[Dict[str, int]]:
    """Extract the acquisition date from a Sentinel-2 NDMI filename.

    Filenames look like ``S2A_MSIL1C_20210308T095031_..._NDMI.tif``; the third
    underscore-separated token is the ``YYYYMMDDTHHMMSS`` timestamp.
    """
    parts = os.path.basename(filename).split("_")
    if len(parts) <= 2:
        return None
    ts = parts[2]
    if not re.match(r"^\d{8}T\d{6}$", ts):
        return None
    return {
        "year": int(ts[0:4]), "month": int(ts[4:6]), "day": int(ts[6:8]),
        "hour": int(ts[9:11]), "minute": int(ts[11:13]), "second": int(ts[13:15]),
    }


# --- Core crop-to-field -------------------------------------------------------
def crop_to_field(image_path: str, geometry, *, all_touched: bool = False,
                  nodata: float = C.NODATA) -> Tuple[np.ndarray, Affine]:
    """Crop a single NDMI raster to ``geometry`` (one polygon), zooming in to the
    field's bounding box and setting everything outside the polygon to ``nodata``.

    Returns ``(data, transform)`` where ``data`` has shape ``(bands, H, W)`` and
    dtype float32, with ``NaN`` (by default) outside the field.
    """
    with rasterio.open(image_path) as src:
        # crop=True zooms to the polygon's bounding box; pixels inside the box but
        # outside the polygon are set to `nodata`. all_touched=False keeps only
        # pixels whose centre falls inside the polygon (a tight crop).
        out, transform = rio_mask(
            src, [geometry], crop=True, all_touched=all_touched,
            nodata=nodata, filled=True,
        )
        out = out.astype("float32")
        # Map any raster-internal nodata to our sentinel as well.
        if src.nodata is not None and not np.isnan(src.nodata):
            out[out == np.float32(src.nodata)] = nodata
    # Guard against physically impossible values leaking in as data.
    out[(out < C.NDMI_VALID_MIN) | (out > C.NDMI_VALID_MAX)] = nodata
    return out, transform


# --- Shape standardization ----------------------------------------------------
def standardize_shape(data: np.ndarray, transform: Affine, target_height: int,
                      target_width: int, nodata: float = C.NODATA
                      ) -> Tuple[np.ndarray, Affine]:
    """Pad (with ``nodata``) or centre-crop ``data`` to ``(bands, target_h,
    target_w)`` and update the affine ``transform`` accordingly."""
    _, h, w = data.shape
    new_data, t = data, transform

    # --- pad if too small ---
    if h < target_height or w < target_width:
        ph, pw = max(0, target_height - h), max(0, target_width - w)
        pt, pl = ph // 2, pw // 2
        pb, pr = ph - pt, pw - pl
        new_data = np.pad(new_data, ((0, 0), (pt, pb), (pl, pr)),
                          mode="constant", constant_values=nodata)
        t = Affine(t.a, t.b, t.c + pl * t.a, t.d, t.e, t.f + pt * t.e)

    # --- centre-crop if too large ---
    _, h2, w2 = new_data.shape
    if h2 > target_height or w2 > target_width:
        ch, cw = h2 - target_height, w2 - target_width
        r0, c0 = ch // 2, cw // 2
        new_data = new_data[:, r0:r0 + target_height, c0:c0 + target_width]
        t = Affine(t.a, t.b, t.c + c0 * t.a, t.d, t.e, t.f + r0 * t.e)

    return new_data, t


def valid_mask(data: np.ndarray) -> np.ndarray:
    """Boolean mask, ``True`` where ``data`` is real (not null)."""
    return ~np.isnan(data)


def fill_null(data: np.ndarray, fill: float = C.MODEL_FILL) -> np.ndarray:
    """Return a copy of ``data`` with null (NaN) replaced by ``fill`` -- used when
    feeding the network, which cannot propagate NaN."""
    return np.where(np.isnan(data), np.float32(fill), data).astype("float32")


# --- Folder-level driver ------------------------------------------------------
def process_image(image_path: str, geometry, *, target_height: int = C.TARGET_HEIGHT,
                  target_width: int = C.TARGET_WIDTH, all_touched: bool = False
                  ) -> Optional[Dict]:
    """Full single-image pipeline: parse date, crop to field (null outside),
    standardize to target size. Returns a metadata dict or ``None`` on failure."""
    meta = parse_timestamp(image_path)
    if meta is None:
        print(f"[skip] cannot parse timestamp: {os.path.basename(image_path)}")
        return None
    try:
        data, transform = crop_to_field(image_path, geometry, all_touched=all_touched)
        data, transform = standardize_shape(data, transform, target_height, target_width)
    except ValueError as e:  # geometry does not overlap raster, etc.
        print(f"[skip] {os.path.basename(image_path)}: {e}")
        return None
    meta.update({
        "filepath": image_path,
        "ndmi": data[0],                 # (H, W) with NaN outside the field
        "valid_mask": valid_mask(data[0]),
        "transform": transform,
    })
    return meta


def process_folder(image_folder: str, shapefile_path: str, *,
                   target_height: int = C.TARGET_HEIGHT,
                   target_width: int = C.TARGET_WIDTH,
                   all_touched: bool = False) -> List[Dict]:
    """Preprocess every ``.tif`` in ``image_folder``, cropped to the field in
    ``shapefile_path``. Results are sorted chronologically (so they form a valid
    time series for the spatiotemporal model)."""
    if not os.path.isdir(image_folder):
        raise FileNotFoundError(f"Image folder not found: {image_folder}")

    # Reproject the field once to the raster CRS (rasters are EPSG:23700).
    with rasterio.open(_first_tif(image_folder)) as src:
        raster_crs = src.crs
    bnd = load_field(shapefile_path, target_crs=raster_crs)
    geometry = bnd.geometry.iloc[0]

    results: List[Dict] = []
    for fn in sorted(os.listdir(image_folder)):
        if not fn.lower().endswith(".tif"):
            continue
        item = process_image(os.path.join(image_folder, fn), geometry,
                              target_height=target_height, target_width=target_width,
                              all_touched=all_touched)
        if item is not None:
            results.append(item)

    results.sort(key=lambda m: (m["year"], m["month"], m["day"], m["hour"], m["minute"]))
    print(f"Processed {len(results)} NDMI images (cropped to field, null outside).")
    return results


def _first_tif(folder: str) -> str:
    for fn in sorted(os.listdir(folder)):
        if fn.lower().endswith(".tif"):
            return os.path.join(folder, fn)
    raise FileNotFoundError(f"No .tif files in {folder}")
