"""Inverse-distance-weighted (IDW) interpolation of point sensor values onto a
grid clipped to the field of interest.

Ported from the weather-station notebook. Produces a raster surface (e.g. soil
moisture) over the same field polygon used for the NDMI rasters, with cells
outside the field dropped (null) by the clip.
"""
from __future__ import annotations

from typing import Tuple

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from . import config as C


def build_grid(bnd: gpd.GeoDataFrame, n_cells: int = 150) -> gpd.GeoDataFrame:
    """Create a regular grid of square cells over the bounds of ``bnd`` and clip
    it to the field polygon (cells outside the field are removed)."""
    xmin, ymin, xmax, ymax = bnd.total_bounds
    xdelta = (xmax - xmin) / n_cells
    ydelta = (ymax - ymin) / n_cells

    cells = [
        box(x, y, x + xdelta, y + ydelta)
        for x in np.arange(xmin, xmax, xdelta)
        for y in np.arange(ymin, ymax, ydelta)
    ]
    grid = gpd.GeoDataFrame({"geometry": cells}, crs=bnd.crs)
    grid = gpd.clip(grid, bnd.geometry.iloc[0]).reset_index(drop=True)
    grid["centroid"] = grid.geometry.centroid
    return grid


def idw(xq: float, yq: float, X: np.ndarray, Y: np.ndarray, Z: np.ndarray,
        n_point: int = 5, p: float = 2.0) -> float:
    """Interpolate one query point from the ``n_point`` nearest samples."""
    d = np.sqrt((X - xq) ** 2 + (Y - yq) ** 2)
    idx = np.argsort(d)[:n_point]
    dn, zn = d[idx], Z[idx]
    if np.any(dn == 0):                       # query coincides with a sample
        return float(zn[dn == 0][0])
    w = 1.0 / (dn ** p)
    return float(np.dot(zn, w) / w.sum())


def interpolate_to_grid(points: gpd.GeoDataFrame, value_col: str,
                        grid: gpd.GeoDataFrame, n_point: int = 5, p: float = 2.0
                        ) -> np.ndarray:
    """IDW-interpolate ``value_col`` from ``points`` onto the ``grid`` centroids."""
    X = points.geometry.x.to_numpy()
    Y = points.geometry.y.to_numpy()
    Z = points[value_col].to_numpy(dtype="float64")
    xq = grid["centroid"].x.to_numpy()
    yq = grid["centroid"].y.to_numpy()
    return np.array([idw(xq[i], yq[i], X, Y, Z, n_point, p) for i in range(len(xq))])


def stations_to_points(df, value_col: str, crs: str = C.FIELD_CRS) -> gpd.GeoDataFrame:
    """Build a GeoDataFrame of station locations (EOV X/Y) and their values."""
    g = df.loc[:, ["station_eovx", "station_eovy", value_col]].copy()
    g["station_eovx"] = g["station_eovx"].astype("int")
    g["station_eovy"] = g["station_eovy"].astype("int")
    g[value_col] = g[value_col].astype("float64")
    geometry = gpd.points_from_xy(g["station_eovy"], g["station_eovx"])
    return gpd.GeoDataFrame(g, geometry=geometry, crs=crs)
