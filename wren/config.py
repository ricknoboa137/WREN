"""Central configuration and constants for the WREN project.

Values can be overridden from a ``config.yaml`` file placed at the repository
root (copy ``config.example.yaml`` and edit the paths to your machine). The data
itself (NDMI rasters, shapefiles, sensor CSV) lives *outside* the repository and
is referenced through these paths, so nothing large is committed to git.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import yaml  # optional; only needed if a config.yaml is present
except Exception:  # pragma: no cover
    yaml = None


# --- Domain constants ---------------------------------------------------------
# NDMI (Normalized Difference Moisture Index) is physically bounded to [-1, 1].
NDMI_VALID_MIN: float = -1.0
NDMI_VALID_MAX: float = 1.0

# Sentinel used to represent "outside the field of interest" (null) in the
# preprocessed rasters. We use NaN so that null pixels are unambiguous: any
# in-range value [-1, 1] is real data, NaN is *not data*. This is the heart of
# the preprocessing fix -- previous versions filled the outside with 1.0 or 0.0,
# which are perfectly valid NDMI values and silently corrupted the field.
NODATA: float = float("nan")

# When the rasters are fed into a neural network, NaN cannot flow through the
# convolutions, so null pixels are substituted with this neutral value and the
# loss is masked instead (see ``datasets`` and ``metrics``).
MODEL_FILL: float = 0.0

# Standardized raster size for the spatiotemporal model. The Csolnok field is
# ~110 x 126 px at 10 m resolution; 128 x 112 comfortably contains it.
TARGET_HEIGHT: int = 128
TARGET_WIDTH: int = 112

# Coordinate reference system of the field shapefile / rasters (Hungarian EOV).
FIELD_CRS: str = "EPSG:23700"

# Water-stress labelling of (predicted) NDMI. NDMI rises with canopy/soil
# moisture, so low values = stress/drought. Two thresholds split the field into
# three classes; tune these to your crop/agronomy. Pixels outside the field are
# labelled -1 (null / no-data).
WATER_STRESS_THRESHOLDS = (0.0, 0.2)
WATER_STRESS_LABELS = ("drought / severe stress", "water stress", "no stress / healthy")
WATER_STRESS_COLORS = ("#8c510a", "#d8b365", "#1a9850")  # brown -> tan -> green
WATER_STRESS_NULL = -1


_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Paths:
    """Filesystem locations of the input data.

    Defaults point at the small reproducible dataset shipped under ``data/`` so a
    fresh checkout runs with no configuration. ``ndmi_folder`` is the only path
    that points outside the repo: it is the raw Sentinel-2 GeoTIFF directory used
    only to (re)generate ``ndmi_cache`` via ``scripts/preprocess.py`` -- the
    81 GB of rasters are not committed. Override any of these in ``config.yaml``.
    """

    # Shipped, reproducible inputs (repo-relative; see data/README.md).
    ndmi_cache: str = str(_REPO_ROOT / "data" / "ndmi" / "ndmi_csolnok_l2a.npz")
    shapefile: str = str(_REPO_ROOT / "data" / "field" / "Hatar_73_tomb.shp")
    weather_csv: str = str(_REPO_ROOT / "data" / "weather" / "csolnok_weather_daily.csv")
    # Raw GeoTIFF source (external, not committed): only for download/preprocess.
    ndmi_folder: str = r"C:/Users/User/Documents/Projects/LandCoverNDMI/NDMI_CSOLNOK_L2A"
    # Where preprocessed caches / trained models / logs are written (git-ignored).
    cache_dir: str = "artifacts/cache"
    model_dir: str = "artifacts/models"
    log_dir: str = "artifacts/logs"


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    station_name: str = "Csolnok"
    target_height: int = TARGET_HEIGHT
    target_width: int = TARGET_WIDTH
    all_touched: bool = False  # tight crop: keep pixels whose centre is in field
    sequence_length: int = 3   # frames of NDMI history for the U-Net-LSTM

    @classmethod
    def load(cls, path: Optional[str] = None) -> "Config":
        """Load configuration, overlaying values from ``config.yaml`` if present."""
        cfg = cls()
        if path is None:
            # default: repo-root/config.yaml
            path = str(Path(__file__).resolve().parent.parent / "config.yaml")
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            paths_data = data.pop("paths", {}) or {}
            cfg.paths = Paths(**{**cfg.paths.__dict__, **paths_data})
            for k, v in data.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        return cfg
