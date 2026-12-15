"""Walk-forward (expanding-window) cross-validation for NDMI forecasting.

The project treats the Csolnok record as one continuous time series (2021-2026),
not a single train/test cut. For an honest forecasting estimate on a short,
non-stationary series we use **expanding-window** CV: each fold trains on all
scenes up to a point and tests on the next contiguous block, so every test block
is strictly in the future relative to its training data and no sequence straddles
a split boundary (sequences are built *within* each segment).

    fold k:  [-------- train --------][- val -][ test k ]
    fold k+1:[------------ train ------------][- val -][ test k+1 ]

``masked_metrics`` scores only in-field pixels (MAE / PSNR / SSIM), matching the
rest of the project. Baselines: persistence (repeat the last observed frame) and
climatology (per-pixel mean of the training targets).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import tensorflow as tf

from . import datasets


def walk_forward_folds(n_items: int, n_folds: int = 4,
                       initial_frac: float = 0.5, val_items: int = 24) -> List[Dict]:
    """Index ranges for expanding-window folds over a chronological item list.

    The first ``initial_frac`` of the series seeds the earliest training window;
    the remaining tail is split into ``n_folds`` equal contiguous test blocks.
    For each fold, training is everything before the test block, with the last
    ``val_items`` scenes of that window held out for early stopping.
    Returns a list of ``{"train": (a, b), "val": (b, c), "test": (c, d)}`` index
    pairs (half-open ranges into the item list).
    """
    start = int(initial_frac * n_items)
    block = (n_items - start) // n_folds
    folds = []
    for k in range(n_folds):
        c = start + k * block
        d = n_items if k == n_folds - 1 else start + (k + 1) * block
        b = max(0, c - val_items)
        folds.append({"train": (0, b), "val": (b, c), "test": (c, d)})
    return folds


def masked_ssim(y, p, m, R=2.0, sigma=1.5, k1=0.01, k2=0.03) -> float:
    """SSIM of one image pair using in-field pixels only.

    Local means, variances and the covariance are computed with an 11x11 Gaussian
    window (sigma 1.5) by normalized convolution over the mask, so out-of-field
    pixels never enter a window; the SSIM map is averaged over in-field pixels.
    """
    from scipy.ndimage import gaussian_filter
    m = m.astype("float64")
    y = np.where(m > 0, y, 0.0).astype("float64")
    p = np.where(m > 0, p, 0.0).astype("float64")
    g = lambda a: gaussian_filter(a, sigma, truncate=3.5, mode="constant", cval=0.0)  # 11x11
    w = g(m)
    ok = (m > 0) & (w > 1e-6)
    ws = np.where(w > 1e-6, w, 1.0)
    mu_y, mu_p = g(m * y) / ws, g(m * p) / ws
    var_y = g(m * y * y) / ws - mu_y ** 2
    var_p = g(m * p * p) / ws - mu_p ** 2
    cov = g(m * y * p) / ws - mu_y * mu_p
    c1, c2 = (k1 * R) ** 2, (k2 * R) ** 2
    s = ((2 * mu_y * mu_p + c1) * (2 * cov + c2)) / ((mu_y ** 2 + mu_p ** 2 + c1) * (var_y + var_p + c2))
    return float(s[ok].mean())


def per_sample_mae(y_true, y_pred, ww) -> np.ndarray:
    """In-field MAE of each sample (for error-vs-gap and per-date plots)."""
    yt, yp, m = np.squeeze(y_true, -1) if y_true.ndim == 4 else y_true, \
        np.squeeze(y_pred, -1) if y_pred.ndim == 4 else y_pred, ww.astype(bool)
    return np.array([float(np.abs(yp[i] - yt[i])[m[i]].mean()) for i in range(len(yt))], dtype="float32")


def masked_metrics(y_true, y_pred, ww) -> Dict[str, float]:
    """Masked MAE / PSNR / SSIM over in-field pixels (null pixels ignored)."""
    yt, yp, m = y_true[..., 0], y_pred[..., 0], ww.astype(bool)
    mae = float(np.abs(yp - yt)[m].mean())
    ps = []
    for i in range(len(yt)):
        mse = float(((yp[i] - yt[i])[m[i]] ** 2).mean())
        ps.append(10 * np.log10(4.0 / mse) if mse > 1e-10 else 100.0)
    ssim = float(np.mean([masked_ssim(yt[i], yp[i], m[i]) for i in range(len(yt))]))
    return {"mae": round(mae, 4), "psnr": round(float(np.mean(ps)), 2), "ssim": round(ssim, 4)}


def persistence_predict(X):
    """Baseline: the forecast is the last observed frame of the input sequence."""
    return X[:, -1]


def climatology_predict(y_train, n):
    """Baseline: the per-pixel mean of the training targets, repeated ``n`` times."""
    clim = y_train.mean(axis=0, keepdims=True)         # (1, H, W, 1)
    return np.repeat(clim, n, axis=0)


def build_segment(items_seg, daily, station_name, sequence_length, weather_cols, impute=True, horizon=1):
    """Conditioned sequences for one chronological segment (no cross-segment leak).

    With ``impute=False`` missing weather readings stay NaN, so the caller can fill
    every segment with the mean of the training segment.
    """
    return datasets.make_conditioned_sequences(
        items_seg, daily, station_name,
        sequence_length=sequence_length, weather_cols=weather_cols, impute=impute, horizon=horizon)
