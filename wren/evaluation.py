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


def masked_metrics(y_true, y_pred, ww) -> Dict[str, float]:
    """Masked MAE / PSNR / SSIM over in-field pixels (null pixels ignored)."""
    yt, yp, m = y_true[..., 0], y_pred[..., 0], ww.astype(bool)
    mae = float(np.abs(yp - yt)[m].mean())
    ps = []
    for i in range(len(yt)):
        mse = float(((yp[i] - yt[i])[m[i]] ** 2).mean())
        ps.append(10 * np.log10(4.0 / mse) if mse > 1e-10 else 100.0)
    ytf = np.where(m, yt, 0.0)[..., None].astype("float32")
    ypf = np.where(m, yp, 0.0)[..., None].astype("float32")
    ssim = float(tf.reduce_mean(tf.image.ssim(tf.constant(ytf), tf.constant(ypf), max_val=2.0)))
    return {"mae": round(mae, 4), "psnr": round(float(np.mean(ps)), 2), "ssim": round(ssim, 4)}


def persistence_predict(X):
    """Baseline: the forecast is the last observed frame of the input sequence."""
    return X[:, -1]


def climatology_predict(y_train, n):
    """Baseline: the per-pixel mean of the training targets, repeated ``n`` times."""
    clim = y_train.mean(axis=0, keepdims=True)         # (1, H, W, 1)
    return np.repeat(clim, n, axis=0)


def build_segment(items_seg, daily, station_name, sequence_length, weather_cols):
    """Conditioned sequences for one chronological segment (no cross-segment leak)."""
    return datasets.make_conditioned_sequences(
        items_seg, daily, station_name,
        sequence_length=sequence_length, weather_cols=weather_cols)
