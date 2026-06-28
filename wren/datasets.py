"""Turn preprocessed NDMI images into model-ready tensors.

Two tasks are supported:

* **Spatiotemporal NDMI forecasting** (U-Net-LSTM): from a sequence of past NDMI
  images predict the next image. Null pixels are replaced by ``MODEL_FILL`` for
  the network input and a per-pixel ``sample_weight`` mask is produced so the
  loss ignores the outside-field region.
* **Soil prediction** (Transformer): from a single NDMI image (flattened to a
  pixel sequence) predict the day's soil moisture and temperature.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from . import config as C
from .preprocessing import fill_null


def make_ndmi_sequences(ndmi_items: List[Dict], sequence_length: int = 3
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(X, y, sample_weights)`` for the U-Net-LSTM.

    Returns
    -------
    X : ``(N, seq, H, W, 1)`` input sequences (null -> MODEL_FILL).
    y : ``(N, H, W, 1)`` target image (null -> MODEL_FILL).
    sample_weights : ``(N, H, W)`` 1 where the target pixel is valid, else 0.
    """
    imgs = [it["ndmi"] for it in ndmi_items]          # each (H, W), NaN outside
    if len(imgs) < sequence_length + 1:
        raise ValueError(
            f"Need at least {sequence_length + 1} images, got {len(imgs)}."
        )

    X, y, w = [], [], []
    for i in range(len(imgs) - sequence_length):
        seq = imgs[i:i + sequence_length]
        target = imgs[i + sequence_length]
        X.append(np.stack([fill_null(s)[..., None] for s in seq]))   # (seq,H,W,1)
        y.append(fill_null(target)[..., None])                       # (H,W,1)
        w.append((~np.isnan(target)).astype("float32"))              # (H,W)

    X = np.asarray(X, dtype="float32")
    y = np.asarray(y, dtype="float32")
    w = np.asarray(w, dtype="float32")
    print(f"U-Net-LSTM data: X={X.shape}, y={y.shape}, sample_weights={w.shape}")
    return X, y, w


def make_transformer_features(matched: List[Dict],
                              value_cols=("soil_moisture", "soil_temperature")
                              ) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``(X, y)`` for the soil-prediction (ViT) transformer.

    X : ``(N, H, W, 1)`` NDMI images (null -> MODEL_FILL). The model tokenizes
        these into patches internally, so we keep the 2-D structure instead of
        flattening to a 14k-long pixel sequence (which makes self-attention
        quadratic in the pixel count and runs out of memory).
    y : ``(N, len(value_cols))`` soil targets.
    """
    X, y = [], []
    for e in matched:
        X.append(fill_null(e["ndmi"])[..., None])   # (H, W, 1)
        y.append([e[c] for c in value_cols])
    X = np.asarray(X, dtype="float32")
    y = np.asarray(y, dtype="float32")

    # Safety net: drop any sample with a NaN target. A single NaN label makes the
    # MSE loss NaN and every reported metric collapses to null.
    keep = ~np.isnan(y).any(axis=1)
    if not keep.all():
        print(f"Dropping {int((~keep).sum())} sample(s) with NaN targets.")
        X, y = X[keep], y[keep]

    print(f"Transformer data: X={X.shape}, y={y.shape}")
    return X, y
