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

import datetime
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import config as C
from .preprocessing import fill_null


def _day_of_year(year: int, month: int, day: int) -> int:
    return datetime.date(int(year), int(month), int(day)).timetuple().tm_yday


def field_mean_ndmi(item: Dict) -> float:
    """Mean NDMI over the valid (in-field) pixels of one preprocessed image."""
    return float(np.nanmean(np.where(item["valid_mask"], item["ndmi"], np.nan)))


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


def make_conditioned_sequences(
        items: List[Dict], daily, station_name: str, sequence_length: int = 3,
        weather_cols: Sequence[str] = ("air_temperature", "relative_humidity",
                                       "soil_moisture", "soil_temperature"),
        impute: bool = True, horizon: int = 1
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Build inputs for the *conditioned* NDMI forecaster.

    Same spatiotemporal setup as :func:`make_ndmi_sequences` (predict the next
    NDMI image from a sequence of past ones) but also returns an auxiliary
    feature vector per sample so the model can be conditioned on the weather /
    season context, not just the NDMI history.

    The aux vector = the meteorological + soil readings on the **last observed
    input date** (so it stays a genuine forecast -- no peeking at the target
    day's weather) plus the **target date's day-of-year** (sin/cos; the date we
    forecast for is always known). Missing readings are mean-imputed.

    Returns ``(X, aux, y, sample_weights, aux_names)`` where
    ``X`` is ``(N, seq, H, W, 1)``, ``aux`` is ``(N, len(weather_cols)+2)``,
    ``y`` is ``(N, H, W, 1)`` and ``sample_weights`` is ``(N, H, W)``.
    ``horizon`` is the number of acquisitions ahead: 1 is the next image, 2 the
    one after it, and so on (the last input is always ``sequence_length - 1``).
    """
    imgs = [it["ndmi"] for it in items]
    if len(imgs) < sequence_length + horizon:
        raise ValueError(f"Need at least {sequence_length + horizon} images, got {len(imgs)}.")

    sub = daily[daily["station_name"] == station_name]
    lut = {(int(r["year"]), int(r["month"]), int(r["day"])): [float(r[c]) for c in weather_cols]
           for _, r in sub.iterrows()}

    aux_names = list(weather_cols) + ["doy_sin", "doy_cos"]
    X, aux, y, w = [], [], [], []
    for i in range(len(imgs) - sequence_length - horizon + 1):
        seq = imgs[i:i + sequence_length]
        target = imgs[i + sequence_length - 1 + horizon]
        last_in = items[i + sequence_length - 1]      # most recent observation
        tgt = items[i + sequence_length - 1 + horizon]   # date we forecast for
        wvals = lut.get((last_in["year"], last_in["month"], last_in["day"]),
                        [np.nan] * len(weather_cols))
        doy = _day_of_year(tgt["year"], tgt["month"], tgt["day"])
        aux.append(wvals + [np.sin(2 * np.pi * doy / 365.0), np.cos(2 * np.pi * doy / 365.0)])
        X.append(np.stack([fill_null(s)[..., None] for s in seq]))
        y.append(fill_null(target)[..., None])
        w.append((~np.isnan(target)).astype("float32"))

    X = np.asarray(X, dtype="float32")
    y = np.asarray(y, dtype="float32")
    w = np.asarray(w, dtype="float32")
    aux = np.asarray(aux, dtype="float32")

    if not impute:                       # caller imputes (e.g. with the training mean)
        return X, aux, y, w, aux_names
    # Mean-impute any missing aux readings (per column).
    col_mean = np.nanmean(aux, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    nan_idx = np.where(np.isnan(aux))
    aux[nan_idx] = np.take(col_mean, nan_idx[1])

    print(f"Conditioned data: X={X.shape}, aux={aux.shape} {aux_names}, "
          f"y={y.shape}, sample_weights={w.shape}")
    return X, aux, y, w, aux_names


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


def make_soil_feature_table(matched: List[Dict], sequence_length: int = 3,
                            target_cols: Sequence[str] = ("soil_moisture", "soil_temperature"),
                            weather_cols: Sequence[str] = ("air_temperature", "relative_humidity")
                            ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Reframed soil-prediction features: a short NDMI history + same-day weather
    drivers + day-of-year.

    A single NDMI snapshot carries almost no information about point soil
    moisture/temperature (which are driven by weather and season), so this fuses:

    * ``sequence_length`` lagged field-mean NDMI values (the recent NDMI history),
    * the day's meteorological drivers (``weather_cols``),
    * the day-of-year encoded as ``sin``/``cos`` (smooth seasonal cycle).

    ``matched`` must be chronologically ordered (it is, as produced by
    :func:`wren.weather.match_ndmi_to_weather` from the sorted image list).

    Returns ``(X, y, feature_names)`` with ``X`` shaped ``(N, sequence_length +
    len(weather_cols) + 2)``.
    """
    ndmi_mean = np.array([field_mean_ndmi(e) for e in matched])
    feature_names = (
        [f"ndmi_t-{k}" for k in range(sequence_length - 1, -1, -1)]
        + list(weather_cols) + ["doy_sin", "doy_cos"]
    )

    X, y = [], []
    for i in range(len(matched)):
        if i < sequence_length - 1:
            continue                                   # not enough NDMI history
        seq = ndmi_mean[i - sequence_length + 1: i + 1]
        if np.isnan(seq).any():
            continue
        e = matched[i]
        doy = _day_of_year(e["year"], e["month"], e["day"])
        feats = (
            list(seq)
            + [float(e[c]) for c in weather_cols]
            + [np.sin(2 * np.pi * doy / 365.0), np.cos(2 * np.pi * doy / 365.0)]
        )
        X.append(feats)
        y.append([float(e[c]) for c in target_cols])

    X = np.asarray(X, dtype="float32")
    y = np.asarray(y, dtype="float32")
    print(f"Soil feature table: X={X.shape}, y={y.shape}\n  features: {feature_names}")
    return X, y, feature_names
