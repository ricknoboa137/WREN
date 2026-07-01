"""Train both NDMI forecasters with early stopping and save the best models.

Usage (from the repo root, project env):
    python scripts/train_and_save.py

Saves into ``cfg.paths.model_dir`` (default ``artifacts/models/``, git-ignored):
  * ``<name>.weights.h5``   -- weights only (robust; reload by rebuilding the
                               architecture and calling ``load_weights``).
  * ``<name>/``             -- full TensorFlow SavedModel (best effort).
  * ``manifest.json``       -- architecture args + validation metrics so the
                               weights can be reloaded and the numbers reproduced.

Reload example:
    from wren import models
    m = models.build_image_transformer((3,128,112,1), 1, aux_dim=6)
    m.load_weights("artifacts/models/image_transformer.weights.h5")
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wren import config as C, preprocessing as pp, weather, datasets, models  # noqa: E402


def masked_metrics(y_true, y_pred, ww):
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


def main():
    cfg = C.Config.load()
    out = cfg.paths.model_dir
    os.makedirs(out, exist_ok=True)

    items = pp.process_folder(cfg.paths.ndmi_folder, cfg.paths.shapefile,
                              target_height=cfg.target_height, target_width=cfg.target_width,
                              all_touched=cfg.all_touched)
    daily = weather.daily_means(weather.load_weather(cfg.paths.weather_csv),
                                weather.SOIL_COLS + weather.WEATHER_FEATURE_COLS)
    X, aux, y, w, aux_names = datasets.make_conditioned_sequences(
        items, daily, cfg.station_name, sequence_length=cfg.sequence_length)
    idx = np.arange(len(X))
    tr, va = train_test_split(idx, test_size=0.2, random_state=42)
    Xt, at, yt, wt = X[tr], aux[tr], y[tr], w[tr]
    Xv, av, yv, wv = X[va], aux[va], y[va], w[va]

    specs = {
        "unet_lstm": models.build_unet_lstm(X.shape[1:], 1, aux.shape[1]),
        "image_transformer": models.build_image_transformer(X.shape[1:], 1, aux.shape[1]),
    }
    manifest = {
        "input_shape": list(X.shape[1:]), "aux_dim": int(aux.shape[1]),
        "aux_names": aux_names, "sequence_length": cfg.sequence_length,
        "target": "next NDMI image", "split": "80/20 (random_state=42)",
        "n_train": int(len(tr)), "n_val": int(len(va)), "models": {},
    }
    epochs = {"unet_lstm": 60, "image_transformer": 200}

    for name, model in specs.items():
        models.compile_unet_lstm(model)
        print(f"\n=== training {name} ({model.count_params():,} params) ===")
        model.fit([Xt, at], yt, sample_weight=wt, validation_data=([Xv, av], yv, wv),
                  epochs=epochs[name], batch_size=4, verbose=0,
                  callbacks=[EarlyStopping(monitor="val_loss", patience=12,
                                           restore_best_weights=True)])
        val = masked_metrics(yv, model.predict([Xv, av], verbose=0), wv)

        wpath = os.path.join(out, f"{name}.weights.h5")
        model.save_weights(wpath)
        saved_full = None
        try:
            model.save(os.path.join(out, name))          # SavedModel dir
            saved_full = name
        except Exception as e:                            # Lambda layers can block full save
            print(f"  (full SavedModel skipped for {name}: {e})")

        manifest["models"][name] = {
            "params": int(model.count_params()), "weights": os.path.basename(wpath),
            "savedmodel_dir": saved_full, "val_metrics": val,
        }
        print(f"  saved weights -> {wpath}  val={val}")

    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nManifest -> {os.path.join(out, 'manifest.json')}")
    print("DONE")


if __name__ == "__main__":
    main()
