"""Train the NDMI forecasters on the extended image set with a held-out test split.

Unlike ``scripts/train_and_save.py`` (train/val only), this keeps a separate
TEST set that is never used for training or early-stopping selection, so the
reported test metrics are an honest out-of-sample estimate.

Design choices for the extended 2021-2026 dataset:

* **Chronological split** (not random): the oldest scenes train, the middle
  validate, the newest are the test set. This matches the real task -- forecast
  the most recent period from the past -- and avoids the leakage a random split
  causes when consecutive sequences share frames. Sequences are built *within*
  each segment, so none straddles a split boundary.
* **Auxiliary conditioning** defaults to **season only** (day-of-year sin/cos),
  because the weather record ends in 2024 while the imagery now reaches 2026;
  using the full weather vector would mean-impute the test period's
  meteorology. Pass ``--aux full`` to use weather+season anyway.

Both models (U-Net-LSTM and image transformer) are trained with early stopping
on the validation set, evaluated on the held-out test set against a persistence
baseline, and saved with a manifest of split sizes, date ranges, and metrics.

Usage:
    C:/Users/User/anaconda3/envs/tf210/python.exe scripts/train_with_test.py
    ... --aux full --train 0.7 --val 0.15 --epochs-unet 60 --epochs-vit 200
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wren import config as C, preprocessing as pp, weather, datasets, models  # noqa: E402

SEASON_ONLY = ()                                   # weather_cols for --aux season
FULL_WEATHER = tuple(weather.WEATHER_FEATURE_COLS)  # for --aux full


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


def date_range(items):
    def d(it):
        return f"{it['year']}-{it['month']:02d}-{it['day']:02d}"
    return [d(items[0]), d(items[-1])]


def main():
    cfg = C.Config.load()
    ap = argparse.ArgumentParser()
    ap.add_argument("--aux", choices=["season", "full"], default="season")
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.15)   # test = 1 - train - val
    ap.add_argument("--epochs-unet", type=int, default=60)
    ap.add_argument("--epochs-vit", type=int, default=200)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(cfg.paths.model_dir, "extended"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    weather_cols = SEASON_ONLY if args.aux == "season" else FULL_WEATHER

    items = pp.process_folder(cfg.paths.ndmi_folder, cfg.paths.shapefile,
                              target_height=cfg.target_height, target_width=cfg.target_width,
                              all_touched=cfg.all_touched)
    daily = weather.daily_means(weather.load_weather(cfg.paths.weather_csv),
                                weather.SOIL_COLS + weather.WEATHER_FEATURE_COLS)

    # Chronological item segments -> sequences built within each (no cross-leak).
    n = len(items)
    i_tr, i_va = int(args.train * n), int((args.train + args.val) * n)
    segs = {"train": items[:i_tr], "val": items[i_tr:i_va], "test": items[i_va:]}
    data, seg_dates = {}, {}
    for name, seg in segs.items():
        seg_dates[name] = date_range(seg)
        X, aux, y, w, aux_names = datasets.make_conditioned_sequences(
            seg, daily, cfg.station_name, sequence_length=cfg.sequence_length,
            weather_cols=weather_cols)
        data[name] = dict(X=X, aux=aux, y=y, w=w)
    aux_dim = data["train"]["aux"].shape[1]
    print(f"\naux mode={args.aux} (dim {aux_dim}: {aux_names})")
    for name in ("train", "val", "test"):
        print(f"  {name:5s}: {len(data[name]['X'])} sequences  {seg_dates[name][0]}..{seg_dates[name][1]}")

    tr, va, te = data["train"], data["val"], data["test"]
    # Persistence baseline on the test set (predict the last observed frame).
    persistence = masked_metrics(te["y"], te["X"][:, -1], te["w"])
    print(f"\nPERSISTENCE (test): {persistence}")

    manifest = {
        "aux_mode": args.aux, "aux_dim": aux_dim, "aux_names": aux_names,
        "sequence_length": cfg.sequence_length, "n_scenes": n,
        "split_fractions": {"train": args.train, "val": args.val,
                            "test": round(1 - args.train - args.val, 3)},
        "split_sizes": {k: len(data[k]["X"]) for k in data},
        "split_date_ranges": seg_dates,
        "test_persistence": persistence, "models": {},
    }

    specs = [("unet_lstm", lambda: models.build_unet_lstm(tr["X"].shape[1:], 1, aux_dim), args.epochs_unet),
             ("image_transformer", lambda: models.build_image_transformer(tr["X"].shape[1:], 1, aux_dim), args.epochs_vit)]
    for name, build, epochs in specs:
        model = models.compile_unet_lstm(build())
        print(f"\n=== training {name} ({model.count_params():,} params, up to {epochs} epochs) ===")
        model.fit([tr["X"], tr["aux"]], tr["y"], sample_weight=tr["w"],
                  validation_data=([va["X"], va["aux"]], va["y"], va["w"]),
                  epochs=epochs, batch_size=4, verbose=0,
                  callbacks=[EarlyStopping(monitor="val_loss", patience=args.patience,
                                           restore_best_weights=True)])
        val_m = masked_metrics(va["y"], model.predict([va["X"], va["aux"]], verbose=0), va["w"])
        test_m = masked_metrics(te["y"], model.predict([te["X"], te["aux"]], verbose=0), te["w"])
        model.save_weights(os.path.join(args.out, f"{name}.weights.h5"))
        try:
            model.save(os.path.join(args.out, name))
        except Exception as e:
            print(f"  (full SavedModel skipped: {e})")
        manifest["models"][name] = {"params": int(model.count_params()),
                                    "val_metrics": val_m, "test_metrics": test_m}
        print(f"  val ={val_m}\n  test={test_m}")

    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print("\n================ TEST-SET SUMMARY ================")
    print(f"{'model':18s} {'MAE':>8s} {'PSNR':>8s} {'SSIM':>8s}")
    print(f"{'persistence':18s} {persistence['mae']:>8.4f} {persistence['psnr']:>8.2f} {persistence['ssim']:>8.4f}")
    for name in manifest["models"]:
        m = manifest["models"][name]["test_metrics"]
        print(f"{name:18s} {m['mae']:>8.4f} {m['psnr']:>8.2f} {m['ssim']:>8.4f}")
    print(f"\nSaved models + manifest -> {args.out}\nDONE")


if __name__ == "__main__":
    main()
