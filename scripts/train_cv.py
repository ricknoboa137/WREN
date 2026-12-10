"""Walk-forward cross-validation of the NDMI forecasters on the full record.

Treats the whole 2021-2026 Csolnok record as one continuous series (no 2024
cut) and evaluates every model with expanding-window CV (see
``wren.evaluation``). Conditioning uses the full weather vector + season, which
is now possible because the weather record reaches 2026 (see
``scripts/download_weather.py``).

Models compared per fold:
  * persistence        -- repeat the last observed frame (baseline)
  * climatology        -- per-pixel mean of the training targets (baseline)
  * unet_lstm_v2       -- resized U-Net-LSTM (channel-reduced bottleneck)
  * convlstm           -- ConvLSTM2D encoder-decoder (new)
  * image_transformer  -- spatiotemporal ViT (tuned capacity)

Writes per-fold metrics and the across-fold mean +/- std (masked MAE/PSNR/SSIM)
to ``artifacts/models/cv/`` as ``cv_results.json`` and ``cv_summary.csv``.

Usage (project env with tensorflow):
    C:/Users/User/anaconda3/envs/tf210/python.exe scripts/train_cv.py
    ... --folds 4 --epochs 60 --patience 10 --models unet_lstm_v2,convlstm,image_transformer
    ... --smoke          # tiny/fast correctness check (2 folds, 2 epochs)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wren import config as C, weather, models, evaluation as ev  # noqa: E402

FULL_WEATHER = ("air_temperature", "relative_humidity", "soil_moisture", "soil_temperature")


def load_items(npz_path):
    """Reconstruct the chronological item list from the cached NDMI stack."""
    z = np.load(npz_path)
    ndmi, dates = z["ndmi"], z["dates"]
    vm = z["valid_mask"]
    items = []
    for i in range(len(ndmi)):
        y, m, d = (int(v) for v in dates[i])
        items.append({"ndmi": ndmi[i], "valid_mask": vm[i], "year": y, "month": m, "day": d})
    return items


def build_model(name, in_shape, aux_dim):
    if name == "unet_lstm_v2":
        return models.build_unet_lstm_v2(in_shape, 1, aux_dim)
    if name == "convlstm":
        return models.build_convlstm(in_shape, 1, aux_dim)
    if name == "image_transformer":
        return models.build_image_transformer(in_shape, 1, aux_dim,
                                              embed_dim=96, num_heads=4,
                                              ff_dim=192, num_blocks=4)
    raise ValueError(f"unknown model {name}")


def mean_std(vals):
    a = np.asarray(vals, dtype=float)
    return round(float(a.mean()), 4), round(float(a.std()), 4)


def main():
    cfg = C.Config.load()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(cfg.paths.cache_dir, "ndmi_266.npz"))
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--val-items", type=int, default=24)
    ap.add_argument("--initial-frac", type=float, default=0.5)
    ap.add_argument("--seq", type=int, default=cfg.sequence_length)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--models", default="unet_lstm_v2,convlstm,image_transformer")
    ap.add_argument("--out", default=os.path.join(cfg.paths.model_dir, "cv"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.folds, args.epochs, args.patience = 2, 2, 2
    os.makedirs(args.out, exist_ok=True)
    model_names = [m for m in args.models.split(",") if m]

    items = load_items(args.cache)
    daily = weather.daily_means(weather.load_weather(cfg.paths.weather_csv),
                                list(weather.SOIL_COLS) + list(weather.WEATHER_FEATURE_COLS))
    folds = ev.walk_forward_folds(len(items), n_folds=args.folds,
                                  initial_frac=args.initial_frac, val_items=args.val_items)
    print(f"{len(items)} scenes, {args.folds} folds, seq={args.seq}, aux=full+season")

    def dr(seg):
        return f"{seg[0]['year']}-{seg[0]['month']:02d}-{seg[0]['day']:02d}..{seg[-1]['year']}-{seg[-1]['month']:02d}-{seg[-1]['day']:02d}"

    per_fold = []                       # list of {fold, dates, metrics per model}
    for fi, fr in enumerate(folds):
        tr_items = items[fr["train"][0]:fr["train"][1]]
        va_items = items[fr["val"][0]:fr["val"][1]]
        te_items = items[fr["test"][0]:fr["test"][1]]
        Xtr, atr, ytr, wtr, aux_names = ev.build_segment(tr_items, daily, cfg.station_name, args.seq, FULL_WEATHER)
        Xva, ava, yva, wva, _ = ev.build_segment(va_items, daily, cfg.station_name, args.seq, FULL_WEATHER)
        Xte, ate, yte, wte, _ = ev.build_segment(te_items, daily, cfg.station_name, args.seq, FULL_WEATHER)
        aux_dim = atr.shape[1]
        rec = {"fold": fi, "train": dr(tr_items), "val": dr(va_items), "test": dr(te_items),
               "sizes": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)}, "metrics": {}}
        print(f"\n=== FOLD {fi}  train {rec['train']} ({len(Xtr)})  val ({len(Xva)})  test {rec['test']} ({len(Xte)}) ===")

        rec["metrics"]["persistence"] = ev.masked_metrics(yte, ev.persistence_predict(Xte), wte)
        rec["metrics"]["climatology"] = ev.masked_metrics(yte, ev.climatology_predict(ytr, len(Xte)), wte)
        print("  persistence", rec["metrics"]["persistence"], " climatology", rec["metrics"]["climatology"])

        for name in model_names:
            tf.keras.backend.clear_session()
            model = models.compile_unet_lstm(build_model(name, Xtr.shape[1:], aux_dim))
            model.fit([Xtr, atr], ytr, sample_weight=wtr,
                      validation_data=([Xva, ava], yva, wva),
                      epochs=args.epochs, batch_size=args.batch, verbose=0,
                      callbacks=[EarlyStopping(monitor="val_loss", patience=args.patience,
                                               restore_best_weights=True)])
            m = ev.masked_metrics(yte, model.predict([Xte, ate], verbose=0), wte)
            rec["metrics"][name] = m
            print(f"  {name:18s} params={model.count_params():>9,}  test={m}")
        per_fold.append(rec)

    # Aggregate across folds.
    all_models = ["persistence", "climatology"] + model_names
    summary = {}
    for name in all_models:
        summary[name] = {}
        for metric in ("mae", "psnr", "ssim"):
            mu, sd = mean_std([f["metrics"][name][metric] for f in per_fold])
            summary[name][metric] = {"mean": mu, "std": sd}

    results = {"n_scenes": len(items), "folds": args.folds, "seq": args.seq,
               "aux_names": aux_names, "per_fold": per_fold, "summary": summary}
    with open(os.path.join(args.out, "cv_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(args.out, "cv_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "MAE_mean", "MAE_std", "PSNR_mean", "PSNR_std", "SSIM_mean", "SSIM_std"])
        for name in all_models:
            s = summary[name]
            w.writerow([name, s["mae"]["mean"], s["mae"]["std"], s["psnr"]["mean"],
                        s["psnr"]["std"], s["ssim"]["mean"], s["ssim"]["std"]])

    print("\n================ WALK-FORWARD CV SUMMARY (mean +/- std over folds) ================")
    print(f"{'model':18s} {'MAE':>16s} {'PSNR':>16s} {'SSIM':>16s}")
    for name in all_models:
        s = summary[name]
        print(f"{name:18s} {s['mae']['mean']:>7.4f}+-{s['mae']['std']:<7.4f} "
              f"{s['psnr']['mean']:>7.2f}+-{s['psnr']['std']:<7.2f} "
              f"{s['ssim']['mean']:>7.4f}+-{s['ssim']['std']:<7.4f}")
    print(f"\nSaved -> {args.out}\nDONE")


if __name__ == "__main__":
    main()
