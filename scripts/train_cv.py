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

Experiments of the paper (defaults reproduce the main walk-forward run):
    --split random       shuffle the pooled samples into folds instead (leaky split)
    --loss filled        train on every pixel, no mask in the loss
    --no-weather         auxiliary input = season only (ablation of the weather)
    --models unet_lstm_res_nogap   residual model without the revisit-gap input
    --models unet_lstm_res   residual U-Net-LSTM (predicts the change from the
                             last image) with the revisit gap as an extra input
    --cache/--weather-csv/--station   another field (e.g. SZ-24)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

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


def build_model(name, in_shape, aux_dim, extra_gap=True):
    if name == "unet_lstm_res_nogap":
        return models.build_unet_lstm_v2(in_shape, 1, aux_dim, residual=True)
    if name == "unet_lstm_res":
        return models.build_unet_lstm_v2(in_shape, 1, aux_dim + int(extra_gap), residual=True)
    if name == "unet_lstm_v2":
        return models.build_unet_lstm_v2(in_shape, 1, aux_dim)
    if name == "convlstm":
        return models.build_convlstm(in_shape, 1, aux_dim)
    if name == "image_transformer":
        return models.build_image_transformer(in_shape, 1, aux_dim,
                                              embed_dim=96, num_heads=4,
                                              ff_dim=192, num_blocks=4)
    raise ValueError(f"unknown model {name}")


def gap_feature(items_seg, seq, horizon=1):
    """Days between the last input image and the target, scaled by 30 days."""
    import datetime as dt
    d = [dt.date(it["year"], it["month"], it["day"]) for it in items_seg]
    return np.array([[(d[i + seq - 1 + horizon] - d[i + seq - 1]).days / 30.0]
                     for i in range(len(d) - seq - horizon + 1)], dtype="float32")


def aux_v2_segment(items_seg, table, seq, horizon=1):
    """weather.AUX_V2 + target day of year (sin, cos) for every sample of a segment."""
    import datetime as dt
    d = [dt.date(it["year"], it["month"], it["day"]) for it in items_seg]
    out = []
    for i in range(len(d) - seq - horizon + 1):
        L, T = i + seq - 1, i + seq - 1 + horizon
        doy = d[T].timetuple().tm_yday
        v = weather.aux_v2(table, d[max(L - 1, 0)], d[L], d[T])
        if L == 0:   # one-image input: no earlier image in the segment, so the rain since it is unknown
            v[weather.AUX_V2.index("rain_since_previous")] = float("nan")
        out.append(v + [np.sin(2 * np.pi * doy / 365.0), np.cos(2 * np.pi * doy / 365.0)])
    return np.array(out, dtype="float32")


def random_folds(n_samples, n_folds, val_n, seed=42):
    """Shuffled sample folds (the leaky design): test fold k, val drawn from the rest."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    out = []
    for te in np.array_split(perm, n_folds):
        rest = np.setdiff1d(perm, te)
        va = rng.choice(rest, size=val_n, replace=False)
        out.append({"train": np.setdiff1d(rest, va), "val": np.sort(va), "test": np.sort(te)})
    return out


def mean_std(vals):
    a = np.asarray(vals, dtype=float)
    return round(float(a.mean()), 4), round(float(a.std()), 4)


def main():
    cfg = C.Config.load()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=cfg.paths.ndmi_cache)
    ap.add_argument("--weather-csv", default=cfg.paths.weather_csv)
    ap.add_argument("--station", default=cfg.station_name)
    ap.add_argument("--split", choices=["walk", "random"], default="walk")
    ap.add_argument("--loss", choices=["masked", "filled"], default="masked")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-weather", action="store_true")
    ap.add_argument("--standardize-aux", action="store_true",
                    help="z-score the weather columns with the mean and SD of the training samples")
    ap.add_argument("--aux", choices=["v1", "v2"], default="v1",
                    help="v1: four station variables on the last image date (the original design); "
                         "v2: weather.AUX_V2 (adds rain, the soil profile, the drought index and the gap), "
                         "standardized with the training samples")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--val-items", type=int, default=24)
    ap.add_argument("--initial-frac", type=float, default=0.5)
    ap.add_argument("--seq", type=int, default=cfg.sequence_length)
    ap.add_argument("--horizon", type=int, default=1,
                    help="acquisitions ahead: 1 = next image (the main design)")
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
    if args.seed is not None:
        tf.random.set_seed(args.seed); np.random.seed(args.seed)
    daily = weather.daily_means(weather.load_weather(args.weather_csv),
                                list(weather.SOIL_COLS) + list(weather.WEATHER_FEATURE_COLS))
    folds = ev.walk_forward_folds(len(items), n_folds=args.folds,
                                  initial_frac=args.initial_frac, val_items=args.val_items)
    print(f"{len(items)} scenes, {args.folds} folds, seq={args.seq}, aux=full+season, "
          f"split={args.split}, loss={args.loss}, station={args.station}")
    H = args.horizon
    if args.aux == "v2":
        if args.split != "walk" or args.no_weather or args.standardize_aux:
            raise SystemExit("--aux v2 is implemented for the walk-forward split with weather")
        table = weather.load_daily_table(args.weather_csv)
    if H != 1 and args.split != "walk":
        raise SystemExit("--horizon is only implemented for the walk-forward split")
    if args.split == "random":
        # Pool every sequence of the record, then shuffle samples into folds.
        Xa, aa, ya, wa, _ = ev.build_segment(items, daily, args.station, args.seq, FULL_WEATHER, impute=False)
        ga = gap_feature(items, args.seq)
        da = [f"{it['year']}-{it['month']:02d}-{it['day']:02d}" for it in items[args.seq:]]
        val_n = len(ev.build_segment(items[folds[0]["val"][0]:folds[0]["val"][1]], daily,
                                     args.station, args.seq, FULL_WEATHER)[0])
        rfolds = random_folds(len(Xa), args.folds, val_n)

    def dr(seg):
        return f"{seg[0]['year']}-{seg[0]['month']:02d}-{seg[0]['day']:02d}..{seg[-1]['year']}-{seg[-1]['month']:02d}-{seg[-1]['day']:02d}"

    per_fold = []                       # list of {fold, dates, metrics per model}
    for fi, fr in enumerate(folds):
        if args.split == "random":
            rf = rfolds[fi]
            (Xtr, atr, ytr, wtr, gtr), (Xva, ava, yva, wva, gva), (Xte, ate, yte, wte, gte) = [
                (Xa[s], aa[s], ya[s], wa[s], ga[s]) for s in (rf["train"], rf["val"], rf["test"])]
            aux_names = list(FULL_WEATHER) + ["doy_sin", "doy_cos"]
            te_dates = [da[i] for i in rf["test"]]
            rec = {"fold": fi, "train": "random", "val": "random", "test": "random"}
        else:
            tr_items = items[fr["train"][0]:fr["train"][1]]
            va_items = items[fr["val"][0]:fr["val"][1]]
            te_items = items[fr["test"][0]:fr["test"][1]]
            Xtr, atr, ytr, wtr, aux_names = ev.build_segment(tr_items, daily, args.station, args.seq, FULL_WEATHER, impute=False, horizon=H)
            Xva, ava, yva, wva, _ = ev.build_segment(va_items, daily, args.station, args.seq, FULL_WEATHER, impute=False, horizon=H)
            Xte, ate, yte, wte, _ = ev.build_segment(te_items, daily, args.station, args.seq, FULL_WEATHER, impute=False, horizon=H)
            gtr, gva, gte = (gap_feature(s, args.seq, H) for s in (tr_items, va_items, te_items))
            te_dates = [f"{it['year']}-{it['month']:02d}-{it['day']:02d}" for it in te_items[args.seq - 1 + H:]]
            if args.aux == "v2":
                atr, ava, ate = (aux_v2_segment(s, table, args.seq, H) for s in (tr_items, va_items, te_items))
                aux_names = list(weather.AUX_V2) + ["doy_sin", "doy_cos"]
            rec = {"fold": fi, "train": dr(tr_items), "val": dr(va_items), "test": dr(te_items)}
        # Missing weather readings: the mean of the training samples, for every segment.
        missing = {k: int(np.isnan(a).any(axis=1).sum()) for k, a in (("train", atr), ("val", ava), ("test", ate))}
        fill = np.nan_to_num(np.nanmean(atr, axis=0), nan=0.0)
        atr, ava, ate = (np.where(np.isnan(a), fill, a).astype("float32") for a in (atr, ava, ate))
        if args.aux == "v2":                    # every column but the season encoding
            nw = atr.shape[1] - 2
            mu, sd = atr[:, :nw].mean(axis=0), atr[:, :nw].std(axis=0) + 1e-6
            atr, ava, ate = (np.concatenate([(a[:, :nw] - mu) / sd, a[:, nw:]], axis=1).astype("float32")
                             for a in (atr, ava, ate))
            rec["aux_standardization"] = {"mean": mu.round(4).tolist(), "sd": sd.round(4).tolist()}
        if args.standardize_aux:                # weather columns only; the season encoding is already in [-1, 1]
            nw = atr.shape[1] - 2
            mu, sd = atr[:, :nw].mean(axis=0), atr[:, :nw].std(axis=0) + 1e-6
            atr, ava, ate = (np.concatenate([(a[:, :nw] - mu) / sd, a[:, nw:]], axis=1).astype("float32")
                             for a in (atr, ava, ate))
            rec["aux_standardization"] = {"mean": mu.round(4).tolist(), "sd": sd.round(4).tolist()}
        if args.no_weather:                     # season only (the last two columns)
            atr, ava, ate = atr[:, -2:], ava[:, -2:], ate[:, -2:]
            aux_names = list(aux_names)[-2:]
        aux_dim = atr.shape[1]
        rec.update({"sizes": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)}, "metrics": {},
                    "samples_with_missing_weather": missing})
        print(f"\n=== FOLD {fi}  train {rec['train']} ({len(Xtr)})  val ({len(Xva)})  test {rec['test']} ({len(Xte)}) ===")
        assert len(te_dates) == len(yte), (len(te_dates), len(yte))
        preds = {"y": yte[..., 0].astype("float16"), "w": wte.astype(bool),
                 "last": Xte[:, -1, ..., 0].astype("float16"), "dates": np.array(te_dates),
                 "aux": ate.astype("float32"), "aux_names": np.array(list(aux_names)),
                 "gap_days": (gte[:, 0] * 30.0).round().astype("int16"),
                 "mae_persistence": ev.per_sample_mae(yte, Xte[:, -1], wte)}
        rec["metrics"]["persistence"] = ev.masked_metrics(yte, ev.persistence_predict(Xte), wte)
        rec["metrics"]["climatology"] = ev.masked_metrics(yte, ev.climatology_predict(ytr, len(Xte)), wte)
        print("  persistence", rec["metrics"]["persistence"], " climatology", rec["metrics"]["climatology"])

        for name in model_names:
            tf.keras.backend.clear_session()
            model = models.compile_unet_lstm(build_model(name, Xtr.shape[1:], aux_dim, extra_gap=args.aux == "v1"))
            use_gap = name == "unet_lstm_res" and args.aux == "v1"     # v2 has the gap in the vector
            init_w = model.get_weights()
            init_val = None
            if name.startswith("unet_lstm_res"):      # the untrained residual model is persistence
                a_va0 = np.concatenate([ava, gva], axis=1) if use_gap else ava
                init_val = float(model.evaluate([Xva, a_va0], yva, sample_weight=(wva if args.loss == "masked" else np.ones_like(wva)),
                                                verbose=0, return_dict=True)["loss"])
            a_tr, a_va, a_te = ((np.concatenate([a, g], axis=1) if use_gap else a)
                                for a, g in ((atr, gtr), (ava, gva), (ate, gte)))
            # masked: loss only on in-field pixels; filled: every pixel of the window counts
            sw_tr, sw_va = (wtr, wva) if args.loss == "masked" else (np.ones_like(wtr), np.ones_like(wva))
            t0 = time.time()
            hist = model.fit([Xtr, a_tr], ytr, sample_weight=sw_tr,
                      validation_data=([Xva, a_va], yva, sw_va),
                      epochs=args.epochs, batch_size=args.batch, verbose=0,
                      callbacks=[EarlyStopping(monitor="val_loss", patience=args.patience,
                                               restore_best_weights=True)])
            kept_init = init_val is not None and init_val <= float(np.min(hist.history["val_loss"]))
            if kept_init:                             # no epoch beat the start: keep persistence
                model.set_weights(init_w)
            pte = model.predict([Xte, a_te], verbose=0)
            m = ev.masked_metrics(yte, pte, wte)
            rec["metrics"][name] = m
            preds[name] = pte[..., 0].astype("float16")
            preds[f"mae_{name}"] = ev.per_sample_mae(yte, pte, wte)
            h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
            rec.setdefault("history", {})[name] = h
            rec.setdefault("training", {})[name] = {
                "params": int(model.count_params()), "epochs_run": len(h["loss"]),
                "best_epoch": int(np.argmin(h["val_loss"])) + 1,
                "best_val_loss": float(np.min(h["val_loss"])), "seconds": round(time.time() - t0, 1),
                "init_val_loss": init_val, "kept_init": bool(kept_init)}
            print(f"  {name:18s} params={model.count_params():>9,}  test={m}")
        np.savez_compressed(os.path.join(args.out, f"predictions_fold{fi + 1}.npz"), **preds)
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
               "split": args.split, "horizon": args.horizon, "aux": args.aux, "loss": args.loss, "seed": args.seed, "no_weather": bool(args.no_weather), "standardize_aux": bool(args.standardize_aux), "station": args.station, "cache": os.path.basename(args.cache),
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
