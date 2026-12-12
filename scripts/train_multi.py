"""Training on two fields: pooled training and transfer between fields.

Each field keeps its own walk-forward folds (``wren.evaluation.walk_forward_folds``),
its own weather station, and its own test blocks. In fold f:

* ``--mode pooled``    train and tune on the fold-f training and validation samples of
                       both fields together, then test on the fold-f test block of each
                       field (two result folders).
* ``--mode transfer``  train and tune on one field only (``--source``), then test on
                       the fold-f test block of the other field (``--target``).

Every training and validation target is checked to be earlier than the first test
date of the field that is tested. Output has the same format as scripts/train_cv.py
(cv_results.json, cv_summary.csv, predictions_fold*.npz), so tools/aggregate_seeds.py
reads it unchanged.

Usage (from the repo root, GPU env on PATH as in run_seeds.sh):
    python scripts/train_multi.py --mode pooled --seed 1 --out-a <dirA> --out-b <dirB>
    python scripts/train_multi.py --mode transfer --source A --seed 1 --out <dir>
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wren import config as C, weather, models, evaluation as ev  # noqa: E402
from train_cv import load_items, build_model, gap_feature, FULL_WEATHER, mean_std  # noqa: E402

FIELDS = {
    "A": {"cache": "data/ndmi/ndmi_csolnok_l2a.npz", "csv": "data/weather/csolnok_weather_daily.csv", "station": "Csolnok"},
    "B": {"cache": "data/ndmi/ndmi_sz24.npz", "csv": "data/weather/pusztaszabolcs_weather_daily.csv",
          "station": "Pusztaszabolcs"},
}


def date_of(it):
    return dt.date(it["year"], it["month"], it["day"])


def segments(field, args):
    """Per fold: (train, val, test) tuples of (X, aux, y, w, gap, target dates) for one field."""
    f = FIELDS[field]
    items = load_items(f["cache"])
    daily = weather.daily_means(weather.load_weather(f["csv"]),
                                list(weather.SOIL_COLS) + list(weather.WEATHER_FEATURE_COLS))
    folds = ev.walk_forward_folds(len(items), n_folds=args.folds, initial_frac=0.5, val_items=24)
    out = []
    for fr in folds:
        parts = []
        for key in ("train", "val", "test"):
            seg = items[fr[key][0]:fr[key][1]]
            X, a, y, w, names = ev.build_segment(seg, daily, f["station"], args.seq, FULL_WEATHER, impute=False)
            parts.append({"X": X, "a": a, "y": y, "w": w, "g": gap_feature(seg, args.seq),
                          "d": [date_of(it) for it in seg[args.seq:]]})
        out.append(parts)
    return out, list(names)


def cut(part, cutoff):
    keep = np.array([d < cutoff for d in part["d"]])
    return {k: (v[keep] if k != "d" else [d for d, s in zip(v, keep) if s]) for k, v in part.items()}


def cat(parts, k):
    return np.concatenate([p[k] for p in parts], axis=0)


def fit_predict(name, tr, va, te_list, args):
    """Train one model on the (pooled) train/val parts and predict every test part."""
    Xtr, atr, ytr, wtr, gtr = (cat(tr, k) for k in ("X", "a", "y", "w", "g"))
    Xva, ava, yva, wva, gva = (cat(va, k) for k in ("X", "a", "y", "w", "g"))
    fill = np.nan_to_num(np.nanmean(atr, axis=0), nan=0.0)
    imp = lambda a: np.where(np.isnan(a), fill, a).astype("float32")
    use_gap = name == "unet_lstm_res"
    aux = lambda a, g: np.concatenate([imp(a), g], axis=1) if use_gap else imp(a)
    tf.keras.backend.clear_session()
    model = models.compile_unet_lstm(build_model(name, Xtr.shape[1:], atr.shape[1]))
    init_w = model.get_weights(); init_val = None
    if name.startswith("unet_lstm_res"):
        init_val = float(model.evaluate([Xva, aux(ava, gva)], yva, sample_weight=wva, verbose=0,
                                        return_dict=True)["loss"])
    t0 = time.time()
    hist = model.fit([Xtr, aux(atr, gtr)], ytr, sample_weight=wtr,
                     validation_data=([Xva, aux(ava, gva)], yva, wva),
                     epochs=args.epochs, batch_size=args.batch, verbose=0,
                     callbacks=[EarlyStopping(monitor="val_loss", patience=args.patience,
                                              restore_best_weights=True)])
    kept = init_val is not None and init_val <= float(np.min(hist.history["val_loss"]))
    if kept:
        model.set_weights(init_w)
    preds = [model.predict([te["X"], aux(te["a"], te["g"])], verbose=0) for te in te_list]
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    info = {"params": int(model.count_params()), "epochs_run": len(h["loss"]),
            "best_epoch": int(np.argmin(h["val_loss"])) + 1, "best_val_loss": float(np.min(h["val_loss"])),
            "seconds": round(time.time() - t0, 1), "init_val_loss": init_val, "kept_init": bool(kept),
            "n_train": int(len(Xtr)), "n_val": int(len(Xva))}
    return preds, h, info


def write(out, per_fold, model_names, meta):
    import csv
    os.makedirs(out, exist_ok=True)
    allm = ["persistence", "climatology"] + model_names
    summary = {m: {q: dict(zip(("mean", "std"), mean_std([f["metrics"][m][q] for f in per_fold])))
                   for q in ("mae", "psnr", "ssim")} for m in allm}
    json.dump({**meta, "per_fold": per_fold, "summary": summary}, open(os.path.join(out, "cv_results.json"), "w"), indent=2)
    with open(os.path.join(out, "cv_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "MAE_mean", "MAE_std", "PSNR_mean", "PSNR_std", "SSIM_mean", "SSIM_std"])
        for m in allm:
            s = summary[m]
            w.writerow([m, s["mae"]["mean"], s["mae"]["std"], s["psnr"]["mean"], s["psnr"]["std"],
                        s["ssim"]["mean"], s["ssim"]["std"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pooled", "transfer"], required=True)
    ap.add_argument("--source", choices=["A", "B"], default="A")
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-a", default=None)
    ap.add_argument("--out-b", default=None)
    ap.add_argument("--test-field", choices=["A", "B"], default=None,
                    help="pooled mode: test on this field only, so the date cutoff is set by its own test block")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seq", type=int, default=C.Config.load().sequence_length)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--models", default="unet_lstm_v2,convlstm,image_transformer,unet_lstm_res")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.folds, args.epochs, args.patience = 2, 2, 2
    if args.seed is not None:
        tf.random.set_seed(args.seed); np.random.seed(args.seed)
    names = [m for m in args.models.split(",") if m]
    seg = {}
    for fld in ("A", "B"):
        seg[fld], aux_names = segments(fld, args)

    if args.mode == "pooled":
        targets = {"A": args.out_a, "B": args.out_b}
        if args.test_field:
            targets = {args.test_field: targets[args.test_field]}
    else:
        tgt = "B" if args.source == "A" else "A"
        targets = {tgt: args.out}
    per_fold = {t: [] for t in targets}

    for f in range(args.folds):
        srcs = ["A", "B"] if args.mode == "pooled" else [args.source]
        tr = [seg[s][f][0] for s in srcs]; va = [seg[s][f][1] for s in srcs]
        tests = {t: seg[t][f][2] for t in targets}
        # the fields have different dates: drop training and validation samples whose
        # target is not earlier than the first test date of the fold
        cutoff = min(min(te["d"]) for te in tests.values())
        tr = [cut(p, cutoff) for p in tr]; va = [cut(p, cutoff) for p in va]
        tr = [p for p in tr if len(p["X"])]; va = [p for p in va if len(p["X"])]
        for t, te in tests.items():          # no training or validation target may follow the test block
            last_fit = max(max(p["d"]) for p in tr + va)
            assert last_fit < min(te["d"]), (f, t, last_fit, min(te["d"]))
        recs = {}
        for t, te in tests.items():
            ytr_t = cat(tr, "y")
            recs[t] = {"fold": f, "test": f"{te['d'][0]}..{te['d'][-1]}", "trained_on": srcs,
                       "sizes": {"train": int(sum(len(p["X"]) for p in tr)), "val": int(sum(len(p["X"]) for p in va)),
                                 "test": int(len(te["X"]))},
                       "metrics": {"persistence": ev.masked_metrics(te["y"], te["X"][:, -1], te["w"]),
                                   "climatology": ev.masked_metrics(te["y"], ev.climatology_predict(ytr_t, len(te["X"])), te["w"])},
                       "history": {}, "training": {}}
            recs[t]["_preds"] = {"y": te["y"][..., 0].astype("float16"), "w": te["w"].astype(bool),
                                 "last": te["X"][:, -1, ..., 0].astype("float16"),
                                 "dates": np.array([str(d) for d in te["d"]]),
                                 "gap_days": (te["g"][:, 0] * 30).round().astype("int16"),
                                 "mae_persistence": ev.per_sample_mae(te["y"], te["X"][:, -1], te["w"])}
        print(f"=== fold {f}: trained on {srcs}, tested on {list(tests)}")
        for name in names:
            preds, h, info = fit_predict(name, tr, va, list(tests.values()), args)
            for (t, te), p in zip(tests.items(), preds):
                recs[t]["metrics"][name] = ev.masked_metrics(te["y"], p, te["w"])
                recs[t]["history"][name] = h; recs[t]["training"][name] = info
                recs[t]["_preds"][name] = p[..., 0].astype("float16")
                recs[t]["_preds"][f"mae_{name}"] = ev.per_sample_mae(te["y"], p, te["w"])
                print(f"  {name:18s} test {t}: {recs[t]['metrics'][name]}")
        for t, out in targets.items():
            os.makedirs(out, exist_ok=True)
            np.savez_compressed(os.path.join(out, f"predictions_fold{f + 1}.npz"), **recs[t].pop("_preds"))
            per_fold[t].append(recs[t])
    for t, out in targets.items():
        write(out, per_fold[t], names, {"mode": args.mode, "test_field_only": args.test_field, "trained_on": ["A", "B"] if args.mode == "pooled" else [args.source],
                                        "tested_on": t, "seed": args.seed, "aux_names": aux_names, "folds": args.folds})
        print("saved", out)


if __name__ == "__main__":
    main()
