"""Decomposed NDMI forecaster: a field-level change model plus a per-pixel deviation model.

A third to two thirds of the persistence error of the next image is a shift of the whole
field (the field-mean change between the last image and the target); the rest is
the spatial pattern of the change. The forecaster therefore has two stages:

  1. field shift: ridge regression of the field-mean change m_T - m_L on a few
     field-level predictors (the last two field-mean changes, the anomaly of the last
     field mean from a seasonal climatology, the climatological change to the
     target date, the gap to the target, the day of year, and station weather on and
     before the last image date). One row per sample: 100-200 rows per fold.
  2. pixel deviation: histogram gradient boosting of each in-field pixel's change
     minus the field-mean change, on pixel features (last three values, their
     changes, offsets from the field mean and from the pixel's training mean) plus
     the field-level predictors. One row per sample and pixel: 10^5-10^6 rows.

  forecast = x_last + lambda_s * shift_hat + lambda_d * deviation_hat

The ridge penalty and the two shrinkage factors lambda in [0, 1] are chosen on the
validation segment of each fold only, so with no skill on validation the forecast
falls back to persistence. The folds, segments, horizons and masks are those of
scripts/train_cv.py; the test block is never seen. Reference variants: "shift"
(stage 1 only), "pixel" (gradient boosting of the full change of each pixel, no
decomposition), and "_wx" versions of shift and decomposed that also use the
station records between the last image and the target date (weather, and the changes of
soil moisture, drought index and water deficit). These are observed after the forecast
date, so the variants are oracle-input references, not forecasts; tuned on the same small
validation block, they are not an upper bound and can be worse than the plain model.

Water-stress probabilities (thresholds 0.0 and 0.2) are centered on the decomposed
forecast with a normal error whose spread is the robust SD (1.4826 x MAD) of the
validation residuals: the same form as smoothed persistence, which is centered on
the last image with the spread of the one-step change.

Usage (CPU; wren.evaluation imports TensorFlow, so use tf210):
    CUDA_VISIBLE_DEVICES=-1 $E/python.exe tools/pixel_model.py --field A --horizons 1,2,3,4,6
Writes results/pixel/<design>/ (summary.json, samples.npz) for each field and horizon.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from wren.evaluation import walk_forward_folds, masked_ssim  # noqa: E402
from wren import weather  # noqa: E402

FIELDS = {"A": ("data/ndmi/ndmi_csolnok_l2a.npz", "data/weather/csolnok_weather_daily.csv", "cv"),
          "B": ("data/ndmi/ndmi_sz24.npz", "data/weather/pusztaszabolcs_weather_daily.csv", "cv_sz24")}
SEQ, T1, T2 = 3, 0.0, 0.2
# --history 1 drops every input taken from the two earlier images (their values, changes,
# field means and gaps) and keeps the samples of the three-image design, so both are
# scored on the same targets.
HIST = 3
P_KEEP1 = [0, 5, 6, 7]                       # x0, x0 - field mean, pixel train mean, x0 - pixel mean
S_DROP1 = {1, 2, 3, 5, 6}                     # m1, m2, m0 - m1, gap_1, gap_2
F_DROP1 = 2                                   # last two field-mean changes in the shift table


def load(field):
    npz, csv, _ = FIELDS[field]
    z = np.load(os.path.join(ROOT, npz))
    dates = [dt.date(*map(int, d)) for d in z["dates"]]
    w = weather.load_daily_table(os.path.join(ROOT, csv))
    return z["ndmi"].astype("float32"), z["valid_mask"][0], dates, w


def known(w, d_prev, d_last, d_target):
    """weather.AUX_V2 without the gap (the gap is a separate feature)."""
    return weather.aux_v2(w, d_prev, d_last, d_target)[:-1]


INT_NAMES = weather.INTERVAL_NAMES
KNOWN_NAMES = weather.AUX_V2[:-1]


def harmonic_fit(doy, y):
    a = 2 * np.pi * np.asarray(doy) / 365.25
    A = np.column_stack([np.ones_like(a), np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return lambda d: np.column_stack([np.ones_like(np.atleast_1d(d)), *[f(k * 2 * np.pi * np.atleast_1d(d) / 365.25)
                                      for k in (1, 2) for f in (np.sin, np.cos)]]) @ coef


def samples(lo, hi, h):
    """(last-input index, target index) of every sample inside the segment [lo, hi)."""
    return [(i + SEQ - 1, i + SEQ - 1 + h) for i in range(lo, hi - SEQ - h + 1)]


def features(ndmi, fp, dates, w, pairs, ctx, future_wx):
    """Feature matrix (rows = samples x in-field pixels) and target change."""
    rows, tgt, base = [], [], []
    npx = int(fp.sum())
    for L, T in pairs:
        x0, x1, x2 = ndmi[L][fp], ndmi[L - 1][fp], ndmi[L - 2][fp]
        m0, m1, m2 = x0.mean(), x1.mean(), x2.mean()
        dL, dT = dates[L], dates[T]
        doyL, doyT = dL.timetuple().tm_yday, dT.timetuple().tm_yday
        cL, cT = float(ctx["clim"](doyL)[0]), float(ctx["clim"](doyT)[0])
        g = (dT - dL).days
        g1, g2 = (dL - dates[L - 1]).days, (dates[L - 1] - dates[L - 2]).days
        kn = known(w, dates[L - 1], dL, dT)
        scal = [m0, m1, m2, m0 - m1, g, g1, g2, np.sin(2 * np.pi * doyT / 365.25), np.cos(2 * np.pi * doyT / 365.25),
                cL, cT, cT - cL, m0 - cL] + kn
        if future_wx:
            scal += weather.interval_summary(w, dL, dT)
        S = np.tile(np.asarray(scal, dtype="float32"), (npx, 1))
        P = np.column_stack([x0, x1, x2, x0 - x1, x1 - x2, x0 - m0, ctx["pix_mean"], x0 - ctx["pix_mean"]])
        if HIST == 1:
            P = P[:, P_KEEP1]
            S = S[:, [k for k in range(S.shape[1]) if k not in S_DROP1]]
        rows.append(np.hstack([P, S]).astype("float32"))
        tgt.append(ndmi[T][fp] - x0)
        base.append(x0)
    return np.vstack(rows), np.concatenate(tgt), np.concatenate(base)


FEAT_NAMES = (["x0", "x1", "x2", "dx01", "dx12", "x0_minus_fieldmean", "pix_train_mean", "x0_minus_pixmean",
               "m0", "m1", "m2", "dm01", "gap_target", "gap_1", "gap_2", "doyT_sin", "doyT_cos",
               "clim_last", "clim_target", "clim_change", "anom_last"]
              + list(KNOWN_NAMES))


def stress_class(v):
    return np.where(v < T1, 0, np.where(v < T2, 1, 2))


def per_sample(err, npx):
    return err.reshape(-1, npx).mean(1)


def metrics_images(y, p, fp):
    """Masked MAE / PSNR / SSIM of a set of images given as (N, npx) in-field vectors."""
    H, W = fp.shape
    mae = float(np.abs(p - y).mean())
    ps, ss = [], []
    for i in range(len(y)):
        mse = float(((p[i] - y[i]) ** 2).mean())
        ps.append(10 * np.log10(4.0 / mse) if mse > 1e-10 else 100.0)
        Y, Pm = np.zeros((H, W)), np.zeros((H, W))
        Y[fp], Pm[fp] = y[i], p[i]
        ss.append(masked_ssim(Y, Pm, fp))
    return {"mae": round(mae, 4), "psnr": round(float(np.mean(ps)), 2), "ssim": round(float(np.mean(ss)), 4)}


def field_table(ndmi, fp, dates, w, pairs, ctx, future_wx):
    """Field-level predictors and the field-mean change of each sample."""
    X, y = [], []
    for L, T in pairs:
        ms = [ndmi[k][fp].mean() for k in (L, L - 1, L - 2)]
        dL, dT = dates[L], dates[T]
        cL = float(ctx["clim"](dL.timetuple().tm_yday)[0])
        cT = float(ctx["clim"](dT.timetuple().tm_yday)[0])
        doyT = dT.timetuple().tm_yday
        r = [ms[0] - ms[1], ms[1] - ms[2], ms[0] - cL, cT - cL, (dT - dL).days,
             np.sin(2 * np.pi * doyT / 365.25), np.cos(2 * np.pi * doyT / 365.25)]
        r += known(w, dates[L - 1], dL, dT)
        if future_wx:
            r += weather.interval_summary(w, dL, dT)
        X.append(r[F_DROP1:] if HIST == 1 else r)
        y.append(ndmi[T][fp].mean() - ms[0])
    return np.array(X, dtype="float64"), np.array(y)


LAMBDAS = np.linspace(0, 1, 11)


def fit_shift(Xtr, ytr, Xva, yva):
    """Ridge on standardized predictors; penalty and shrinkage chosen on validation."""
    from sklearn.linear_model import Ridge
    mu = np.nanmean(Xtr, 0)
    fill = lambda X: np.where(np.isnan(X), mu, X)
    sd = fill(Xtr).std(0) + 1e-9
    z = lambda X: (fill(X) - mu) / sd
    best = None
    for a in (0.1, 1, 10, 100, 1000):
        m = Ridge(alpha=a).fit(z(Xtr), ytr)
        pv = m.predict(z(Xva))
        for lam in LAMBDAS:
            e = np.abs(lam * pv - yva).mean()
            if best is None or e < best[0] - 1e-12:
                best = (e, a, lam, m)
    _, a, lam, m = best
    return (lambda X: lam * m.predict(z(X))), {"alpha": a, "lambda": float(lam)}


def run(field, h, seeds, max_rows, out_root):
    from scipy.stats import norm
    from sklearn.ensemble import HistGradientBoostingRegressor
    ndmi, fp, dates, w = load(field)
    npx = int(fp.sum())
    folds = walk_forward_folds(len(dates), 4, initial_frac=0.5, val_items=24)
    design = FIELDS[field][2] + ("" if h == 1 else f"_h{h}")
    out = os.path.join(out_root, design)
    os.makedirs(out, exist_ok=True)
    res = {"field": field, "horizon": h, "seeds": seeds, "max_rows": max_rows, "history": HIST,
           "pixel_features": FEAT_NAMES if HIST == 3 else [n for k, n in enumerate(FEAT_NAMES) if (k < 8 and k in P_KEEP1) or (k >= 8 and k - 8 not in S_DROP1)],
           "future_weather_features": [f"next_{n}" for n in INT_NAMES], "per_fold": []}
    keep = {}
    gbm = lambda s: HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_iter=400,
                                                  max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
                                                  early_stopping=False, random_state=s)

    def staged_best(m, Xva, tva, Xte):
        """Iteration and shrinkage with the lowest validation MAE; 0 iterations = no change."""
        best = (np.abs(tva).mean(), 0, 0.0)
        for k, p in enumerate(m.staged_predict(Xva)):
            for lam in LAMBDAS[1:]:
                e = np.abs(lam * p - tva).mean()
                if e < best[0] - 1e-12:
                    best = (e, k + 1, float(lam))
        if best[1] == 0:
            return np.zeros(len(Xte), dtype="float32"), np.zeros(len(Xva)), 0, 0.0
        for k, (pt, pv) in enumerate(zip(m.staged_predict(Xte), m.staged_predict(Xva))):
            if k + 1 == best[1]:
                return best[2] * pt, best[2] * pv, best[1], best[2]

    for fi, fr in enumerate(folds):
        tr, va, te = (samples(*fr[k], h) for k in ("train", "val", "test"))
        tr_idx = sorted({T for _, T in tr})
        fm = np.array([ndmi[k][fp].mean() for k in tr_idx])
        ctx = {"clim": harmonic_fit([dates[k].timetuple().tm_yday for k in tr_idx], fm),
               "pix_mean": np.mean([ndmi[k][fp] for k in tr_idx], axis=0)}
        yte = np.array([ndmi[T][fp] for _, T in te])
        yva = np.array([ndmi[T][fp] for _, T in va])
        last = np.array([ndmi[L][fp] for L, _ in te])
        lastva = np.array([ndmi[L][fp] for L, _ in va])
        rec = {"fold": fi, "sizes": {"train": len(tr), "val": len(va), "test": len(te)},
               "test_dates": [str(dates[T]) for _, T in te],
               "gap_days": [(dates[T] - dates[L]).days for L, T in te], "metrics": {}, "settings": {}}
        rec["metrics"]["persistence"] = metrics_images(yte, last, fp)
        F = f"fold{fi + 1}_"
        keep[F + "dates"] = np.array(rec["test_dates"])
        keep[F + "gap_days"] = np.array(rec["gap_days"], dtype="int16")
        keep[F + "y"] = yte.astype("float16")
        keep[F + "last"] = last.astype("float16")
        keep[F + "mae_persistence"] = np.abs(last - yte).mean(1).astype("float32")
        preds = {}
        for fut in (False, True):
            sfx = "_wx" if fut else ""
            # stage 1: field shift
            Ftr, str_ = field_table(ndmi, fp, dates, w, tr, ctx, fut)
            Fva, sva = field_table(ndmi, fp, dates, w, va, ctx, fut)
            Fte, _ = field_table(ndmi, fp, dates, w, te, ctx, fut)
            f_shift, info = fit_shift(Ftr, str_, Fva, sva)
            rec["settings"]["shift" + sfx] = info
            sh_te, sh_va = f_shift(Fte), f_shift(Fva)
            preds["shift" + sfx] = last + sh_te[:, None]
            # stage 2: pixel deviation from the field-mean change
            Xtr, dtr, _ = features(ndmi, fp, dates, w, tr, ctx, fut)
            Xva, dva, _ = features(ndmi, fp, dates, w, va, ctx, fut)
            Xte, _, _ = features(ndmi, fp, dates, w, te, ctx, fut)
            dev_tr = dtr - np.repeat(str_, npx)
            dev_va = dva - np.repeat(sva, npx)
            dec_te, dec_va, plain_te = [], [], []
            for s in seeds:
                sel = np.random.default_rng(s).choice(len(Xtr), size=min(max_rows, len(Xtr)), replace=False)
                m = gbm(s).fit(Xtr[sel], dev_tr[sel])
                pt, pv, it, lam = staged_best(m, Xva, dev_va, Xte)
                rec["settings"].setdefault("deviation" + sfx, []).append({"iters": it, "lambda": lam})
                dec_te.append(last + sh_te[:, None] + pt.reshape(len(te), npx))
                dec_va.append(lastva + sh_va[:, None] + pv.reshape(len(va), npx))
                if not fut:          # reference: one model of the full pixel change
                    m2 = gbm(s).fit(Xtr[sel], dtr[sel])
                    pt2, _, it2, lam2 = staged_best(m2, Xva, dva, Xte)
                    rec["settings"].setdefault("pixel", []).append({"iters": it2, "lambda": lam2})
                    plain_te.append(last + pt2.reshape(len(te), npx))
            preds["decomposed" + sfx] = np.mean(dec_te, 0)
            for k, s in enumerate(seeds):
                keep[F + f"mae_decomposed{sfx}_seed{s}"] = np.abs(dec_te[k] - yte).mean(1).astype("float32")
            if not fut:
                preds["pixel"] = np.mean(plain_te, 0)
                # stress probabilities centered on the decomposed forecast
                r = np.mean(dec_va, 0) - yva
                sig = float(1.4826 * np.median(np.abs(r - np.median(r))))
                mu = preds["decomposed"]
                p0 = norm.cdf((T1 - mu) / sig)
                p2 = 1 - norm.cdf((T2 - mu) / sig)
                keep[F + "stress_prob"] = np.stack([p0, 1 - p0 - p2, p2], -1).astype("float16")
                rec["settings"]["stress_sigma"] = sig
        for k, p in preds.items():
            rec["metrics"][k] = metrics_images(yte, p, fp)
            keep[F + f"mae_{k}"] = np.abs(p - yte).mean(1).astype("float32")
        keep[F + "pred_decomposed"] = preds["decomposed"].astype("float16")
        print(f"[{design}] fold{fi + 1} " + "  ".join(f"{k} {v['mae']}" for k, v in rec["metrics"].items())
              + f"  shift {rec['settings']['shift']}", flush=True)
        res["per_fold"].append(rec)
    summ = {}
    for k in res["per_fold"][0]["metrics"]:
        for met in ("mae", "psnr", "ssim"):
            v = [f["metrics"][k][met] for f in res["per_fold"]]
            summ[f"{k}_{met}"] = [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
    res["summary"] = summ
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    np.savez_compressed(os.path.join(out, "samples.npz"), **keep)
    print(f"[{design}] SUMMARY " + "  ".join(f"{k} {v}" for k, v in summ.items() if k.endswith("mae")), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", choices=["A", "B"], required=True)
    ap.add_argument("--horizons", default="1")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--max-rows", type=int, default=300000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pixel"))
    ap.add_argument("--history", type=int, choices=[1, 3], default=3,
                    help="input images whose values enter the features (1 = last image only)")
    a = ap.parse_args()
    global HIST
    HIST = a.history
    seeds = [int(s) for s in a.seeds.split(",")]
    for h in (int(x) for x in a.horizons.split(",")):
        t0 = time.time()
        run(a.field, h, seeds, a.max_rows, a.out)
        print(f"horizon {h} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
