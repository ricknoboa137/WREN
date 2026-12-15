"""Skill on stress-class changes, and the seed ensemble as a probabilistic forecast.

Persistence repeats the last stress map, so it can never predict a pixel whose stress
class changes. This script scores every learned model on those changes, and treats the
five training seeds of a design as an ensemble:

* change detection   -- a change is predicted where the forecast class differs from the
                        class of the last input image, and observed where the target
                        class differs from it. Precision, recall and F1 of predicted
                        changes; persistence predicts none (recall 0).
* changed pixels     -- class accuracy and MAE on the pixels whose class changed,
                        against persistence (accuracy 0 by definition).
* ensemble           -- MAE of the mean of the seeds' forecasts; the drought probability
                        (share of seeds forecasting the drought class) scored with the
                        Brier score against the observed drought class, against
                        persistence and single seeds; and the correlation between the
                        spread of the seeds and the error of the ensemble mean (per pixel).
* reference forecasts -- for the two main designs, linear extrapolation (2 x last - previous
                        image) scored on the same change metrics, and a smoothed persistence
                        probability of drought, P = Phi(-last / sigma), with sigma the spread of
                        the one-step change of the in-field pixels over the scene pairs whose
                        later image precedes the first test target of the fold (robust MAD
                        estimate, and the plain standard deviation). Per-sample Brier scores
                        of the ensembles are compared with it by a Newey-West t-test of the mean
                        difference (and, for reference, a Wilcoxon signed-rank test).
                        Also the mean of the last three images, the seasonal climatology (per-pixel
                        mean of the fold's training targets within +-30 days of year) and a damped
                        persistence, clim + phi (last - clim), with clim the per-pixel mean of the
                        training targets and phi the least-squares slope of the anomaly of a scene
                        on the anomaly of the previous one over the training targets.
* stable pixels      -- class accuracy on the pixels whose class does not change, and the
                        balanced accuracy (mean of the changed- and stable-pixel accuracies).

Reads artifacts/models/seeds/<design>/seed*/predictions_fold*.npz and writes
results/seeds/change_skill.json.

Usage:  python tools/change_skill.py [design ...]
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from wren import config as C  # noqa: E402
from wren.evaluation import walk_forward_folds  # noqa: E402
sys.path.insert(0, os.path.join(REPO, "tools"))
from aggregate_seeds import hac_test  # noqa: E402

SRC = os.environ.get("WREN_SEEDS_SRC", os.path.join(REPO, "artifacts", "models", "seeds"))
OUT = os.path.join(os.environ.get("WREN_SEEDS_DST", os.path.join(REPO, "results", "seeds")), "change_skill.json")
T = list(C.WATER_STRESS_THRESHOLDS)
SKIP = {"y", "w", "last", "dates", "aux", "aux_names", "gap_days"}
CACHE = {"cv": "ndmi_csolnok_l2a.npz", "cv_sz24": "ndmi_sz24.npz"}     # image cache of each main design
SEQ = 3                                                                  # input images per sample
SCORES = ("mae", "mae_changed", "acc_changed", "change_precision", "change_recall", "change_f1",
          "acc_stable", "balanced_acc")


def cls(a):
    return np.digitize(a, T)


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def prf(pred, obs):
    tp = np.sum(pred & obs); fp = np.sum(pred & ~obs); fn = np.sum(~pred & obs)
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f = 2 * p * r / (p + r) if np.isfinite(p) and np.isfinite(r) and p + r else 0.0
    return p, r, f


def design_skill(design):
    seeds = sorted(glob.glob(os.path.join(SRC, design, "seed*")))
    seeds = [s for s in seeds if glob.glob(os.path.join(s, "predictions_fold*.npz"))]
    if not seeds:
        return None
    n_folds = len(glob.glob(os.path.join(seeds[0], "predictions_fold*.npz")))
    # pooled pixel arrays over folds
    acc = {}
    first = np.load(os.path.join(seeds[0], "predictions_fold1.npz"))
    models = [k for k in first.files if k not in SKIP and not k.startswith("mae_")]
    REFS = ("linear_extrapolation", "mean_last_three", "seasonal_climatology", "damped_persistence")
    pool = {"y": [], "last": [], "sid": [], "sig": [], "sig_sd": [], **{r: [] for r in REFS}}
    cache = None
    if design in CACHE:
        cz = np.load(os.path.join(REPO, "data", "ndmi", CACHE[design]))
        cdates = np.array(["%04d-%02d-%02d" % tuple(d) for d in cz["dates"]])
        cache = (cz["ndmi"].astype("float32"), cz["valid_mask"].astype(bool), cdates)
    n_samp = 0
    fc = {m: [] for m in models}          # per model: (n_seeds, n_pixels) per fold
    for f in range(1, n_folds + 1):
        zs = [np.load(os.path.join(s, f"predictions_fold{f}.npz")) for s in seeds]
        w = zs[0]["w"].astype(bool)
        if w.ndim == 4:
            w = w[..., 0]
        pool["y"].append(zs[0]["y"].astype("float32")[w])
        pool["last"].append(zs[0]["last"].astype("float32")[w])
        pool["sid"].append((n_samp + np.arange(len(w)))[:, None, None].repeat(w.shape[1], 1).repeat(w.shape[2], 2)[w])
        n_samp += len(w)
        if cache is not None:
            img, vm, cdates = cache
            dts = [str(d)[:10] for d in zs[0]["dates"]]
            pos = [int(np.where(cdates == d)[0][0]) for d in dts]
            lst = zs[0]["last"].astype("float32")
            fill = lambda a: np.where(np.isfinite(a), a, lst)
            prev = fill(np.stack([img[k - 2] for k in pos]))
            pool["linear_extrapolation"].append(np.clip(2 * lst - prev, -1, 1)[w])
            with np.errstate(all="ignore"):
                pool["mean_last_three"].append(fill(np.nanmean(np.stack([img[k - 3:k] for k in pos]), axis=1))[w])
            # training targets of the fold: items S .. b-1 of the walk-forward split
            fr = walk_forward_folds(len(cdates), n_folds=n_folds, initial_frac=0.5, val_items=24)[f - 1]
            assert fr["test"][0] + SEQ <= min(pos) and max(pos) < fr["test"][1], "fold does not match the cache"
            tri = np.arange(SEQ, fr["train"][1])
            with np.errstate(all="ignore"):
                clim = np.nan_to_num(np.nanmean(img[tri], axis=0))
                doy = np.array([dt.date.fromisoformat(d).timetuple().tm_yday for d in cdates])
                seas = []
                for k in pos:
                    dd = np.abs(doy[tri] - doy[k]); dd = np.minimum(dd, 365 - dd)
                    sel = tri[dd <= 30]
                    seas.append(np.where(np.isfinite(s := np.nanmean(img[sel], axis=0)), s, clim) if len(sel) else clim)
            pool["seasonal_climatology"].append(np.stack(seas)[w])
            a1 = img[tri] - clim; a0 = img[tri - 1] - clim
            ok = np.isfinite(a1) & np.isfinite(a0) & vm[tri] & vm[tri - 1]
            phi = float(np.sum(a1[ok] * a0[ok]) / np.sum(a0[ok] ** 2))
            pool.setdefault("phi", []).append(phi)
            pool["damped_persistence"].append((clim + phi * (lst - clim))[w])
            # spread of the one-step change before the first test target of the fold
            k0 = min(pos)
            ch = np.concatenate([(img[k] - img[k - 1])[vm[k] & vm[k - 1]] for k in range(1, k0)])
            ch = ch[np.isfinite(ch)]
            pool["sig"].append(np.full(w.sum(), 1.4826 * np.median(np.abs(ch - np.median(ch))), "float32"))
            pool["sig_sd"].append(np.full(w.sum(), ch.std(), "float32"))
        for m in models:
            fc[m].append(np.stack([z[m].astype("float32")[w] for z in zs]))
    y = np.concatenate(pool["y"]); last = np.concatenate(pool["last"]); sid = np.concatenate(pool["sid"])
    cy, cl = cls(y), cls(last)
    changed = cy != cl
    res = {"n_seeds": len(seeds), "pixels": int(y.size), "changed_share": r4(changed.mean()),
           "persistence": {"mae_changed": r4(np.abs(last - y)[changed].mean()),
                           "acc_changed": 0.0, "change_recall": 0.0, "acc_stable": 1.0, "balanced_acc": 0.5,
                           "brier_drought": r4(np.mean(((cl == 0).astype(float) - (cy == 0)) ** 2))},
           "models": {}}
    obs_drought = (cy == 0).astype(float)

    def per_sample(sq):
        return np.bincount(sid, weights=sq) / np.bincount(sid)

    ref_brier = {}
    if cache is not None:
        from scipy.special import ndtr
        from scipy.stats import wilcoxon
        for ref in REFS:
            fcst = np.concatenate(pool[ref])
            c = cls(fcst); pc = c != cl
            p, r, f1 = prf(pc, changed)
            res[ref] = dict(zip(SCORES, map(r4, [np.abs(fcst - y).mean(), np.abs(fcst - y)[changed].mean(),
                                                 (c == cy)[changed].mean(), p, r, f1, (c == cy)[~changed].mean(),
                                                 ((c == cy)[changed].mean() + (c == cy)[~changed].mean()) / 2])))
            res[ref]["mae_5dp"] = round(float(np.abs(fcst - y).mean()), 5)
            res[ref]["mae_fold_mean"] = round(float(np.mean([np.abs(a - b).mean() for a, b in zip(pool[ref], pool["y"])])), 5)
            res[ref]["brier_drought"] = r4(np.mean(((c == 0).astype(float) - obs_drought) ** 2))
        res["damped_persistence"]["phi_by_fold"] = [r4(v) for v in pool["phi"]]
        for tag, key in (("robust", "sig"), ("sd", "sig_sd")):
            sig = np.concatenate(pool[key])
            prob = ndtr(-last / sig)                  # P(next value < 0), t1 = 0
            sq = (prob - obs_drought) ** 2
            ref_brier[tag] = per_sample(sq)
            res[f"smoothed_persistence_{tag}"] = {"sigma_by_fold": [r4(s[0]) for s in pool[key]],
                                                  "brier_drought": r4(sq.mean())}
    for m in models:
        F = np.concatenate(fc[m], axis=1)           # seeds x pixels
        ens = F.mean(axis=0)
        out = {}
        for tag, pred in (("single_seed_mean", None), ("ensemble", ens)):
            if pred is None:                         # average of the per-seed scores
                sc = []
                for s in range(len(F)):
                    c = cls(F[s]); pc = c != cl
                    p, r, f1 = prf(pc, changed)
                    sc.append([np.abs(F[s] - y).mean(), np.abs(F[s] - y)[changed].mean(),
                               (c == cy)[changed].mean(), p, r, f1, (c == cy)[~changed].mean(),
                               ((c == cy)[changed].mean() + (c == cy)[~changed].mean()) / 2])
                sc = np.nanmean(np.array(sc, dtype=float), axis=0)
            else:
                c = cls(pred); pc = c != cl
                p, r, f1 = prf(pc, changed)
                sc = [np.abs(pred - y).mean(), np.abs(pred - y)[changed].mean(), (c == cy)[changed].mean(), p, r, f1,
                      (c == cy)[~changed].mean(), ((c == cy)[changed].mean() + (c == cy)[~changed].mean()) / 2]
            out[tag] = dict(zip(SCORES, map(r4, sc)))
        prob = (cls(F) == 0).mean(axis=0)            # drought probability from the seeds
        out["brier_drought_ensemble"] = r4(np.mean((prob - obs_drought) ** 2))
        out["share_prob_0_or_1"] = r4(np.mean((prob == 0) | (prob == 1)))
        if ref_brier:
            bs = per_sample((prob - obs_drought) ** 2)
            out["wilcoxon_vs_smoothed_persistence"] = {
                tag: {"median_diff": r4(np.median(bs - rb)), "p": r4(wilcoxon(bs, rb).pvalue)}
                for tag, rb in ref_brier.items()}
            # samples are in date order, so the Newey-West test applies (main test in the paper)
            out["hac_vs_smoothed_persistence"] = {
                tag: {"mean_diff": round(float(np.mean(bs - rb)), 5), "p": hac_test(bs - rb)[0]}
                for tag, rb in ref_brier.items()}
        out["brier_drought_single_seed"] = r4(np.mean([np.mean(((cls(F[s]) == 0) - obs_drought) ** 2)
                                                       for s in range(len(F))]))
        spread = F.std(axis=0); err = np.abs(ens - y)
        out["spread_error_corr"] = r4(np.corrcoef(spread, err)[0, 1]) if len(F) > 1 else None
        # reliability: observed drought frequency in bins of forecast probability
        bins = np.linspace(0, 1, len(F) + 2)
        idx = np.clip(np.digitize(prob, bins) - 1, 0, len(bins) - 2)
        out["reliability"] = [{"p": r4(prob[idx == b].mean()), "observed": r4(obs_drought[idx == b].mean()),
                               "n": int((idx == b).sum())} for b in range(len(bins) - 1) if (idx == b).any()]
        res["models"][m] = out
    return res


def main():
    designs = sys.argv[1:] or sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)))
    allres = {}
    for d in designs:
        r = design_skill(d)
        if r is None:
            continue
        allres[d] = r
        print(f"\n== {d}: {r['n_seeds']} seeds, {r['changed_share']:.1%} of pixels change class "
              f"(persistence MAE there {r['persistence']['mae_changed']})")
        for m, o in r["models"].items():
            e = o["ensemble"]
            print(f"  {m:20s} ens MAE {e['mae']}  changed: acc {e['acc_changed']} F1 {e['change_f1']}  "
                  f"Brier {o['brier_drought_ensemble']} (single {o['brier_drought_single_seed']}, "
                  f"persistence {r['persistence']['brier_drought']})")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(allres, open(OUT, "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
