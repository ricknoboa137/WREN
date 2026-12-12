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
                        of the ensembles are compared with it by a Wilcoxon signed-rank test.

Reads artifacts/models/seeds/<design>/seed*/predictions_fold*.npz and writes
results/seeds/change_skill.json.

Usage:  python tools/change_skill.py [design ...]
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from wren import config as C  # noqa: E402

SRC = os.environ.get("WREN_SEEDS_SRC", os.path.join(REPO, "artifacts", "models", "seeds"))
OUT = os.path.join(os.environ.get("WREN_SEEDS_DST", os.path.join(REPO, "results", "seeds")), "change_skill.json")
T = list(C.WATER_STRESS_THRESHOLDS)
SKIP = {"y", "w", "last", "dates", "aux", "aux_names", "gap_days"}
CACHE = {"cv": "ndmi_266.npz", "cv_sz24": "ndmi_sz24.npz"}     # image cache of each main design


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
    pool = {"y": [], "last": [], "prev": [], "sid": [], "sig": [], "sig_sd": []}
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
            prev = np.stack([img[k - 2] for k in pos])
            prev = np.where(np.isfinite(prev), prev, lst)
            pool["prev"].append(prev[w])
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
                           "acc_changed": 0.0, "change_recall": 0.0,
                           "brier_drought": r4(np.mean(((cl == 0).astype(float) - (cy == 0)) ** 2))},
           "models": {}}
    obs_drought = (cy == 0).astype(float)

    def per_sample(sq):
        return np.bincount(sid, weights=sq) / np.bincount(sid)

    ref_brier = {}
    if cache is not None:
        from scipy.special import ndtr
        from scipy.stats import wilcoxon
        lin = np.clip(2 * last - np.concatenate(pool["prev"]), -1, 1)
        c = cls(lin); pc = c != cl
        p, r, f1 = prf(pc, changed)
        res["linear_extrapolation"] = dict(zip(("mae", "mae_changed", "acc_changed", "change_precision",
                                                "change_recall", "change_f1"),
                                               map(r4, [np.abs(lin - y).mean(), np.abs(lin - y)[changed].mean(),
                                                        (c == cy)[changed].mean(), p, r, f1])))
        res["linear_extrapolation"]["mae_5dp"] = round(float(np.abs(lin - y).mean()), 5)
        res["linear_extrapolation"]["brier_drought"] = r4(np.mean(((c == 0).astype(float) - obs_drought) ** 2))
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
                               (c == cy)[changed].mean(), p, r, f1])
                sc = np.nanmean(np.array(sc, dtype=float), axis=0)
            else:
                c = cls(pred); pc = c != cl
                p, r, f1 = prf(pc, changed)
                sc = [np.abs(pred - y).mean(), np.abs(pred - y)[changed].mean(), (c == cy)[changed].mean(), p, r, f1]
            out[tag] = dict(zip(("mae", "mae_changed", "acc_changed", "change_precision",
                                 "change_recall", "change_f1"), map(r4, sc)))
        prob = (cls(F) == 0).mean(axis=0)            # drought probability from the seeds
        out["brier_drought_ensemble"] = r4(np.mean((prob - obs_drought) ** 2))
        out["share_prob_0_or_1"] = r4(np.mean((prob == 0) | (prob == 1)))
        if ref_brier:
            bs = per_sample((prob - obs_drought) ** 2)
            out["wilcoxon_vs_smoothed_persistence"] = {
                tag: {"median_diff": r4(np.median(bs - rb)), "p": r4(wilcoxon(bs, rb).pvalue)}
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
