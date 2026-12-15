"""Combine the seed runs of scripts/run_seeds.sh into the numbers reported in the paper.

For every design (folder under artifacts/models/seeds/) it writes to results/seeds/<design>/:

* summary.csv   -- per model: MAE/PSNR/SSIM mean over seeds and folds, the standard
                   deviation over folds (of the seed means) and over seeds (of the fold
                   means), the mean within-fold seed SD, and the share of seeds in which
                   the model beats persistence (mean MAE over folds).
* ensemble.csv  -- the same metrics for the mean of the 5 seeds' forecasts (seed ensemble).
* paired.json   -- Wilcoxon signed-rank test of each model (seed-mean per-sample MAE)
                   against persistence, overall and by revisit gap.
* seed<k>/cv_results.json and seed<k>/samples.npz -- full training histories and
                   per-sample errors of each seed (small); full forecasts stay in artifacts/.

Usage:  python tools/aggregate_seeds.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import sys

import numpy as np
from scipy.stats import wilcoxon, t as t_dist


def hac_test(d, lags=None):
    """Mean of the paired differences d (in date order) with a Newey-West standard error,
    which allows for autocorrelation between consecutive samples. Returns (p, lag-1 autocorrelation).
    lags: Bartlett window; default floor(4 (n/100)^(2/9)). Forecasts h steps ahead share up to
    h - 1 changes, so the horizon benchmark passes lags = max(default, 2h)."""
    d = np.asarray(d, float); n = len(d); e = d - d.mean()
    L = int(np.floor(4 * (n / 100) ** (2 / 9)))
    if lags is not None:
        L = max(L, int(lags))
    v = e @ e / n
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    tstat = d.mean() / np.sqrt(v / n)
    return float(f"{2 * t_dist.sf(abs(tstat), n - 1):.3g}"), r4(np.corrcoef(e[1:], e[:-1])[0, 1])

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from wren import evaluation as ev  # noqa: E402

SRC = os.environ.get("WREN_SEEDS_SRC", os.path.join(REPO, "artifacts", "models", "seeds"))
DST = os.environ.get("WREN_SEEDS_DST", os.path.join(REPO, "results", "seeds"))
METRICS = ("mae", "psnr", "ssim")
FULL = ("cv", "cv_sz24")          # designs whose seed-1 forecasts are kept in the repository
TH = (0.0, 0.2)                    # stress thresholds (wren.config.WATER_STRESS_THRESHOLDS)


def kappa3(a, b):
    """Cohen's kappa of two 3-class label vectors."""
    n = len(a)
    if n == 0:
        return np.nan
    po = np.mean(a == b)
    pe = sum(np.mean(a == k) * np.mean(b == k) for k in range(3))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def stress_agree(y, f, w):
    """Overall accuracy and kappa of the stress classes with all in-field pixels of a fold pooled,
    and the mean absolute error of the drought fraction per sample (as tools/extended_analysis.py)."""
    a, b = np.digitize(y[w], TH), np.digitize(f[w], TH)
    fe = np.mean([abs(np.mean(np.digitize(f[i][w[i]], TH) == 0) - np.mean(np.digitize(y[i][w[i]], TH) == 0))
                  for i in range(len(y))])
    return np.array([np.mean(a == b), kappa3(a, b), fe])


GAP_BINS = {"le5": (0, 5), "6to10": (6, 10), "gt10": (11, 9999)}


def r4(x):
    return round(float(x), 4)


def aggregate(design):
    seeds = sorted(glob.glob(os.path.join(SRC, design, "seed*", "cv_results.json")))
    if not seeds:
        return None
    runs = [json.load(open(s)) for s in seeds]
    n_folds = len(runs[0]["per_fold"])
    models = list(runs[0]["per_fold"][0]["metrics"].keys())
    out_dir = os.path.join(DST, design)
    os.makedirs(out_dir, exist_ok=True)

    # (seed, fold) metric arrays
    rows = []
    for m in models:
        row = {"model": m}
        for q in METRICS:
            a = np.array([[r["per_fold"][f]["metrics"][m][q] for f in range(n_folds)] for r in runs])
            row[f"{q}_mean"] = r4(a.mean())
            row[f"{q}_sd_folds"] = r4(a.mean(axis=0).std())
            row[f"{q}_sd_seeds"] = r4(a.mean(axis=1).std())
            row[f"{q}_sd_within_fold"] = r4(a.std(axis=0).mean())
        mae = np.array([[r["per_fold"][f]["metrics"][m]["mae"] for f in range(n_folds)] for r in runs])
        per = np.array([[r["per_fold"][f]["metrics"]["persistence"]["mae"] for f in range(n_folds)] for r in runs])
        row["share_seeds_beating_persistence"] = r4(np.mean(mae.mean(axis=1) < per.mean(axis=1)))
        row["share_runs_beating_persistence"] = r4(np.mean(mae < per))
        row["n_seeds"] = len(runs)
        rows.append(row)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ordering of pairs of models over seeds (share of seeds where a < b in mean MAE)
    learned = [m for m in models if m not in ("persistence", "climatology")]
    order = {}
    for i, a in enumerate(learned):
        for b in learned[i + 1:]:
            ma = np.array([np.mean([r["per_fold"][f]["metrics"][a]["mae"] for f in range(n_folds)]) for r in runs])
            mb = np.array([np.mean([r["per_fold"][f]["metrics"][b]["mae"] for f in range(n_folds)]) for r in runs])
            order[f"{a}<{b}"] = r4(np.mean(ma < mb))

    # per-sample errors, seed ensemble and paired tests (needs the forecasts in artifacts/)
    ens_rows, paired = {}, {}
    samp = {m: [] for m in learned}; pers = []; gaps = []
    ens_fold = {m: [] for m in learned}
    ens_samp = {m: [] for m in learned}
    flat = {m: [] for m in learned}                         # (seed, fold) of near-uniform forecasts
    kap = {m: [] for m in learned}; kap_p = []             # per fold: kappa per seed / persistence
    brier = {m: [] for m in learned}; brier_p = []          # per sample: drought Brier score
    for f in range(n_folds):
        zs = [np.load(os.path.join(os.path.dirname(s), f"predictions_fold{f + 1}.npz")) for s in seeds]
        y = zs[0]["y"].astype("float32")[..., None]; wm = zs[0]["w"]
        pers.append(zs[0]["mae_persistence"]); gaps.append(zs[0]["gap_days"])
        y2 = y[..., 0]; w2 = wm[..., 0] if wm.ndim == 4 else wm
        last = zs[0]["last"].astype("float32")
        kap_p.append(stress_agree(y2, last, w2))
        od = [(np.digitize(y2[i][w2[i]], TH) == 0).astype(float) for i in range(len(y2))]
        brier_p.append([np.mean(((np.digitize(last[i][w2[i]], TH) == 0) - od[i]) ** 2) for i in range(len(y2))])
        for m in learned:
            samp[m].append(np.mean([z[f"mae_{m}"] for z in zs], axis=0))
            ens = np.mean([z[m].astype("float32") for z in zs], axis=0)[..., None]
            ens_fold[m].append(ev.masked_metrics(y, ens, wm))
            kap[m].append([stress_agree(y2, z[m].astype("float32"), w2) for z in zs])
            obs_sd = np.mean([y2[i][w2[i]].std() for i in range(len(y2))])
            for si, z in enumerate(zs):                     # in-field spread below a third of the observed
                fz = z[m].astype("float32")
                if np.mean([fz[i][w2[i]].std() for i in range(len(fz))]) < obs_sd / 3:
                    flat[m].append([si + 1, f + 1])
            prob = np.mean([np.digitize(z[m].astype("float32"), TH) == 0 for z in zs], axis=0)
            brier[m].append([np.mean((prob[i][w2[i]] - od[i]) ** 2) for i in range(len(y2))])
            ens_samp[m].append(ev.per_sample_mae(y, ens, wm[..., 0] if wm.ndim == 4 else wm))
    for m in learned:
        ens_rows[m] = {q: r4(np.mean([e[q] for e in ens_fold[m]])) for q in METRICS}
        ens_rows[m].update({f"{q}_sd_folds": r4(np.std([e[q] for e in ens_fold[m]])) for q in METRICS})
    with open(os.path.join(out_dir, "ensemble.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "MAE", "PSNR", "SSIM", "MAE_sd_folds"])
        for m, e in ens_rows.items():
            w.writerow([m, e["mae"], e["psnr"], e["ssim"], e["mae_sd_folds"]])
    P = np.concatenate(pers); G = np.concatenate(gaps)
    for m in learned:
        S = np.concatenate(samp[m])
        res = {"all": {"n": int(len(S)), "model": r4(S.mean()), "persistence": r4(P.mean()),
                       "p": float(f"{wilcoxon(S, P).pvalue:.3g}"), "share_better": r4(np.mean(S < P)),
                       "p_hac": hac_test(S - P)[0], "lag1_autocorr_diff": hac_test(S - P)[1]}}
        for k, (lo, hi) in GAP_BINS.items():
            s = (G >= lo) & (G <= hi)
            res[k] = {"n": int(s.sum()), "model": r4(S[s].mean()), "persistence": r4(P[s].mean()),
                      "p": float(f"{wilcoxon(S[s], P[s]).pvalue:.3g}") if s.sum() > 5 else None}
        E = np.concatenate(ens_samp[m])
        res["ensemble_all"] = {"n": int(len(E)), "model": r4(E.mean()), "persistence": r4(P.mean()),
                               "p": float(f"{wilcoxon(E, P).pvalue:.3g}"), "share_better": r4(np.mean(E < P)),
                               "p_hac": hac_test(E - P)[0], "lag1_autocorr_diff": hac_test(E - P)[1]}
        K = np.array(kap[m]); KP = np.array(kap_p)               # folds x seeds x 3, folds x 3
        for j, q in enumerate(("stress_accuracy", "stress_kappa", "drought_fraction_error")):
            res[q] = {"mean": r4(K[..., j].mean()), "sd_folds": r4(K[..., j].mean(axis=1).std()),
                      "sd_seeds": r4(K[..., j].mean(axis=0).std()), "persistence": r4(KP[:, j].mean()),
                      "persistence_sd_folds": r4(KP[:, j].std())}
        Bm = np.concatenate(brier[m]); Bp = np.concatenate(brier_p)
        res["drought_brier_ensemble"] = {"model": r4(Bm.mean()), "persistence": r4(Bp.mean()),
                                         "p": float(f"{wilcoxon(Bm, Bp).pvalue:.3g}"), "share_better": r4(np.mean(Bm < Bp))}
        paired[m] = res

    # failed runs: best epoch <= 2 and MAE above the mean of that model + 2 SD over all runs
    failures = {}
    for m in learned:
        mae = np.array([[r["per_fold"][f]["metrics"][m]["mae"] for f in range(n_folds)] for r in runs])
        be = np.array([[r["per_fold"][f]["training"][m]["best_epoch"] for f in range(n_folds)] for r in runs])
        failures[m] = {"runs": int(mae.size), "best_epoch_le_2": int((be <= 2).sum()),
                       "near_uniform_runs": flat[m],
                       "kept_persistence_start": int(sum(r["per_fold"][f]["training"][m].get("kept_init", False)
                                                         for r in runs for f in range(n_folds)))}
    json.dump({"order_share": order, "paired_vs_persistence": paired, "training": failures,
               "seeds": [os.path.basename(os.path.dirname(s)) for s in seeds]},
              open(os.path.join(out_dir, "paired.json"), "w"), indent=2)

    # representative forecasts of the main designs (example figures): for each model and
    # fold, the forecasts of the seed whose MAE is the median of the five seeds
    if design in FULL:
        for f in range(n_folds):
            zs = [np.load(os.path.join(os.path.dirname(s), f"predictions_fold{f + 1}.npz")) for s in seeds]
            rep = {k: zs[0][k] for k in ("y", "w", "last", "dates", "gap_days", "mae_persistence")}
            for m in learned:
                maes = [r["per_fold"][f]["metrics"][m]["mae"] for r in runs]
                k = int(np.argsort(maes)[len(maes) // 2])
                rep[m] = zs[k][m]; rep[f"mae_{m}"] = zs[k][f"mae_{m}"]
                rep[f"seed_{m}"] = np.array(os.path.basename(os.path.dirname(seeds[k])))
            np.savez_compressed(os.path.join(out_dir, f"median_run_fold{f + 1}.npz"), **rep)
    # small per-seed files for the repository
    for s in seeds:
        sd = os.path.join(out_dir, os.path.basename(os.path.dirname(s)))
        os.makedirs(sd, exist_ok=True)
        shutil.copy(s, os.path.join(sd, "cv_results.json"))
        keep = {}
        for f in range(n_folds):
            z = np.load(os.path.join(os.path.dirname(s), f"predictions_fold{f + 1}.npz"))
            for k in z.files:
                if k.startswith("mae_") or k in ("dates", "gap_days"):
                    keep[f"fold{f + 1}_{k}"] = z[k]
        np.savez_compressed(os.path.join(sd, "samples.npz"), **keep)
    return rows


def main():
    os.makedirs(DST, exist_ok=True)
    for design in sorted(os.listdir(SRC)):
        rows = aggregate(design)
        if rows:
            print(f"\n== {design} ({rows[0]['n_seeds']} seeds)")
            for r in rows:
                print(f"  {r['model']:20s} MAE {r['mae_mean']:.4f} (folds {r['mae_sd_folds']:.4f}, seeds {r['mae_sd_seeds']:.4f})"
                      f"  SSIM {r['ssim_mean']:.3f}  beats persistence in {r['share_seeds_beating_persistence']:.0%} of seeds")


if __name__ == "__main__":
    main()
