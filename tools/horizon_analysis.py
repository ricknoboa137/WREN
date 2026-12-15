"""Skill against forecast horizon and lead time for every model, on both fields.

Inputs
  results/pixel/<design>/samples.npz            decomposed forecaster (tools/pixel_model.py)
  artifacts/models/seeds/v2_<design>[_convlstm]/seed*/predictions_fold*.npz
                                                deep models with the v2 weather inputs
                                                (scripts/run_horizons.sh); read only when the
                                                cache below is missing
Outputs (results/horizons/)
  deep_samples_<field>_h<h>.npz   per-sample MAE and drought Brier score of each deep model's
                                  5-seed ensemble and of its single runs (seed mean), so the
                                  figures can be redrawn without the forecasts
  summary.json                    per field and horizon: MAE (mean over folds), skill
                                  1 - MAE/MAE_persistence, folds beating persistence, paired
                                  test against persistence (Newey-West HAC t-test on the
                                  per-sample differences, in date order), drought Brier scores
                                  against smoothed persistence (Wilcoxon), and skill by lead time
  horizon_table.csv               the MAE / skill table of the paper
and the figure fig_skill_horizon.pdf in the paper's figures/ folder.

Smoothed persistence at horizon h: P(NDMI < 0) = Phi(-last / sigma_h), with sigma_h the robust
SD (1.4826 x MAD) of the in-field h-step change over all scene pairs whose later image precedes
the first test target of the fold.

Usage (CPU):  CUDA_VISIBLE_DEVICES=-1 $E/python.exe tools/horizon_analysis.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import norm, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from aggregate_seeds import hac_test  # noqa: E402
from pixel_model import FIELDS, SEQ, load  # noqa: E402
from wren.evaluation import walk_forward_folds  # noqa: E402

HORIZONS = (1, 2, 3, 4, 6)
DEEP = ("unet_lstm_v2", "unet_lstm_res", "image_transformer", "convlstm")
TREE = ("shift", "decomposed", "pixel", "shift_wx", "decomposed_wx")
LEAD_BINS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 9999)]
OUT = os.path.join(ROOT, "results", "horizons")
ART = os.path.join(ROOT, "artifacts", "models", "seeds")
LABEL = {"unet_lstm_v2": "U-Net-LSTM", "unet_lstm_res": "Residual U-Net-LSTM",
         "image_transformer": "Transformer", "convlstm": "ConvLSTM", "shift": "Field shift",
         "decomposed": "Decomposed", "pixel": "Pixel change", "shift_wx": "Field shift + coming weather",
         "decomposed_wx": "Decomposed + coming weather"}


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def design(field, h):
    return FIELDS[field][2] + ("" if h == 1 else f"_h{h}")


def deep_samples(field, h):
    """Per-sample MAE and drought Brier of each deep model (ensemble and single-run mean), cached."""
    path = os.path.join(OUT, f"deep_samples_{field}_h{h}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    d = "v2_" + design(field, h)
    keep = {}
    for m in DEEP:
        dd = d if (h == 1 or m != "convlstm") else d + "_convlstm"
        seeds = sorted(glob.glob(os.path.join(ART, dd, "seed*")))
        for f in range(4):
            zs = [np.load(os.path.join(s, f"predictions_fold{f + 1}.npz")) for s in seeds]
            y = zs[0]["y"].astype("float32"); w = zs[0]["w"]
            y = y[..., 0] if y.ndim == 4 else y
            w = w[..., 0] if w.ndim == 4 else w
            F = np.stack([z[m].astype("float32") for z in zs])
            F = F[..., 0] if F.ndim == 5 else F
            od = (y < 0).astype("float32")
            ens = F.mean(0)
            prob = (F < 0).mean(0)
            n = len(y)
            keep[f"fold{f + 1}_dates"] = zs[0]["dates"]
            keep[f"fold{f + 1}_mae_{m}_ens"] = np.array([np.abs(ens[i] - y[i])[w[i]].mean() for i in range(n)])
            keep[f"fold{f + 1}_mae_{m}_single"] = np.array(
                [np.mean([np.abs(F[s, i] - y[i])[w[i]].mean() for s in range(len(F))]) for i in range(n)])
            keep[f"fold{f + 1}_brier_{m}_ens"] = np.array([np.mean((prob[i] - od[i])[w[i]] ** 2) for i in range(n)])
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(path, **keep)
    return keep


def smoothed_sigma(ndmi, fp, first_target, h):
    ch = np.concatenate([ndmi[j + h][fp] - ndmi[j][fp] for j in range(first_target - h)])
    return float(1.4826 * np.median(np.abs(ch - np.median(ch))))


def analyse(field, h, ndmi, fp, folds):
    z = np.load(os.path.join(ROOT, "results", "pixel", design(field, h), "samples.npz"))
    deep = deep_samples(field, h)
    pers_f, mae_f, br = [], {}, {"persistence": [], "smoothed_persistence": [], "decomposed": []}
    mae_s = {k: [] for k in ("persistence",) + TREE + tuple(f"{m}_ens" for m in DEEP) + tuple(f"{m}_single" for m in DEEP)}
    for m in DEEP:
        br[f"{m}_ens"] = []
    gaps = []
    for f, fr in enumerate(folds):
        F = f"fold{f + 1}_"
        assert list(z[F + "dates"]) == [str(x) for x in deep[F + "dates"]], (field, h, f)
        y, last = z[F + "y"].astype("float32"), z[F + "last"].astype("float32")
        gaps.append(z[F + "gap_days"])
        mae_s["persistence"].append(z[F + "mae_persistence"])
        for k in TREE:
            mae_s[k].append(z[F + f"mae_{k}"])
        for m in DEEP:
            for t in ("ens", "single"):
                mae_s[f"{m}_{t}"].append(deep[F + f"mae_{m}_{t}"])
            br[f"{m}_ens"].append(deep[F + f"brier_{m}_ens"])
        od = (y < 0).astype("float32")
        sig = smoothed_sigma(ndmi, fp, fr["test"][0] + SEQ - 1 + h, h)
        br["persistence"].append((((last < 0) - od) ** 2).mean(1))
        br["smoothed_persistence"].append(((norm.cdf(-last / sig) - od) ** 2).mean(1))
        br["decomposed"].append(((z[F + "stress_prob"][..., 0].astype("float32") - od) ** 2).mean(1))
    fold_mean = {k: [float(np.mean(v)) for v in vals] for k, vals in mae_s.items()}
    P = np.concatenate(mae_s["persistence"]); G = np.concatenate(gaps)
    res = {"n_samples": int(len(P)), "models": {}}
    p_mae = float(np.mean(fold_mean["persistence"]))
    for k, fm in fold_mean.items():
        S = np.concatenate(mae_s[k]); mae = float(np.mean(fm))
        e = {"mae": r4(mae), "mae_sd_folds": r4(np.std(fm)), "skill": r4(1 - mae / p_mae)}
        if k != "persistence":
            e["folds_better"] = int(sum(a < b for a, b in zip(fm, fold_mean["persistence"])))
            p, ac = hac_test(S - P)
            e.update({"p_hac": p, "lag1_autocorr_diff": ac, "share_samples_better": r4(np.mean(S < P))})
            e["skill_by_lead"] = {f"{lo}-{hi}" if hi < 9999 else f">{lo - 1}":
                                  {"n": int(((G >= lo) & (G <= hi)).sum()),
                                   "skill": r4(1 - S[(G >= lo) & (G <= hi)].mean() / P[(G >= lo) & (G <= hi)].mean())
                                   if ((G >= lo) & (G <= hi)).sum() else None}
                                  for lo, hi in LEAD_BINS}
        res["models"][k] = e
    B = {k: np.concatenate(v) for k, v in br.items()}
    res["drought_brier"] = {k: {"mean": r4(v.mean()),
                                **({} if k == "smoothed_persistence" else
                                   {"p_vs_smoothed": float(f"{wilcoxon(v, B['smoothed_persistence']).pvalue:.3g}"),
                                    "share_better_than_smoothed": r4(np.mean(v < B["smoothed_persistence"]))})}
                            for k, v in B.items()}
    res["gap_days_mean"] = r4(G.mean())
    return res


def figure(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paper = os.environ.get("WREN_PAPER_DIR", os.path.join(os.path.dirname(ROOT), "WREN-Journal"))
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})
    style = {"decomposed": ("#1b7837", "-", "o"), "pixel": ("#5aae61", "--", "s"),
             "decomposed_wx": ("#1b7837", ":", "o"),
             "unet_lstm_res_ens": ("#2166ac", "-", "^"), "unet_lstm_v2_ens": ("#67a9cf", "--", "v"),
             "image_transformer_ens": ("#b2182b", "--", "d"), "convlstm_ens": ("#ef8a62", "--", "x")}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for col, field in enumerate(("A", "B")):
        a = axes[0, col]
        for k, (c, ls, mk) in style.items():
            sk = [summary[field][str(h)]["models"][k]["skill"] for h in HORIZONS]
            a.plot(HORIZONS, sk, color=c, ls=ls, marker=mk, ms=5, lw=1.4,
                   label=LABEL[k.replace("_ens", "")] + (" (ensemble)" if k.endswith("_ens") else ""))
        a.set_title(f"Field {field}")
        a.set_ylim(-1.2, 0.5)
        b = axes[1, col]
        for k, (c, ls, mk) in style.items():
            if k not in summary[field]["1"]["drought_brier"]:
                continue
            bs = [1 - summary[field][str(h)]["drought_brier"][k]["mean"]
                  / summary[field][str(h)]["drought_brier"]["smoothed_persistence"]["mean"] for h in HORIZONS]
            b.plot(HORIZONS, bs, color=c, ls=ls, marker=mk, ms=5, lw=1.4)
        b.set_ylim(-1.0, 0.5)
        b.set_xlabel("Forecast horizon (images ahead)")
        for x in (a, b):
            x.axhline(0, color="k", lw=0.8)
            x.set_xticks(HORIZONS)
            x.grid(alpha=0.3)
    axes[0, 0].set_ylabel("MAE skill vs. persistence")
    axes[1, 0].set_ylabel("Drought Brier skill vs.\nsmoothed persistence")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=8.5, frameon=False)
    path = os.path.join(paper, "figures", "fig_skill_horizon.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for field in ("A", "B"):
        ndmi, fp, dates, _ = load(field)
        folds = walk_forward_folds(len(dates), 4, initial_frac=0.5, val_items=24)
        summary[field] = {}
        for h in HORIZONS:
            summary[field][str(h)] = analyse(field, h, ndmi, fp, folds)
            m = summary[field][str(h)]["models"]
            print(f"{field} h{h}: " + "  ".join(f"{k} {v['mae']} ({v['skill']:+.2f}, p {v.get('p_hac', '-')})"
                                               for k, v in m.items() if not k.endswith("_single")), flush=True)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    keys = ["persistence", "decomposed", "pixel", "shift"] + [f"{m}_ens" for m in DEEP] + ["decomposed_wx"]
    with open(os.path.join(OUT, "horizon_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "horizon"] + [f"{k}_{q}" for k in keys for q in ("mae", "skill", "p_hac", "folds_better")])
        for field in summary:
            for h in summary[field]:
                m = summary[field][h]["models"]
                w.writerow([field, h] + [m[k].get(q) for k in keys for q in ("mae", "skill", "p_hac", "folds_better")])
    figure(summary)


if __name__ == "__main__":
    main()
