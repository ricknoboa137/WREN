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
                                  tests against persistence and against anomaly persistence
                                  (Newey-West HAC t-test on the per-sample differences, in date
                                  order, with max(default, 2h) lags), Holm-adjusted p-values over
                                  all table entries, drought Brier scores with Newey-West tests
                                  against smoothed persistence and smoothed anomaly persistence,
                                  and skill by lead time
  horizon_table.csv               the MAE / skill table of the paper
  per_fold.csv                    MAE of every model in every fold
  lead_time.csv                   skill against persistence by revisit gap, every model
  settings.csv                    ridge penalty and shrinkage factors chosen on validation
                                  by the decomposed forecaster, per fold
  reliability.json                observed drought frequency by bin of forecast probability
and the figures fig_skill_horizon.pdf and fig_reliability.pdf in the paper's figures/ folder.

Reference forecasts (all fitted on the training targets of the fold only):
  persistence                  the last image.
  anomaly persistence          the last image shifted by the change of the seasonal curve c(.)
                               from the last date to the target date: x_L + c(T) - c(L). c is
                               the two-harmonic fit of the field mean used by the decomposed
                               forecaster (tools/pixel_model.py).
  damped anomaly persistence   the last image shifted so that its field mean becomes
                               c(T) + phi_h (m_L - c(L)); phi_h is the least-squares slope of
                               the field-mean anomaly at the target on that at the last image,
                               over the training samples at horizon h.
Probability references for drought (NDMI < 0):
  smoothed persistence          Phi(-last / sigma_h), sigma_h the robust SD (1.4826 x MAD) of the
                                in-field h-step change over all scene pairs whose later image
                                precedes the first test target of the fold.
  smoothed anomaly persistence  Phi(-a / sigma_a), a the anomaly-persistence forecast and sigma_a
                                the robust SD of its residuals on the validation block, the same
                                recipe as the decomposed forecaster's probability.

Usage (CPU):  CUDA_VISIBLE_DEVICES=-1 $E/python.exe tools/horizon_analysis.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from aggregate_seeds import hac_test  # noqa: E402
from pixel_model import FIELDS, SEQ, harmonic_fit, load, samples  # noqa: E402
from wren.evaluation import walk_forward_folds  # noqa: E402

HORIZONS = (1, 2, 3, 4, 6)
DEEP = ("unet_lstm_v2", "unet_lstm_res", "image_transformer", "convlstm")
TREE = ("shift", "decomposed", "pixel", "shift_wx", "decomposed_wx")
REFS = ("anomaly_persistence", "damped_anomaly")
TABLE = ("anomaly_persistence", "damped_anomaly", "decomposed", "pixel", "unet_lstm_res_ens", "unet_lstm_v2_ens",
         "image_transformer_ens", "convlstm_ens", "decomposed_wx")
LEAD_BINS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 9999)]
OUT = os.path.join(ROOT, "results", "horizons")
ART = os.path.join(ROOT, "artifacts", "models", "seeds")
LABEL = {"unet_lstm_v2": "U-Net-LSTM", "unet_lstm_res": "Residual U-Net-LSTM",
         "image_transformer": "Transformer", "convlstm": "ConvLSTM", "shift": "Field shift",
         "decomposed": "Decomposed", "pixel": "Pixel change", "shift_wx": "Field shift, oracle inputs",
         "decomposed_wx": "Decomposed, oracle inputs", "anomaly_persistence": "Anomaly persistence",
         "damped_anomaly": "Damped anomaly persistence", "smoothed_anomaly": "Smoothed anomaly persistence"}


def lags(h):
    return 2 * h


def holm(ps):
    """Holm-adjusted p-values (same order as ps)."""
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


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


def references(ndmi, fp, dates, fr, h):
    """Anomaly persistence, damped anomaly persistence and the smoothed anomaly probability."""
    doy = lambda k: dates[k].timetuple().tm_yday
    tr, va, te = (samples(*fr[k], h) for k in ("train", "val", "test"))
    tri = sorted({T for _, T in tr})
    c = harmonic_fit([doy(k) for k in tri], np.array([ndmi[k][fp].mean() for k in tri]))
    cv = lambda k: float(c(doy(k))[0])
    xa = np.array([ndmi[L][fp].mean() - cv(L) for L, _ in tr])
    ya = np.array([ndmi[T][fp].mean() - cv(T) for _, T in tr])
    phi = float(xa @ ya / (xa @ xa))

    def fc(pairs):
        last = np.array([ndmi[L][fp] for L, _ in pairs])
        y = np.array([ndmi[T][fp] for _, T in pairs])
        ap = last + np.array([cv(T) - cv(L) for L, T in pairs])[:, None]
        m = last.mean(1)
        da = last + np.array([cv(T) + phi * (ndmi[L][fp].mean() - cv(L)) for L, T in pairs])[:, None] - m[:, None]
        return y, ap, da
    yv, apv, _ = fc(va)
    r = apv - yv
    sig = float(1.4826 * np.median(np.abs(r - np.median(r))))
    y, ap, da = fc(te)
    return {"y": y, "anomaly_persistence": ap, "damped_anomaly": da, "phi": phi, "sigma": sig,
            "prob_anomaly": norm.cdf(-ap / sig)}


def analyse(field, h, ndmi, fp, dates, folds):
    z = np.load(os.path.join(ROOT, "results", "pixel", design(field, h), "samples.npz"))
    deep = deep_samples(field, h)
    br = {"persistence": [], "smoothed_persistence": [], "smoothed_anomaly": [], "decomposed": []}
    mae_s = {k: [] for k in ("persistence",) + REFS + TREE + tuple(f"{m}_ens" for m in DEEP)
             + tuple(f"{m}_single" for m in DEEP)}
    for m in DEEP:
        br[f"{m}_ens"] = []
    gaps, prob_obs, ref_info = [], {"decomposed": [], "smoothed_anomaly": [], "smoothed_persistence": [], "obs": []}, []
    for f, fr in enumerate(folds):
        F = f"fold{f + 1}_"
        assert list(z[F + "dates"]) == [str(x) for x in deep[F + "dates"]], (field, h, f)
        y, last = z[F + "y"].astype("float32"), z[F + "last"].astype("float32")
        ref = references(ndmi, fp, dates, fr, h)
        assert np.allclose(ref["y"], y, atol=2e-3), (field, h, f)
        ref_info.append({"phi": r4(ref["phi"]), "sigma_anomaly": r4(ref["sigma"])})
        gaps.append(z[F + "gap_days"])
        mae_s["persistence"].append(z[F + "mae_persistence"])
        for k in REFS:
            mae_s[k].append(np.abs(ref[k] - ref["y"]).mean(1).astype("float32"))
        for k in TREE:
            mae_s[k].append(z[F + f"mae_{k}"])
        for m in DEEP:
            for t in ("ens", "single"):
                mae_s[f"{m}_{t}"].append(deep[F + f"mae_{m}_{t}"])
            br[f"{m}_ens"].append(deep[F + f"brier_{m}_ens"])
        od = (y < 0).astype("float32")
        sig = smoothed_sigma(ndmi, fp, fr["test"][0] + SEQ - 1 + h, h)
        p_sm = norm.cdf(-last / sig); p_dec = z[F + "stress_prob"][..., 0].astype("float32")
        br["persistence"].append((((last < 0) - od) ** 2).mean(1))
        br["smoothed_persistence"].append(((p_sm - od) ** 2).mean(1))
        br["smoothed_anomaly"].append(((ref["prob_anomaly"] - od) ** 2).mean(1))
        br["decomposed"].append(((p_dec - od) ** 2).mean(1))
        for k, v in (("decomposed", p_dec), ("smoothed_anomaly", ref["prob_anomaly"]),
                     ("smoothed_persistence", p_sm), ("obs", od)):
            prob_obs[k].append(v.ravel())
    fold_mean = {k: [float(np.mean(v)) for v in vals] for k, vals in mae_s.items()}
    P = np.concatenate(mae_s["persistence"]); A = np.concatenate(mae_s["anomaly_persistence"])
    G = np.concatenate(gaps)
    res = {"n_samples": int(len(P)), "hac_lags": max(int(np.floor(4 * (len(P) / 100) ** (2 / 9))), lags(h)),
           "references": ref_info, "models": {}}
    p_mae = float(np.mean(fold_mean["persistence"])); a_mae = float(np.mean(fold_mean["anomaly_persistence"]))
    for k, fm in fold_mean.items():
        S = np.concatenate(mae_s[k]); mae = float(np.mean(fm))
        e = {"mae": r4(mae), "mae_sd_folds": r4(np.std(fm)), "mae_folds": [r4(x) for x in fm],
             "skill": r4(1 - mae / p_mae)}
        if k != "persistence":
            e["folds_better"] = int(sum(a < b for a, b in zip(fm, fold_mean["persistence"])))
            p, ac = hac_test(S - P, lags(h))
            e.update({"p_hac": p, "lag1_autocorr_diff": ac, "share_samples_better": r4(np.mean(S < P))})
            if k != "anomaly_persistence":
                e["skill_vs_anomaly"] = r4(1 - mae / a_mae)
                e["p_hac_vs_anomaly"] = hac_test(S - A, lags(h))[0]
            e["skill_by_lead"] = {f"{lo}-{hi}" if hi < 9999 else f">{lo - 1}":
                                  {"n": int(((G >= lo) & (G <= hi)).sum()),
                                   "skill": r4(1 - S[(G >= lo) & (G <= hi)].mean() / P[(G >= lo) & (G <= hi)].mean())
                                   if ((G >= lo) & (G <= hi)).sum() else None}
                                  for lo, hi in LEAD_BINS}
        res["models"][k] = e
    B = {k: np.concatenate(v) for k, v in br.items()}
    res["drought_brier"] = {}
    for k, v in B.items():
        e = {"mean": r4(v.mean())}
        for rk, tag in (("smoothed_persistence", "smoothed"), ("smoothed_anomaly", "smoothed_anomaly")):
            if k != rk:
                e[f"p_hac_vs_{tag}"] = hac_test(v - B[rk], lags(h))[0]
                e[f"share_better_than_{tag}"] = r4(np.mean(v < B[rk]))
        res["drought_brier"][k] = e
    res["gap_days_mean"] = r4(G.mean())
    return res, {k: np.concatenate(v) for k, v in prob_obs.items()}


def reliability(po, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    out = {}
    for k in ("decomposed", "smoothed_anomaly", "smoothed_persistence"):
        p = po[k]; idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
        out[k] = [{"p": r4(p[idx == b].mean()), "observed": r4(po["obs"][idx == b].mean()), "n": int((idx == b).sum())}
                  for b in range(bins) if (idx == b).any()]
    return out


def figure(summary, rel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paper = os.environ.get("WREN_PAPER_DIR", os.path.join(os.path.dirname(ROOT), "WREN-Journal"))
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})
    style = {"anomaly_persistence": ("#555555", "-", "P"), "damped_anomaly": ("#999999", "--", "P"),
             "decomposed": ("#1b7837", "-", "o"), "pixel": ("#5aae61", "--", "s"),
             "decomposed_wx": ("#1b7837", ":", "o"),
             "unet_lstm_res_ens": ("#2166ac", "-", "^"), "unet_lstm_v2_ens": ("#67a9cf", "--", "v"),
             "image_transformer_ens": ("#b2182b", "--", "d"), "convlstm_ens": ("#ef8a62", "--", "x")}
    bstyle = {"smoothed_anomaly": ("#555555", "-", "P"), **{k: v for k, v in style.items() if k.endswith("_ens")},
              "decomposed": style["decomposed"]}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharex=True)
    for col, field in enumerate(("A", "B")):
        a = axes[0, col]
        for k, (c, ls, mk) in style.items():
            ms_ = [summary[field][str(h)]["models"][k] for h in HORIZONS]
            sk = [m["skill"] for m in ms_]
            a.plot(HORIZONS, sk, color=c, ls=ls, lw=1.4,
                   label=LABEL[k.replace("_ens", "")] + (" (ensemble)" if k.endswith("_ens") else ""))
            for x, m in zip(HORIZONS, ms_):      # filled marker: p < 0.05 against persistence
                a.plot(x, m["skill"], marker=mk, ms=5.5, color=c, ls="none",
                       mfc=c if m["p_hac"] < 0.05 else "white", mew=1.1)
        a.set_title(f"Field {field}")
        a.set_ylim(-1.2, 0.5)
        b = axes[1, col]
        for k, (c, ls, mk) in bstyle.items():
            db = [summary[field][str(h)]["drought_brier"] for h in HORIZONS]
            bs = [1 - d[k]["mean"] / d["smoothed_persistence"]["mean"] for d in db]
            b.plot(HORIZONS, bs, color=c, ls=ls, lw=1.4,
                   label=LABEL["smoothed_anomaly"] if k == "smoothed_anomaly" else None)
            for x, v, d in zip(HORIZONS, bs, db):
                b.plot(x, v, marker=mk, ms=5.5, color=c, ls="none",
                       mfc=c if d[k]["p_hac_vs_smoothed"] < 0.05 else "white", mew=1.1)
        b.set_ylim(-1.0, 0.5)
        b.set_xlabel("Forecast horizon (acquisitions ahead)")
        for x in (a, b):
            x.axhline(0, color="k", lw=0.8)
            x.set_xticks(HORIZONS)
            x.grid(alpha=0.3)
    axes[0, 0].set_ylabel("MAE skill vs. persistence")
    axes[1, 0].set_ylabel("Drought Brier skill vs.\nsmoothed persistence")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    hb, lb = axes[1, 0].get_legend_handles_labels()
    fig.legend(h_ + hb, l_ + lb, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=8.5, frameon=False)
    path = os.path.join(paper, "figures", "fig_skill_horizon.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    cols = {1: "#1b7837", 3: "#5aae61", 6: "#a6dba0"}
    for a, field in zip(axes, ("A", "B")):
        a.plot([0, 1], [0, 1], color="k", lw=0.8)
        for h, c in cols.items():
            r = rel[field][str(h)]["decomposed"]
            a.plot([q["p"] for q in r], [q["observed"] for q in r], color=c, marker="o", ms=4, lw=1.2,
                   label=f"Decomposed, h = {h}")
        r = rel[field]["1"]["smoothed_anomaly"]
        a.plot([q["p"] for q in r], [q["observed"] for q in r], color="#666666", ls="--", marker="P", ms=4, lw=1.1,
               label="Smoothed anomaly persistence, h = 1")
        a.set_title(f"Field {field}")
        a.set_xlabel("Forecast drought probability")
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.grid(alpha=0.3); a.set_aspect("equal")
    axes[0].set_ylabel("Observed drought frequency")
    axes[1].legend(fontsize=8, loc="lower right", frameon=False)
    path = os.path.join(paper, "figures", "fig_reliability.pdf")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main():
    os.makedirs(OUT, exist_ok=True)
    summary, rel = {}, {}
    for field in ("A", "B"):
        ndmi, fp, dates, _ = load(field)
        folds = walk_forward_folds(len(dates), 4, initial_frac=0.5, val_items=24)
        summary[field], rel[field] = {}, {}
        for h in HORIZONS:
            summary[field][str(h)], po = analyse(field, h, ndmi, fp, dates, folds)
            rel[field][str(h)] = reliability(po)
            m = summary[field][str(h)]["models"]
            print(f"{field} h{h}: " + "  ".join(f"{k} {v['mae']} ({v['skill']:+.2f}, p {v.get('p_hac', '-')})"
                                               for k, v in m.items() if not k.endswith("_single")), flush=True)
    # Holm correction over every entry of the paper's table (models x horizons x fields)
    keys = [(f, h, k) for f in summary for h in summary[f] for k in TABLE]
    adj = holm([summary[f][h]["models"][k]["p_hac"] for f, h, k in keys])
    for (f, h, k), a in zip(keys, adj):
        summary[f][h]["models"][k]["p_holm"] = float(f"{a:.3g}")
    summary["notes"] = {"holm_family": f"{len(keys)} tests: {', '.join(TABLE)} x 5 horizons x 2 fields",
                        "hac_lags": "max(floor(4 (n/100)^(2/9)), 2h)"}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(OUT, "reliability.json"), "w", encoding="utf-8") as fh:
        json.dump(rel, fh, indent=1)
    fields = ("A", "B")
    keys = ["persistence"] + list(TABLE) + ["shift"]
    with open(os.path.join(OUT, "horizon_table.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        q_ = ("mae", "skill", "p_hac", "p_holm", "folds_better", "skill_vs_anomaly", "p_hac_vs_anomaly")
        w.writerow(["field", "horizon"] + [f"{k}_{q}" for k in keys for q in q_])
        for field in fields:
            for h in summary[field]:
                m = summary[field][h]["models"]
                w.writerow([field, h] + [m[k].get(q) for k in keys for q in q_])
    with open(os.path.join(OUT, "per_fold.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "horizon", "model", "fold1", "fold2", "fold3", "fold4", "mean"])
        for field in fields:
            for h in summary[field]:
                for k, e in summary[field][h]["models"].items():
                    if not k.endswith("_single"):
                        w.writerow([field, h, k] + e["mae_folds"] + [e["mae"]])
    with open(os.path.join(OUT, "lead_time.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        bins = list(summary["A"]["1"]["models"]["decomposed"]["skill_by_lead"])
        w.writerow(["field", "horizon", "model"] + [f"{b}_n" for b in bins] + [f"{b}_skill" for b in bins])
        for field in fields:
            for h in summary[field]:
                for k, e in summary[field][h]["models"].items():
                    if "skill_by_lead" in e and not k.endswith("_single"):
                        sb = e["skill_by_lead"]
                        w.writerow([field, h, k] + [sb[b]["n"] for b in bins] + [sb[b]["skill"] for b in bins])
    with open(os.path.join(OUT, "settings.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "horizon", "fold", "ridge_alpha", "lambda_shift", "lambda_deviation_seeds",
                    "lambda_shift_oracle", "stress_sigma", "phi_damped_anomaly", "sigma_anomaly"])
        for field in fields:
            for h in HORIZONS:
                ps = json.load(open(os.path.join(ROOT, "results", "pixel", design(field, h), "summary.json")))
                for f, rec in enumerate(ps["per_fold"]):
                    st = rec["settings"]; ri = summary[field][str(h)]["references"][f]
                    w.writerow([field, h, f + 1, st["shift"]["alpha"], st["shift"]["lambda"],
                                " ".join(f"{d['lambda']:.1f}" for d in st["deviation"]),
                                st["shift_wx"]["lambda"], r4(st["stress_sigma"]), ri["phi"], ri["sigma_anomaly"]])
    figure(summary, rel)


if __name__ == "__main__":
    main()
