"""Generate all figures for the WREN manuscript into the figures/ folder of the paper repository.

Usage (from repo root, with the project env):
    python tools/make_figures.py

The forecast figures are drawn from the five-seed results in results/seeds/
(written by scripts/train_cv.py); nothing is trained here except the small soil MLP.

Figures are vector PDFs so they scale cleanly in the paper. The manuscript is kept in a
separate repository (WREN-Journal); set WREN_PAPER_DIR if it is not next to this one.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = os.environ.get("WREN_PAPER_DIR", os.path.join(os.path.dirname(REPO), "WREN-Journal"))
FIGDIR = os.path.join(PAPER_DIR, "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})


def save(fig, name):
    path = os.path.join(FIGDIR, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------- data figures
def load_pipeline():
    from wren import config as C, preprocessing as pp, weather, datasets
    cfg = C.Config.load()
    items = pp.process_folder(cfg.paths.ndmi_folder, cfg.paths.shapefile,
                              target_height=cfg.target_height,
                              target_width=cfg.target_width, all_touched=cfg.all_touched)
    df = weather.load_weather(cfg.paths.weather_csv)
    cols = weather.SOIL_COLS + weather.WEATHER_FEATURE_COLS
    daily = weather.daily_means(df, cols)
    return cfg, items, df, daily, cols


def fig_ndmi_crop(items):
    it = items[0]
    ndmi, vm = it["ndmi"], it["valid_mask"]
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    im = ax[0].imshow(ndmi, cmap="winter", vmin=-1, vmax=1)
    ax[0].set_title(f"Cropped NDMI ({it['year']}-{it['month']:02d}-{it['day']:02d})")
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="NDMI")
    ax[1].imshow(vm, cmap="gray")
    ax[1].set_title(f"Validity mask ({int(vm.sum())} / {vm.size} px in field)")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    save(fig, "fig_ndmi_crop.pdf")


def fig_corr_heatmap(items, daily, cfg):
    import pandas as pd
    from wren import datasets
    ndmi_mean = {(it["year"], it["month"], it["day"]): datasets.field_mean_ndmi(it) for it in items}
    sub = daily[daily.station_name == cfg.station_name]
    rows = []
    for _, r in sub.iterrows():
        key = (int(r.year), int(r.month), int(r.day))
        doy = pd.Timestamp(*key).dayofyear
        rows.append(dict(NDMI=ndmi_mean.get(key, np.nan),
                         air_temp=r.air_temperature, humidity=r.relative_humidity,
                         doy_sin=np.sin(2 * np.pi * doy / 365), doy_cos=np.cos(2 * np.pi * doy / 365),
                         soil_moisture=r.soil_moisture, soil_temperature=r.soil_temperature))
    d = pd.DataFrame(rows).dropna(subset=["soil_moisture", "soil_temperature", "air_temp", "humidity"])
    # field-mean NDMI and the six variables of the auxiliary vector (pairwise complete days)
    cols = ["NDMI", "air_temp", "humidity", "soil_moisture", "soil_temperature", "doy_sin", "doy_cos"]
    names = ["NDMI (field mean)", "Air temperature", "Relative humidity", "Soil moisture",
             "Soil temperature", "Day of year (sin)", "Day of year (cos)"]
    corr = d[cols].corr().values
    n = len(cols)
    show = np.where(np.tril(np.ones((n, n), bool), -1), corr, np.nan)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(show, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n - 1)); ax.set_xticklabels(names[:-1], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(1, n)); ax.set_yticklabels(names[1:], fontsize=8)
    ax.set_xlim(-0.5, n - 1.5); ax.set_ylim(n - 0.5, 0.5)
    for i in range(1, n):
        for j in range(i):
            ax.text(j, i, f"{corr[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr[i, j]) > 0.5 else "black")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    save(fig, "fig_corr_heatmap.pdf")


def fig_soil_scatter(items, daily, cfg, cols):
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    from wren import weather, datasets, models
    matched = weather.match_ndmi_to_weather(items, daily, cfg.station_name, value_cols=cols)
    Xs, ys, _ = datasets.make_soil_feature_table(matched, sequence_length=cfg.sequence_length)
    names = list(weather.SOIL_COLS)
    import json
    import tensorflow as tf
    from sklearn.metrics import mean_absolute_error
    from wren import baselines
    cut = int(round(0.8 * len(Xs)))          # chronological: first 80% of dates train, last 20% test
    Xtr, Xva, ytr, yva = Xs[:cut], Xs[cut:], ys[:cut], ys[cut:]
    # Table of the paper (mean, ridge, MLP) and the scatter come from the same fit.
    res = baselines.regression_baselines(Xtr, ytr, Xva, yva, names, verbose=False)
    tf.keras.utils.set_random_seed(42)                  # python, numpy and TF seeds
    tf.config.experimental.enable_op_determinism()     # same result on every run
    xs, ysc = StandardScaler().fit(Xtr), StandardScaler().fit(ytr)
    mlp = models.compile_regressor(models.build_soil_mlp(Xs.shape[1], num_targets=len(names)), num_targets=len(names))
    mlp.fit(xs.transform(Xtr), ysc.transform(ytr), epochs=300, batch_size=8, verbose=0)
    pred = ysc.inverse_transform(mlp.predict(xs.transform(Xva), verbose=0))
    res["MLP"] = {t: {"r2": float(r2_score(yva[:, j], pred[:, j])),
                      "mae": float(mean_absolute_error(yva[:, j], pred[:, j]))} for j, t in enumerate(names)}
    res["n_train"], res["n_val"] = int(len(Xtr)), int(len(Xva))
    with open(os.path.join(FIGDIR, "soil_results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    label = {"soil_moisture": ("Soil moisture", "% vol."), "soil_temperature": ("Soil temperature", "°C")}
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.3))
    for j, nm in enumerate(names):
        ax[j].scatter(yva[:, j], pred[:, j], alpha=0.7, edgecolor="k", linewidth=0.3)
        lo, hi = min(yva[:, j].min(), pred[:, j].min()), max(yva[:, j].max(), pred[:, j].max())
        ax[j].plot([lo, hi], [lo, hi], "k--", lw=1)
        title, unit = label.get(nm, (nm, ""))
        ax[j].set_xlabel(f"Observed ({unit})"); ax[j].set_ylabel(f"Predicted ({unit})")
        ax[j].set_title(f"{title} (MLP, R$^2$ = {r2_score(yva[:, j], pred[:, j]):.2f})", fontsize=10)
    save(fig, "fig_soil_scatter.pdf")


RESULTS_DIR = os.path.join(REPO, "results")
LABELS = {"persistence": "Persistence", "unet_lstm_v2": "U-Net–LSTM", "convlstm": "ConvLSTM",
          "image_transformer": "Transformer", "unet_lstm_res": "Residual\nU-Net–LSTM",
          "climatology": "Climatology"}
COLORS = {"persistence": "#7f7f7f", "unet_lstm_v2": "#1f77b4", "convlstm": "#2ca02c",
          "image_transformer": "#d62728", "unet_lstm_res": "#ff7f0e", "climatology": "#9467bd"}


SEEDS_DIR = os.path.join(RESULTS_DIR, "seeds")


def _summary(run):
    """Seed results of one design: mean over 5 seeds and 4 folds; SD over folds of the seed means."""
    import csv
    out = {}
    for r in csv.DictReader(open(os.path.join(SEEDS_DIR, run, "summary.csv"))):
        out[r["model"]] = {f"{q.upper()}_{s}": r[f"{q}_{k}"] for q in ("mae", "psnr", "ssim")
                           for s, k in (("mean", "mean"), ("std", "sd_folds"), ("sdseed", "sd_seeds"))}
    return out


def _seed_mae(run, key):
    """Per-sample MAE averaged over the seeds (persistence: identical in every seed), and the gaps."""
    import glob
    files = sorted(glob.glob(os.path.join(SEEDS_DIR, run, "seed*", "samples.npz")))
    zs = [np.load(f) for f in files]
    folds = sorted({k.split("_")[0] for k in zs[0].files})
    e = np.concatenate([np.mean([z[f"{f}_{key}"] for z in zs], axis=0) for f in folds])
    g = np.concatenate([zs[0][f"{f}_gap_days"] for f in folds])
    return e, g


def fig_forecast_bar():
    """Walk-forward CV results (mean +/- std over folds) for both fields."""
    order = ["persistence", "unet_lstm_res", "unet_lstm_v2", "convlstm", "image_transformer", "climatology"]
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 7.2))
    for r, (run, field) in enumerate([("cv", "Field A"), ("cv_sz24", "Field B")]):
        rows = _summary(run)
        for c, (key, ttl, fmt) in enumerate([("MAE", "Masked MAE (↓)", "{:.3f}"),
                                             ("PSNR", "Masked PSNR, dB (↑)", "{:.1f}"),
                                             ("SSIM", "Masked SSIM (↑)", "{:.3f}")]):
            a = ax[r, c]
            vals = [float(rows[m][f"{key}_mean"]) for m in order]
            errs = [float(rows[m][f"{key}_std"]) for m in order]
            bars = a.bar([LABELS[m] for m in order], vals, yerr=errs, capsize=3,
                         color=[COLORS[m] for m in order], error_kw=dict(ecolor="#333", lw=1))
            a.set_title(f"{field}: {ttl}", fontsize=9.5)
            a.tick_params(axis="x", rotation=35, labelsize=8)
            for bb, v, e in zip(bars, vals, errs):
                a.text(bb.get_x() + bb.get_width() / 2, v + e, fmt.format(v),
                       ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_forecast_bar.pdf")


def fig_experiments():
    """(a) random vs walk-forward split, (b) masked vs filled loss, (c) error vs revisit gap."""
    learned = ["unet_lstm_v2", "convlstm", "image_transformer"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))

    runs = {"A": ("cv", "cv_random", "cv_filled"), "B": ("cv_sz24", "cv_sz24_random", "cv_sz24_filled")}
    S = {f: tuple(_summary(r) for r in rs) for f, rs in runs.items()}
    rel = lambda s, m: float(s[m]["MAE_mean"]) / float(s["persistence"]["MAE_mean"])
    wd = 0.2
    models_a = learned + ["unet_lstm_res"]
    x = np.arange(len(models_a))
    bars_a = [("A", 1, "#9ecae1", "Field A, random"), ("A", 0, "#1f77b4", "Field A, walk-forward"),
              ("B", 1, "#fdd0a2", "Field B, random"), ("B", 0, "#e6550d", "Field B, walk-forward")]
    for i, (f, k, col, lab) in enumerate(bars_a):
        ax[0].bar(x + (i - 1.5) * wd, [rel(S[f][k], m) for m in models_a], wd, color=col, label=lab)
    ax[0].axhline(1.0, color="k", lw=1, ls="--")
    ax[0].set_xticks(x); ax[0].set_xticklabels([LABELS[m] for m in models_a], fontsize=8)
    ax[0].set_ylabel("MAE / persistence MAE"); ax[0].legend(fontsize=7)
    ax[0].set_title("(a) Evaluation split", fontsize=10)

    x = np.arange(len(learned))
    bars_b = [("A", 0, "#1f77b4", "Field A, masked loss"), ("A", 2, "#9ecae1", "Field A, filled loss"),
              ("B", 0, "#e6550d", "Field B, masked loss"), ("B", 2, "#fdd0a2", "Field B, filled loss")]
    for i, (f, k, col, lab) in enumerate(bars_b):
        s = S[f][k]
        ax[1].bar(x + (i - 1.5) * wd, [float(s[m]["MAE_mean"]) for m in learned], wd,
                  yerr=[float(s[m]["MAE_std"]) for m in learned], capsize=2, color=col, label=lab,
                  error_kw=dict(lw=0.8))
    for f, ls in (("A", "--"), ("B", ":")):
        ax[1].axhline(float(S[f][0]["persistence"]["MAE_mean"]), color="k", lw=1, ls=ls,
                      label=f"Persistence, field {f}")
    ax[1].set_xticks(x); ax[1].set_xticklabels([LABELS[m] for m in learned], fontsize=8)
    ax[1].set_ylabel("Masked MAE (walk-forward)"); ax[1].legend(fontsize=7)
    ax[1].set_title("(b) Loss during training", fontsize=10)

    bins = [(0, 5), (6, 10), (11, 999)]
    names = ["≤5", "6–10", ">10"]
    for run, ls, field in [("cv", "-", "A"), ("cv_sz24", "--", "B")]:
        for key, col in [("mae_persistence", COLORS["persistence"]), ("mae_unet_lstm_res", "#2ca02c")]:
            e, g = _seed_mae(run, key)
            ax[2].plot(names, [e[(g >= lo) & (g <= hi)].mean() for lo, hi in bins], ls, marker="o", color=col,
                       label=f"{'Persistence' if key == 'mae_persistence' else 'Residual U-Net–LSTM'}, field {field}")
    ax[2].set_xlabel("Days since the last image"); ax[2].set_ylabel("Masked MAE (test folds)")
    ax[2].legend(fontsize=7); ax[2].set_title("(c) Error against revisit gap", fontsize=10)
    for a in ax:
        a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save(fig, "fig_experiments.pdf")


def fig_change_skill():
    """(a) Class accuracy on pixels whose stress class changes, single seeds vs the 5-seed ensemble;
    (b) reliability of the ensemble drought probability (U-Net-LSTM models)."""
    cs = json.load(open(os.path.join(SEEDS_DIR, "change_skill.json")))
    models = ["unet_lstm_res", "unet_lstm_v2", "convlstm", "image_transformer"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    x = np.arange(len(models)); wd = 0.2
    for i, (run, f, col) in enumerate([("cv", "A", "#1f77b4"), ("cv_sz24", "B", "#e6550d")]):
        for j, (tag, alpha, lab) in enumerate([("single_seed_mean", 0.45, "single run"), ("ensemble", 1.0, "5-seed ensemble")]):
            v = [cs[run]["models"][m][tag]["acc_changed"] for m in models]
            ax[0].bar(x + (2 * i + j - 1.5) * wd, v, wd, color=col, alpha=alpha, label=f"Field {f}, {lab}")
    for run, f, col in [("cv", "A", "#1f77b4"), ("cv_sz24", "B", "#e6550d")]:
        ax[0].axhline(cs[run]["linear_extrapolation"]["acc_changed"], color=col, ls=":", lw=1.3,
                      label=f"Field {f}, linear extrapolation")
    ax[0].set_xticks(x); ax[0].set_xticklabels([LABELS[m] for m in models], fontsize=8)
    ax[0].set_ylabel("Class accuracy on changed pixels")
    ax[0].set_title("(a) Pixels whose stress class changes (persistence: 0)", fontsize=10)
    ax[0].legend(fontsize=6.5, ncol=2); ax[0].grid(alpha=0.3, axis="y"); ax[0].set_ylim(0, 0.55)
    ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    for run, f, ls in [("cv", "A", "-"), ("cv_sz24", "B", "--")]:
        for m in ("unet_lstm_res", "unet_lstm_v2"):
            rel = cs[run]["models"][m]["reliability"]
            ax[1].plot([r["p"] for r in rel], [r["observed"] for r in rel], ls, marker="o", color=COLORS[m],
                       label=f"{LABELS[m].replace(chr(10), ' ')}, field {f}")
    ax[1].set_xlabel("Drought probability (share of seeds)"); ax[1].set_ylabel("Observed drought frequency")
    ax[1].set_title("(b) Reliability of the ensemble drought probability", fontsize=10)
    ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "fig_change_skill.pdf")


def fig_learning_curves(run="cv", fold=3):
    """Training and validation loss of each model in one fold (from the saved history)."""
    import json
    d = json.load(open(os.path.join(SEEDS_DIR, run, "seed1", "cv_results.json"), encoding="utf-8"))
    h = d["per_fold"][fold]["history"]
    fig, ax = plt.subplots(1, len(h), figsize=(3.2 * len(h), 3.0), sharey=True)
    for a, (m, hm) in zip(ax, h.items()):
        a.plot(hm["loss"], label="training"); a.plot(hm["val_loss"], label="validation")
        best = int(np.argmin(hm["val_loss"]))
        a.axvline(best, color="k", ls=":", lw=1)
        a.set_title(LABELS[m].replace("\n", " "), fontsize=9); a.set_xlabel("epoch"); a.set_yscale("log")
    ax[0].set_ylabel("masked MSE"); ax[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig_learning_curves.pdf")


# ------------------------------------------------------- architecture diagrams
def _box(ax, xy, w, h, text, color):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                linewidth=1.1, edgecolor="#333", facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def _arrow(ax, p1, p2, style="-|>", color="#333", rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=12,
                                 lw=1.1, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_arch_unet():
    fig, ax = plt.subplots(figsize=(11, 3.9)); ax.set_xlim(0, 12.3); ax.set_ylim(0, 4.6); ax.axis("off")
    enc = "#cfe8ff"; bott = "#ffe6b3"; dec = "#d6f5d6"; io = "#eeeeee"
    y, h = 1.9, 1.2
    boxes = [((0.2, y), 1.8, "NDMI\nsequence\n(S×H×W×1)", io),
             ((2.2, y), 1.9, "TD-Conv encoder\n(48→96, pool)\n+1×1 reduce", enc),
             ((4.4, y), 1.6, "LSTM\n(96 units)", bott),
             ((6.3, y), 1.8, "Dense →\nreshape", bott),
             ((8.4, y), 1.9, "UpConv decoder\n(+ skips)", dec),
             ((10.6, y), 1.5, "Conv 1×1\n→ NDMI", io)]
    for (xy, w, t, c) in boxes:
        _box(ax, xy, w, h, t, c)
    xs = [(0.2, 1.8), (2.2, 1.9), (4.4, 1.6), (6.3, 1.8), (8.4, 1.9), (10.6, 1.5)]
    for (x0, w0), (x1, _) in zip(xs[:-1], xs[1:]):
        _arrow(ax, (x0 + w0, y + h / 2), (x1, y + h / 2))
    # single skip arc encoder -> decoder
    _arrow(ax, (3.15, y + h), (9.35, y + h), style="->", color="#888", rad=-0.32)
    ax.text(6.2, 4.3, "skip connections (last input frame)", color="#888", fontsize=8, ha="center")
    # aux conditioning
    _box(ax, (6.3, 0.35), 1.8, 0.85, "aux vector\n(weather+DOY)", io)
    _arrow(ax, (7.2, 1.2), (7.2, y), color="#b5651d")
    ax.text(7.25, 1.5, "concat", color="#b5651d", fontsize=7)
    ax.set_title("U-Net–LSTM forecaster", fontsize=11)
    save(fig, "fig_arch_unet.pdf")


def fig_arch_transformer():
    fig, ax = plt.subplots(figsize=(11, 3.9)); ax.set_xlim(0, 12.0); ax.set_ylim(0, 4.4); ax.axis("off")
    io = "#eeeeee"; emb = "#cfe8ff"; attn = "#ffd9d9"; dec = "#d6f5d6"
    y, h = 1.9, 1.2
    _box(ax, (0.2, y), 1.5, h, "NDMI\nsequence\n(S×H×W×1)", io)
    _box(ax, (2.1, y), 1.6, h, "Patchify\n16×16 →\n96-d tokens", emb)
    _box(ax, (4.1, y), 1.6, h, "+ positional\nembedding", emb)
    _box(ax, (4.1, 0.35), 1.6, 0.85, "aux token\n(weather+DOY)", io)
    _box(ax, (6.1, y), 1.7, h, "4 × Transformer\n(4 heads, FFN 192)", attn)
    _box(ax, (8.2, y), 1.5, h, "temporal\nmean →\nlinear", dec)
    _box(ax, (10.0, y), 1.6, h, "un-patchify\n→ NDMI\n(H×W×1)", io)
    for x in [1.7, 3.7, 5.7, 7.8, 9.7]:
        _arrow(ax, (x, y + h / 2), (x + 0.4, y + h / 2))
    _arrow(ax, (4.9, 1.2), (6.2, y), color="#b5651d")
    ax.text(6.95, 3.55, "attention over S·(H/16)·(W/16) patch tokens", color="#a33", fontsize=8, ha="center")
    ax.set_title("Spatiotemporal image transformer", fontsize=11)
    save(fig, "fig_arch_transformer.pdf")


# ------------------------------------------------------- training-based figures
CV_DIR = os.path.join(REPO, "results", "seeds", "cv")   # median_run_fold*.npz: median-MAE seed per model and fold
CV_MODELS = [("persistence", "Persistence"), ("unet_lstm_res", "Residual U-Net–LSTM"),
             ("unet_lstm_v2", "U-Net–LSTM"), ("convlstm", "ConvLSTM"), ("image_transformer", "Transformer")]


def _median_runs(cv_dir):
    """Test targets, masks, dates and median-run forecasts of every model, over the four folds."""
    folds = sorted(f for f in os.listdir(cv_dir) if f.startswith("median_run_fold"))
    zs = [np.load(os.path.join(cv_dir, f)) for f in folds]
    y = np.concatenate([z["y"] for z in zs]).astype("float32")
    w = np.concatenate([z["w"] for z in zs])
    dates = np.concatenate([z["dates"] for z in zs])
    pred = {k: np.concatenate([(z["last"] if k == "persistence" else z[k]) for z in zs]).astype("float32")
            for k, _ in CV_MODELS}
    return y, w, dates, pred


def fig_pred_compare(cv_dir, name, n_examples=3, min_days_apart=30):
    """Example forecasts: the test targets with the largest in-field NDMI standard deviation
    (at least ``min_days_apart`` days apart). Returns the arrays for further figures."""
    import datetime as dt
    y, w, dates, pred = _median_runs(cv_dir)
    day = [dt.date.fromisoformat(str(d)) for d in dates]
    spread = np.array([y[i][w[i]].std() for i in range(len(y))])
    rows = []
    for i in np.argsort(-spread):
        if all(abs((day[i] - day[j]).days) >= min_days_apart for j in rows):
            rows.append(int(i))
        if len(rows) == n_examples:
            break
    rows = sorted(rows, key=lambda i: day[i])
    cols = [("y", "Observed")] + CV_MODELS
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(2.3 * len(cols), 2.5 * len(rows)))
    for r, k in enumerate(rows):
        m = w[k]
        lo, hi = np.percentile(y[k][m], [2, 98])       # color range of the observed image
        for c, (key, title) in enumerate(cols):
            img = y[k] if key == "y" else pred[key][k]
            im = ax[r, c].imshow(np.where(m, img, np.nan), cmap="RdYlGn", vmin=lo, vmax=hi)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(title, fontsize=10)
        ax[r, 0].set_ylabel(str(dates[k]), fontsize=9)
        fig.colorbar(im, ax=ax[r, :], shrink=0.85, pad=0.01, label="NDMI")
    save(fig, name)
    for k in rows:   # printed for the caption: field-mean error of each forecast
        m = w[k]
        print(name, str(dates[k]), {key: round(float((pred[key][k][m] - y[k][m]).mean()), 3) for key, _ in CV_MODELS},
              "observed spread", round(float(y[k][m].std()), 3),
              {key: round(float(pred[key][k][m].std()), 3) for key, _ in CV_MODELS})
    return y, w, dates, pred, day, rows, cols


def cv_figures(n_examples=3, min_days_apart=30):
    """Example forecasts and stress maps from the saved walk-forward test predictions.

    Examples are the test targets with the largest in-field NDMI standard deviation
    (at least ``min_days_apart`` days apart), so the panels show spatial structure.
    The stress-map example is the target whose three classes are most evenly mixed.
    """
    from wren import waterstress
    y, w, dates, pred, day, rows, cols = fig_pred_compare(CV_DIR, "fig_pred_compare.pdf", n_examples, min_days_apart)
    fig_pred_compare(os.path.join(REPO, "results", "seeds", "cv_sz24"), "fig_pred_compare_b.pdf",
                     n_examples, min_days_apart)

    # stress maps: the dates whose observed and persistence maps both have the most mixed
    # classes (smaller of the two class entropies), at least min_days_apart apart
    th = waterstress.C.WATER_STRESS_THRESHOLDS

    def entropy(v):
        q = np.array([np.mean(np.digitize(v, th) == c) for c in range(3)]); q = q[q > 0]
        return float(-(q * np.log(q)).sum())

    mix = np.array([min(entropy(y[i][w[i]]), entropy(pred["persistence"][i][w[i]])) for i in range(len(y))])
    srows = []
    for i in np.argsort(-mix):
        if all(abs((day[i] - day[j]).days) >= min_days_apart for j in srows):
            srows.append(int(i))
        if len(srows) == 2:
            break
    srows = sorted(srows, key=lambda i: day[i])
    fig, ax = plt.subplots(len(srows), len(cols), figsize=(2.3 * len(cols), 2.5 * len(srows) + 0.5))
    for r, k in enumerate(srows):
        m = w[k]
        for c, (key, title) in enumerate(cols):
            img = y[k] if key == "y" else pred[key][k]
            waterstress.plot_stress_map(waterstress.classify(np.where(m, img, np.nan), valid_mask=m),
                                        ax=ax[r, c], title=title if r == 0 else "")
        ax[r, 0].set_ylabel(str(dates[k]), fontsize=9)
        ax[r, 0].axis("on"); ax[r, 0].set_xticks([]); ax[r, 0].set_yticks([])
        for s in ax[r, 0].spines.values():
            s.set_visible(False)
    leg = ax[0, 0].get_legend()
    handles = getattr(leg, "legend_handles", None) or leg.legendHandles
    labels = [tx.get_text() for tx in leg.get_texts()]
    for a in ax.ravel():
        if a.get_legend() is not None:
            a.get_legend().remove()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.subplots_adjust(bottom=0.1, hspace=0.08, wspace=0.05)
    save(fig, "fig_waterstress.pdf")
    k = srows
    print("examples:", [str(dates[i]) for i in rows], "stress maps:", [str(dates[i]) for i in k])


def main():
    cfg, items, df, daily, cols = load_pipeline()
    fig_ndmi_crop(items)
    fig_corr_heatmap(items, daily, cfg)
    fig_soil_scatter(items, daily, cfg, cols)
    fig_forecast_bar()
    fig_experiments()
    fig_change_skill()
    fig_arch_unet()
    fig_arch_transformer()
    cv_figures()
    print("FIGURES DONE")


if __name__ == "__main__":
    main()
