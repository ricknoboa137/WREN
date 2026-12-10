"""Generate all figures for the WREN manuscript into the figures/ folder of the paper repository.

Usage (from repo root, with the project env):
    python tools/make_figures.py cheap   # data + architecture figures only
    python tools/make_figures.py all      # also trains the forecasters (slow)

Figures are vector PDFs so they scale cleanly in the paper. The manuscript is kept in a
separate repository (WREN-Journal); set WREN_PAPER_DIR if it is not next to this one.
"""
from __future__ import annotations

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
    feats = ["NDMI", "air_temp", "humidity", "doy_sin", "doy_cos"]
    tgts = ["soil_moisture", "soil_temperature"]
    corr = d[feats + tgts].corr().loc[feats, tgts].values
    fig, ax = plt.subplots(figsize=(4.2, 4.4))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(tgts))); ax.set_xticklabels(tgts, rotation=30, ha="right")
    ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats)
    for i in range(len(feats)):
        for j in range(len(tgts)):
            ax.text(j, i, f"{corr[i, j]:+.2f}", ha="center", va="center",
                    color="white" if abs(corr[i, j]) > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Feature–target correlation")
    save(fig, "fig_corr_heatmap.pdf")


def fig_soil_scatter(items, daily, cfg, cols):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score
    from wren import weather, datasets, models
    matched = weather.match_ndmi_to_weather(items, daily, cfg.station_name, value_cols=cols)
    Xs, ys, _ = datasets.make_soil_feature_table(matched, sequence_length=cfg.sequence_length)
    names = list(weather.SOIL_COLS)
    Xtr, Xva, ytr, yva = train_test_split(Xs, ys, test_size=0.2, random_state=42)
    xs, ysc = StandardScaler().fit(Xtr), StandardScaler().fit(ytr)
    mlp = models.compile_regressor(models.build_soil_mlp(Xs.shape[1], num_targets=len(names)), num_targets=len(names))
    mlp.fit(xs.transform(Xtr), ysc.transform(ytr), epochs=300, batch_size=8, verbose=0)
    pred = ysc.inverse_transform(mlp.predict(xs.transform(Xva), verbose=0))
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.3))
    for j, nm in enumerate(names):
        ax[j].scatter(yva[:, j], pred[:, j], alpha=0.7, edgecolor="k", linewidth=0.3)
        lo, hi = min(yva[:, j].min(), pred[:, j].min()), max(yva[:, j].max(), pred[:, j].max())
        ax[j].plot([lo, hi], [lo, hi], "k--", lw=1)
        ax[j].set_xlabel("observed"); ax[j].set_ylabel("predicted")
        ax[j].set_title(f"{nm} (R$^2$={r2_score(yva[:, j], pred[:, j]):.2f})")
    save(fig, "fig_soil_scatter.pdf")


def fig_forecast_bar():
    """Walk-forward CV results (mean +/- std over folds), read from the CV run."""
    import csv
    cv_csv = os.path.join(REPO, "artifacts", "models", "cv", "cv_summary.csv")
    order = ["persistence", "unet_lstm_v2", "convlstm", "image_transformer", "climatology"]
    labels = {"persistence": "Persistence", "unet_lstm_v2": "U-Net–LSTM",
              "convlstm": "ConvLSTM", "image_transformer": "Transformer",
              "climatology": "Climatology"}
    rows = {r["model"]: r for r in csv.DictReader(open(cv_csv))}
    names = [labels[m] for m in order]
    mae = [float(rows[m]["MAE_mean"]) for m in order]
    mae_e = [float(rows[m]["MAE_std"]) for m in order]
    psnr = [float(rows[m]["PSNR_mean"]) for m in order]
    psnr_e = [float(rows[m]["PSNR_std"]) for m in order]
    ssim = [float(rows[m]["SSIM_mean"]) for m in order]
    ssim_e = [float(rows[m]["SSIM_std"]) for m in order]
    cols = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for a, vals, errs, ttl, fmt in zip(
            ax, [mae, psnr, ssim], [mae_e, psnr_e, ssim_e],
            ["Masked MAE (↓)", "Masked PSNR, dB (↑)", "Masked SSIM (↑)"],
            ["{:.3f}", "{:.1f}", "{:.3f}"]):
        bars = a.bar(names, vals, yerr=errs, capsize=3, color=cols,
                     error_kw=dict(ecolor="#333", lw=1))
        a.set_title(ttl); a.tick_params(axis="x", rotation=25)
        for b, v, e in zip(bars, vals, errs):
            a.text(b.get_x() + b.get_width() / 2, v + e, fmt.format(v),
                   ha="center", va="bottom", fontsize=7.5)
    fig.suptitle("Walk-forward cross-validation (mean ± std over 4 folds, 2021–2026)", fontsize=10)
    save(fig, "fig_forecast_bar.pdf")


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
    fig, ax = plt.subplots(figsize=(11, 3.9)); ax.set_xlim(0, 12.3); ax.set_ylim(0, 4.4); ax.axis("off")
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
    ax.text(6.2, 3.95, "skip connections (last input frame)", color="#888", fontsize=8, ha="center")
    # aux conditioning
    _box(ax, (4.4, 0.35), 1.6, 0.85, "aux vector\n(weather+DOY)", io)
    _arrow(ax, (5.2, 1.2), (5.2, y), color="#b5651d")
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
def _masked_metrics(y_true, y_pred, ww):
    import tensorflow as tf
    yt = y_true[..., 0]; yp = y_pred[..., 0]; m = ww.astype(bool)
    mae = float(np.abs(yp - yt)[m].mean())
    ps = []
    for i in range(len(yt)):
        mse = float(((yp[i] - yt[i])[m[i]] ** 2).mean())
        ps.append(10 * np.log10(4.0 / mse) if mse > 1e-10 else 100.0)
    ytf = np.where(m, yt, 0.0)[..., None].astype("float32")
    ypf = np.where(m, yp, 0.0)[..., None].astype("float32")
    ssim = float(tf.reduce_mean(tf.image.ssim(tf.constant(ytf), tf.constant(ypf), max_val=2.0)))
    return mae, float(np.mean(ps)), ssim


def train_figures(cfg, items, daily):
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.callbacks import EarlyStopping
    from wren import datasets, models, plotting, waterstress
    X, aux, y, w, _ = datasets.make_conditioned_sequences(items, daily, cfg.station_name,
                                                          sequence_length=cfg.sequence_length)
    idx = np.arange(len(X)); tr, va = train_test_split(idx, test_size=0.2, random_state=42)
    Xt, at, yt, wt = X[tr], aux[tr], y[tr], w[tr]
    Xv, av, yv, wv = X[va], aux[va], y[va], w[va]

    def es():
        return EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)

    unet = models.compile_unet_lstm(models.build_unet_lstm(X.shape[1:], 1, aux.shape[1]))
    uh = unet.fit([Xt, at], yt, sample_weight=wt, validation_data=([Xv, av], yv, wv),
                  epochs=60, batch_size=4, verbose=0, callbacks=[es()])
    vit = models.compile_unet_lstm(models.build_image_transformer(X.shape[1:], 1, aux.shape[1]))
    vh = vit.fit([Xt, at], yt, sample_weight=wt, validation_data=([Xv, av], yv, wv),
                 epochs=200, batch_size=4, verbose=0, callbacks=[es()])

    # Report best-epoch validation metrics (consistent with the manuscript table).
    persist = _masked_metrics(yv, Xv[:, -1], wv)
    um = _masked_metrics(yv, unet.predict([Xv, av], verbose=0), wv)
    vm = _masked_metrics(yv, vit.predict([Xv, av], verbose=0), wv)
    with open(os.path.join(FIGDIR, "metrics.txt"), "w") as fh:
        fh.write(f"epochs_unet={len(uh.history['loss'])} epochs_vit={len(vh.history['loss'])}\n")
        fh.write(f"PERSISTENCE MAE={persist[0]:.4f} PSNR={persist[1]:.2f} SSIM={persist[2]:.4f}\n")
        fh.write(f"UNET MAE={um[0]:.4f} PSNR={um[1]:.2f} SSIM={um[2]:.4f} params={unet.count_params()}\n")
        fh.write(f"VIT MAE={vm[0]:.4f} PSNR={vm[1]:.2f} SSIM={vm[2]:.4f} params={vit.count_params()}\n")
    print("metrics:", open(os.path.join(FIGDIR, "metrics.txt")).read())

    save(plotting.plot_history(uh, title="U-Net–LSTM"), "fig_history_unet.pdf")
    save(plotting.plot_history(vh, title="Image transformer"), "fig_history_vit.pdf")

    n = min(3, len(va))
    fig, ax = plt.subplots(n, 3, figsize=(9, 3 * n)); ax = np.atleast_2d(ax)
    for r in range(n):
        m = wv[r].astype(bool)
        up = unet.predict([Xv[r:r+1], av[r:r+1]], verbose=0)[0, ..., 0]
        vp = vit.predict([Xv[r:r+1], av[r:r+1]], verbose=0)[0, ..., 0]
        for c, (img, t) in enumerate([(y[va[r], ..., 0], "True next NDMI"),
                                      (up, "U-Net–LSTM"), (vp, "Transformer")]):
            ax[r, c].imshow(np.where(m, img, np.nan), cmap="winter", vmin=-1, vmax=1)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(t)
    save(fig, "fig_pred_compare.pdf")

    r = 0; m = wv[r].astype(bool)
    up = unet.predict([Xv[r:r+1], av[r:r+1]], verbose=0)[0, ..., 0]
    vp = vit.predict([Xv[r:r+1], av[r:r+1]], verbose=0)[0, ..., 0]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, (name, fld) in zip(ax, [("True", y[va[r], ..., 0]), ("U-Net–LSTM", up), ("Transformer", vp)]):
        waterstress.plot_stress_map(waterstress.classify(np.where(m, fld, np.nan), valid_mask=m),
                                    ax=a, title=f"{name} water stress")
    save(fig, "fig_waterstress.pdf")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    cfg, items, df, daily, cols = load_pipeline()
    fig_ndmi_crop(items)
    fig_corr_heatmap(items, daily, cfg)
    fig_soil_scatter(items, daily, cfg, cols)
    fig_forecast_bar()
    fig_arch_unet()
    fig_arch_transformer()
    if mode == "all":
        train_figures(cfg, items, daily)
    print("FIGURES DONE")


if __name__ == "__main__":
    main()
