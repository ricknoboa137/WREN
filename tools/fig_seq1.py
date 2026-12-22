"""Figures of the one-image ablation (not in the paper).
1. skill against persistence by horizon, one image vs three, deep (single runs) and tree models;
2. example forecasts on a shared test target, five-seed ensembles.
Reads results/seeds/seq1_vs_seq3.txt, results/pixel_hist1/hist1_vs_hist3.txt and the seed forecasts in
artifacts/models/seeds. Usage: python tools/fig_seq1.py OUT_DIR"""
import os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "results", "figures_seq1")
os.makedirs(OUT, exist_ok=True)
C3, C1 = "#257de0", "#f47230"          # three images, one image
TXT, TXT2 = "#191919", "#666666"
H = [1, 2, 3, 4, 6]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlesize": 9.5})


def parse(path, header):
    """{(field, h): {model: (skill3, skill1, p_1vs3)}} from a comparison table."""
    out, key = {}, None
    for line in open(path, encoding="utf-8"):
        m = re.match(header, line.strip())
        if m:
            key = m.groups(); out[key] = {}; continue
        parts = line.split()
        if key and len(parts) == 8 and parts[2].endswith("%"):
            out[key][parts[0]] = (float(parts[2][:-1]), float(parts[5][:-1]), float(parts[7]))
    return out


deep = parse(f"{REPO}/results/seeds/seq1_vs_seq3.txt",
             r"horizon benchmark, h=(\d+), 14-value vector, field (\w):")
deep = {(f, int(h)): v for (h, f), v in deep.items()}
tree = parse(f"{REPO}/results/pixel_hist1/hist1_vs_hist3.txt", r"Field (\w), h=(\d+):")
tree = {(f, int(h)): v for (f, h), v in tree.items()}

PANELS = [("Residual U-Net–LSTM", deep, "unet_lstm_res_single"),
          ("U-Net–LSTM", deep, "unet_lstm_v2_single"),
          ("Transformer", deep, "image_transformer_single"),
          ("ConvLSTM", deep, "convlstm_single"),
          ("Decomposed forecaster", tree, "decomposed"),
          ("Pixel-change model", tree, "pixel")]

fig, axes = plt.subplots(2, 6, figsize=(15, 5.4), sharex=True)
for c, (title, src, key) in enumerate(PANELS):
    for r, field in enumerate("AB"):
        ax = axes[r, c]
        s3 = [src[(field, h)][key][0] for h in H]
        s1 = [src[(field, h)][key][1] for h in H]
        p = [src[(field, h)][key][2] for h in H]
        ax.axhline(0, color="#999999", lw=1, ls="--", zorder=1)
        ax.plot(H, s3, color=C3, lw=2, zorder=3)
        ax.plot(H, s1, color=C1, lw=2, zorder=3)
        for h, a, b, q in zip(H, s3, s1, p):     # filled markers: 1 vs 3 differs at p < 0.05
            for v, col in ((a, C3), (b, C1)):
                sig = q < 0.05
                ax.plot(h, v, "o", ms=6.5, mew=1.5, zorder=4,
                        mfc=col if sig else "white", mec="white" if sig else col)
        ax.grid(axis="y", color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xticks(H)
        if r == 0:
            ax.set_title(title, color=TXT)
        if c == 0:
            ax.set_ylabel(f"Field {field}\nskill vs persistence (%)")
        if r == 1:
            ax.set_xlabel("horizon (acquisitions ahead)")
h3 = plt.Line2D([], [], color=C3, lw=2, marker="o", mfc=C3, mec="white", label="three input images")
h1 = plt.Line2D([], [], color=C1, lw=2, marker="o", mfc=C1, mec="white", label="one input image")
ho = plt.Line2D([], [], color="#666666", lw=0, marker="o", mfc="white", mec="#666666",
                label="open marker: 1 vs 3 not significant (p ≥ 0.05)")
hp = plt.Line2D([], [], color="#999999", lw=1, ls="--", label="persistence (0%)")
fig.legend(handles=[h3, h1, ho, hp], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, -0.01, "Deep models: mean of five single runs, 14-value auxiliary vector, shared test targets. "
         "Tree models: same samples in both designs. Paired Newey–West test, lags = max(default, 2h).",
         ha="center", color=TXT2, fontsize=8)
fig.tight_layout(rect=(0, 0.01, 1, 0.94))
fig.savefig(f"{OUT}/fig_seq1_skill_horizon.png", dpi=170, bbox_inches="tight")
plt.close(fig)


# ---- example forecasts -------------------------------------------------------------
MODELS = [("unet_lstm_res", "Residual U-Net–LSTM"), ("unet_lstm_v2", "U-Net–LSTM"),
          ("image_transformer", "Transformer"), ("convlstm", "ConvLSTM")]
SRC = f"{REPO}/artifacts/models/seeds"


def ensemble(design, fold):
    zs = [np.load(f"{SRC}/{design}/seed{s}/predictions_fold{fold}.npz") for s in range(1, 6)]
    z = zs[0]
    out = {"dates": [str(d) for d in z["dates"]], "y": z["y"], "w": z["w"], "last": z["last"]}
    for k, _ in MODELS:
        if k in z.files:
            out[k] = np.mean([zz[k] for zz in zs], 0)
        else:  # three-image ConvLSTM beyond h = 1 was trained in its own design, v2_<tag>_h<h>_convlstm
            zc = [np.load(f"{SRC}/{design}_convlstm/seed{s}/predictions_fold{fold}.npz") for s in range(1, 6)]
            assert [str(x) for x in zc[0]["dates"]] == out["dates"]
            out[k] = np.mean([zz[k] for zz in zc], 0)
    return out


def example(tag, field, h, fold, name):
    d3 = f"v2_{tag}" if h == 1 else f"v2_{tag}_h{h}"
    d1 = f"v2_{tag}_seq1" if h == 1 else f"v2_{tag}_seq1_h{h}"
    a, b = ensemble(d3, fold), ensemble(d1, fold)
    common = [d for d in a["dates"] if d in b["dates"]]
    ia = {d: i for i, d in enumerate(a["dates"])}; ib = {d: i for i, d in enumerate(b["dates"])}
    m = lambda z, i: z["w"][i] > 0
    # the shared target with the largest persistence error: where a forecaster has most to add
    pe = [np.abs(a["last"][ia[d]] - a["y"][ia[d]])[m(a, ia[d])].mean() for d in common]
    d = common[int(np.argmax(pe))]; i, j = ia[d], ib[d]
    mask = m(a, i); assert np.allclose(a["y"][i][mask], b["y"][j][mask])
    show = lambda x: np.where(mask, x, np.nan)
    mae = lambda x: np.abs(x - a["y"][i])[mask].mean()
    lo, hi = np.nanpercentile(show(a["y"][i]), 1), np.nanpercentile(show(a["y"][i]), 99)
    lim = max(abs(lo), abs(hi), 0.05); cm = plt.get_cmap("BrBG").copy(); cm.set_bad("white")

    fig, axes = plt.subplots(3, 4, figsize=(11, 9.6))
    cells = [(0, 0, a["last"][i], f"Last input image\n(= persistence), MAE {mae(a['last'][i]):.3f}"),
             (0, 1, a["y"][i], f"Observed target\n{d}")]
    for c, (k, label) in enumerate(MODELS):
        cells.append((1, c, a[k][i], f"{label}, 3 images\nMAE {mae(a[k][i]):.3f}"))
        cells.append((2, c, b[k][j], f"{label}, 1 image\nMAE {mae(b[k][j]):.3f}"))
    for ax in axes.ravel():
        ax.axis("off")
    for r, c, img, t in cells:
        im = axes[r, c].imshow(show(img), cmap=cm, vmin=-lim, vmax=lim)
        axes[r, c].set_title(t, color=TXT)
    cax = fig.add_axes([0.56, 0.82, 0.3, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both"); cb.set_label("NDMI (brown = drier, teal = wetter)")
    cb.outline.set_visible(False)
    fig.text(0.56, 0.775, f"Field {field}, {h} acquisition{'s' if h > 1 else ''} ahead, fold {fold}.\n"
             "Five-seed ensemble forecasts, in-field pixels only.\n"
             "Target chosen as the shared test date with the\nlargest persistence error in this fold.\nColors are clipped at the ends of the scale.",
             color=TXT2, fontsize=8.5, va="top")
    fig.subplots_adjust(hspace=0.35, wspace=0.08)
    fig.savefig(f"{OUT}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(name, d, f"persistence {mae(a['last'][i]):.4f}")


example("cv", "A", 1, 4, "fig_seq1_example_A_h1")
example("cv_sz24", "B", 3, 4, "fig_seq1_example_B_h3")
print("saved to", OUT)
