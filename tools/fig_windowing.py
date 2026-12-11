"""Figure of the sample windowing and the walk-forward folds (fig_windowing.pdf).

(a) Sliding window: S input images and the next image as target; consecutive samples
    overlap by S-1 images, so one image is the target of one sample and an input of
    the next S samples.
(b) Walk-forward folds on the real acquisition dates of data/ndmi/ndmi_266.npz, from
    wren.evaluation.walk_forward_folds with the settings used for the reported results.

Usage (from repo root, with the project env):
    python tools/fig_windowing.py
"""
from __future__ import annotations

import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from make_figures import REPO, save
from wren.evaluation import walk_forward_folds

S = 3
C_IN, C_TG, C_VAL, C_TR, C_UN = "#9ecae1", "#fdae6b", "#fee391", "#4292c6", "#eeeeee"
HL = "#d62728"


def panel_windows(ax):
    n_img, n_smp, w, gap = 9, 6, 0.82, 1.0
    hl = 6                                   # highlighted image: target of sample 3
    ax.set_xlim(-1.9, n_img + 0.4); ax.set_ylim(-n_smp - 1.1, 1.35); ax.axis("off")
    for i in range(1, n_img + 1):            # the acquisition sequence
        ax.add_patch(Rectangle((i - w / 2, 0), w, 0.8, fc="white",
                               ec=HL if i == hl else "#333", lw=2.2 if i == hl else 1.0))
        ax.text(i, 0.4, f"$x_{{{i}}}$", ha="center", va="center", fontsize=10)
    ax.text(-1.85, 0.4, "Acquisitions", ha="left", va="center", fontsize=9)
    ax.annotate("", xy=(n_img + 0.35, 1.1), xytext=(0.6, 1.1),
                arrowprops=dict(arrowstyle="-|>", color="#555", lw=1))
    ax.text((n_img + 1) / 2, 1.2, "time (one step = one acquisition; the gap in days varies)",
            ha="center", va="bottom", fontsize=8.5, color="#555")
    for k in range(1, n_smp + 1):
        y = -k * gap - 0.1
        ax.text(-1.85, y + 0.35, f"Sample {k}", ha="left", va="center", fontsize=9)
        for j in range(S + 1):
            i = k + j
            tgt = j == S
            ax.add_patch(Rectangle((i - w / 2, y), w, 0.7, fc=C_TG if tgt else C_IN,
                                   ec=HL if i == hl else "#333", lw=2.2 if i == hl else 0.8))
            ax.text(i, y + 0.35, f"$x_{{{i}}}$", ha="center", va="center", fontsize=9)
    # legend
    for x0, c, t in [(0.6, C_IN, f"input ($S={S}$)"), (3.4, C_TG, "target (next acquisition)")]:
        ax.add_patch(Rectangle((x0, -n_smp - 1.05), 0.45, 0.35, fc=c, ec="#333", lw=0.8))
        ax.text(x0 + 0.6, -n_smp - 0.875, t, va="center", fontsize=8.5)
    ax.add_patch(Rectangle((6.6, -n_smp - 1.05), 0.45, 0.35, fc="white", ec=HL, lw=2.2))
    ax.text(7.2, -n_smp - 0.875, f"$x_{{{hl}}}$: target of sample 3,\ninput of samples 4, 5 and 6",
            va="center", fontsize=8.5)
    ax.set_title("(a) Sliding window", loc="left")


def panel_folds(ax, dates):
    folds = walk_forward_folds(len(dates), n_folds=4, initial_frac=0.5, val_items=24)
    one = dt.timedelta(days=1)
    for f, fd in enumerate(folds):
        y = len(folds) - f
        (a, b), (_, c), (_, d) = fd["train"], fd["val"], fd["test"]
        segs = [(a, b, C_TR, "train"), (b, c, C_VAL, "val."), (c, d, C_TG, "test")]
        if d < len(dates):
            segs.append((d, len(dates), C_UN, ""))
        for s0, s1, col, lab in segs:
            x0 = mdates.date2num(dates[s0]); x1 = mdates.date2num(dates[s1 - 1] + one)
            ax.add_patch(Rectangle((x0, y - 0.32), x1 - x0, 0.64, fc=col, ec="white", lw=1.5))
            if lab and s1 - s0 - S > 0:
                ax.text((x0 + x1) / 2, y, f"{lab}\n{s1 - s0 - S}" if lab != "train" else f"train: {s1 - s0 - S} samples",
                        ha="center", va="center", fontsize=7.5 if lab != "train" else 8.5,
                        color="white" if col == C_TR else "#222")
        ax.text(mdates.date2num(dates[0]) - 40, y, f"Fold {f + 1}", ha="right", va="center", fontsize=9)
    ax.set_ylim(0.45, len(folds) + 0.55); ax.set_yticks([])
    ax.set_xlim(mdates.date2num(dates[0]) - 5, mdates.date2num(dates[-1]) + 10)
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_title("(b) Walk-forward cross-validation (number of samples per segment)", loc="left")
    ax.text(0.0, -0.2, "Samples are built within each segment, so no sample spans a boundary; "
            "grey: later data not used in the fold.", transform=ax.transAxes, fontsize=8.5, color="#444")


def main():
    raw = np.load(os.path.join(REPO, "data", "ndmi", "ndmi_266.npz"))["dates"]
    dates = [dt.datetime(int(y), int(m), int(d)) for y, m, d in raw]
    fig, ax = plt.subplots(2, 1, figsize=(10, 7.4), gridspec_kw={"height_ratios": [1.45, 1], "hspace": 0.28})
    panel_windows(ax[0])
    panel_folds(ax[1], dates)
    save(fig, "fig_windowing.pdf")


if __name__ == "__main__":
    main()
