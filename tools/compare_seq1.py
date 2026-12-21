"""One-image (--seq 1) vs three-image deep models on the test targets both designs share.

Reads the per-seed test forecasts in artifacts/models/seeds (5 seeds, 4 folds) and scores each
model as the mean of its single runs and as the 5-seed ensemble, against persistence and
against each other, with the paired Newey-West test of aggregate_seeds.py (lags as in the
horizon benchmark). Pairs: the main design (6-value vector, h = 1) and the horizon benchmark
(14-value vector, h = 1, 2, 3, 4, 6). Designs whose runs are not all finished are skipped.
Run with tf210:
    CUDA_VISIBLE_DEVICES=-1 $E/python.exe tools/compare_seq1.py > results/seeds/seq1_vs_seq3.txt
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_seeds import hac_test  # noqa: E402

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", "models", "seeds")
MODELS = ["unet_lstm_v2", "unet_lstm_res", "image_transformer", "convlstm"]


def done(design):
    return all(os.path.exists(f"{SRC}/{design}/seed{s}/cv_summary.csv") for s in range(1, 6))


def load(designs):
    """designs: model -> design folder. Returns {date: {pers, <model>_single, <model>_ens}}."""
    out = {}
    for k, design in designs.items():
        for f in range(1, 5):
            zs = [np.load(f"{SRC}/{design}/seed{s}/predictions_fold{f}.npz") for s in range(1, 6)]
            z0 = zs[0]; m = z0["w"] > 0
            for i, d in enumerate(z0["dates"]):
                e = out.setdefault(str(d), {"pers": float(z0["mae_persistence"][i])})
                e[k + "_single"] = float(np.mean([z[f"mae_{k}"][i] for z in zs]))
                ens = np.mean([z[k][i] for z in zs], 0)
                e[k + "_ens"] = float(np.abs(ens - z0["y"][i])[m[i]].mean())
    return out


def pairs():
    yield "main design, h=1, 6-value vector, field A", 1, {k: "cv" for k in MODELS}, {k: "cv_seq1" for k in MODELS}
    yield "main design, h=1, 6-value vector, field B", 1, {k: "cv_sz24" for k in MODELS}, {k: "cv_sz24_seq1" for k in MODELS}
    for fld, tag in (("A", "cv"), ("B", "cv_sz24")):
        for h in (1, 2, 3, 4, 6):
            sfx = "" if h == 1 else f"_h{h}"
            three = {k: f"v2_{tag}{sfx}" + ("_convlstm" if k == "convlstm" and h > 1 else "") for k in MODELS}
            yield f"horizon benchmark, h={h}, 14-value vector, field {fld}", h, three, {k: f"v2_{tag}_seq1{sfx}" for k in MODELS}


for title, h, three, one in pairs():
    if not all(done(d) for d in list(three.values()) + list(one.values())):
        continue
    a, b = load(three), load(one)
    common = sorted(set(a) & set(b))
    P = np.array([a[d]["pers"] for d in common])
    assert np.allclose(P, [b[d]["pers"] for d in common], atol=1e-4)
    lag = max(1, 2 * h)
    print(f"\n{title}: {len(common)} shared targets ({len(a)} three-image, {len(b)} one-image); persistence MAE {P.mean():.4f}")
    print(f"{'model':26s} {'3img':>7s} {'skill':>7s} {'p':>8s} {'1img':>7s} {'skill':>7s} {'p':>8s} {'1 vs 3 p':>9s}")
    for k in MODELS:
        for v in ("single", "ens"):
            x = np.array([a[d][f"{k}_{v}"] for d in common]); y = np.array([b[d][f"{k}_{v}"] for d in common])
            print(f"{k + '_' + v:26s} {x.mean():7.4f} {100 * (1 - x.mean() / P.mean()):+6.1f}% {hac_test(x - P, lag)[0]:8.3g} "
                  f"{y.mean():7.4f} {100 * (1 - y.mean() / P.mean()):+6.1f}% {hac_test(y - P, lag)[0]:8.3g} {hac_test(y - x, lag)[0]:9.3g}")
