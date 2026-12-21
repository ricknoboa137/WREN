"""One-image (--seq 1) vs three-image deep models on the test targets both designs share.

Reads the per-seed test forecasts in artifacts/models/seeds (5 seeds, 4 folds); scores each
model as the mean of its single runs and as the 5-seed ensemble, against persistence and
against each other, with the paired Newey-West test of aggregate_seeds.py. Run with tf210:
    CUDA_VISIBLE_DEVICES=-1 $E/python.exe tools/compare_seq1.py > results/seeds/seq1_vs_seq3.txt
"""
import sys, os, numpy as np
sys.path.insert(0, "tools"); sys.path.insert(0, ".")
from aggregate_seeds import hac_test
SRC = "artifacts/models/seeds"
MODELS = ["unet_lstm_v2", "convlstm", "image_transformer", "unet_lstm_res"]
def load(design):
    out = {}
    for f in range(1, 5):
        zs = [np.load(f"{SRC}/{design}/seed{s}/predictions_fold{f}.npz") for s in range(1, 6)]
        z0 = zs[0]; m = z0["w"] > 0
        for i, d in enumerate(z0["dates"]):
            e = {"pers": float(z0["mae_persistence"][i])}
            for k in MODELS:
                e[k + "_single"] = float(np.mean([z[f"mae_{k}"][i] for z in zs]))
                ens = np.mean([z[k][i] for z in zs], 0)
                e[k + "_ens"] = float(np.abs(ens - z0["y"][i])[m[i]].mean())
            out[str(d)] = e
    return out
for three, one in [("cv", "cv_seq1"), ("cv_sz24", "cv_sz24_seq1")]:
    if not os.path.exists(f"{SRC}/{one}/seed5/cv_summary.csv"):
        continue
    a, b = load(three), load(one)
    common = sorted(set(a) & set(b))
    P = np.array([a[d]["pers"] for d in common]); Pb = np.array([b[d]["pers"] for d in common])
    print(f"\n{three}: {len(common)} shared targets ({len(a)} three-image, {len(b)} one-image); persistence MAE {P.mean():.4f} (check {Pb.mean():.4f})")
    print(f"{'model':18s} {'3img':>7s} {'skill':>7s} {'p':>7s} {'1img':>7s} {'skill':>7s} {'p':>7s} {'1 vs 3 p':>9s}")
    for k in MODELS:
        for v in ("single", "ens"):
            x = np.array([a[d][f"{k}_{v}"] for d in common]); y = np.array([b[d][f"{k}_{v}"] for d in common])
            print(f"{k+'_'+v:18s} {x.mean():7.4f} {100*(1-x.mean()/P.mean()):+6.1f}% {hac_test(x-P)[0]:7.3g} "
                  f"{y.mean():7.4f} {100*(1-y.mean()/P.mean()):+6.1f}% {hac_test(y-P)[0]:7.3g} {hac_test(y-x)[0]:9.3g}")
