"""Tree models with one input image (results/pixel_hist1) against three (results/pixel), per horizon.
Both designs use the same samples. Paired Newey-West test with lags = max(default, 2h).
Run with the tf210 env (aggregate_seeds imports tensorflow): python tools/compare_hist1.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_seeds import hac_test  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ["shift", "decomposed", "pixel", "shift_wx", "decomposed_wx"]


def load(path):
    z = np.load(path)
    out = {"dates": [], "persistence": []}
    for f in range(1, 5):
        out["dates"] += [str(d) for d in z[f"fold{f}_dates"]]
        out["persistence"] += list(z[f"fold{f}_mae_persistence"])
        for k in MODELS:
            out.setdefault(k, []).extend(z[f"fold{f}_mae_{k}"])
    return {k: (np.array(v) if k != "dates" else v) for k, v in out.items()}


for tag, field in [("cv", "A"), ("cv_sz24", "B")]:
    for h in (1, 2, 3, 4, 6):
        d = tag if h == 1 else f"{tag}_h{h}"
        a = load(f"{REPO}/results/pixel/{d}/samples.npz")
        b = load(f"{REPO}/results/pixel_hist1/{d}/samples.npz")
        assert a["dates"] == b["dates"] and np.allclose(a["persistence"], b["persistence"])
        P = a["persistence"]; lag = 2 * h
        print(f"\nField {field}, h={h}: {len(P)} samples, persistence MAE {P.mean():.4f}")
        print(f"{'model':14s} {'3img':>7s} {'skill':>7s} {'p':>7s} {'1img':>7s} {'skill':>7s} {'p':>7s} {'1 vs 3 p':>9s}")
        for k in MODELS:
            x, y = a[k], b[k]
            print(f"{k:14s} {x.mean():7.4f} {100*(1-x.mean()/P.mean()):+6.1f}% {hac_test(x-P, lag)[0]:7.3g} "
                  f"{y.mean():7.4f} {100*(1-y.mean()/P.mean()):+6.1f}% {hac_test(y-P, lag)[0]:7.3g} "
                  f"{hac_test(y-x, lag)[0]:9.3g}")
