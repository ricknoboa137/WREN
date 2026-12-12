"""Transfer error inside and outside the footprint of the training field.

A model trained on one field and tested on the other never received a loss at the test
pixels that lie outside the training field's mask. This script splits the in-field pixels
of the test field into those inside the other field's mask (both fields share the
128 x 112 window) and those outside it, and reports the MAE of the transferred models,
of the same models trained on the test field itself, and of persistence in each part.

Reads artifacts/models/seeds/{transfer_AtoB, transfer_BtoA, cv, cv_sz24}/seed*/predictions_fold*.npz
and writes results/seeds/transfer_overlap.json.

Usage:  python tools/transfer_overlap.py
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("WREN_SEEDS_SRC", os.path.join(REPO, "artifacts", "models", "seeds"))
OUT = os.path.join(os.environ.get("WREN_SEEDS_DST", os.path.join(REPO, "results", "seeds")), "transfer_overlap.json")
MASK = {"A": "ndmi_csolnok_l2a.npz", "B": "ndmi_sz24.npz"}
OWN = {"A": "cv", "B": "cv_sz24"}                 # design trained and tested on the field itself
MODELS = ("unet_lstm_v2", "unet_lstm_res")


def footprint(field):
    v = np.load(os.path.join(REPO, "data", "ndmi", MASK[field]))["valid_mask"].astype(bool)
    return v.mean(axis=0) > 0.5


def load(design, model):
    """Per seed: concatenated (forecast, target, last, weight, dates) over the folds."""
    runs = []
    for s in sorted(glob.glob(os.path.join(SRC, design, "seed*"))):
        files = sorted(glob.glob(os.path.join(s, "predictions_fold*.npz")))
        if not files:
            continue
        zs = [np.load(f) for f in files]
        runs.append({k: np.concatenate([z[k] for z in zs]) for k in (model, "y", "last", "w", "dates")})
    return runs


def mae(p, y, m):
    return round(float(np.abs(p - y)[m].mean()), 4)


def main():
    res = {}
    for src, tgt in (("A", "B"), ("B", "A")):
        inside = footprint(src)[None]
        r = {"test_field": tgt, "train_field": src}
        for model in MODELS:
            tr, own = load(f"transfer_{src}to{tgt}", model), load(OWN[tgt], model)
            if not tr or not own:
                continue
            assert all(np.array_equal(a["dates"], own[0]["dates"]) for a in tr + own), "test samples differ"
            w = own[0]["w"].astype(bool)
            if w.ndim == 4:
                w = w[..., 0]
            y, last = own[0]["y"], own[0]["last"]
            parts = {"inside": w & inside, "outside": w & ~inside, "all": w}
            r["inside_share"] = round(float(parts["inside"].sum() / w.sum()), 3)
            r.setdefault("persistence", {k: mae(last, y, m) for k, m in parts.items()})
            r[model] = {
                "transfer": {k: round(float(np.mean([mae(a[model], y, m) for a in tr])), 4) for k, m in parts.items()},
                "own_field": {k: round(float(np.mean([mae(a[model], y, m) for a in own])), 4) for k, m in parts.items()},
                "n_seeds": [len(tr), len(own)],
            }
        res[f"{src}to{tgt}"] = r
        print(json.dumps(r, indent=1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
