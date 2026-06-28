"""Preprocess the NDMI folder and cache the result to a .npz file.

Usage (from the repo root):

    python scripts/preprocess.py
    python scripts/preprocess.py --out artifacts/cache/ndmi.npz

The cache stores the cropped-to-field NDMI stack (null = NaN outside the field),
the validity masks, and per-image dates, so model notebooks can skip the slow
raster masking step.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# Allow running as a plain script from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wren import config as C  # noqa: E402
from wren import preprocessing as pp  # noqa: E402


def main() -> None:
    cfg = C.Config.load()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ndmi-folder", default=cfg.paths.ndmi_folder)
    ap.add_argument("--shapefile", default=cfg.paths.shapefile)
    ap.add_argument("--out", default=os.path.join(cfg.paths.cache_dir, "ndmi.npz"))
    ap.add_argument("--all-touched", action="store_true", default=cfg.all_touched)
    args = ap.parse_args()

    items = pp.process_folder(
        args.ndmi_folder, args.shapefile,
        target_height=cfg.target_height, target_width=cfg.target_width,
        all_touched=args.all_touched,
    )
    if not items:
        raise SystemExit("No images were processed; check your paths.")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(
        args.out,
        ndmi=np.stack([it["ndmi"] for it in items]),          # (N, H, W) NaN outside
        valid_mask=np.stack([it["valid_mask"] for it in items]),
        dates=np.array([(it["year"], it["month"], it["day"]) for it in items]),
    )
    print(f"Saved {len(items)} images -> {args.out}")


if __name__ == "__main__":
    main()
