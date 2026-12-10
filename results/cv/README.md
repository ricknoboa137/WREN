# Walk-forward cross-validation results

Produced by `scripts/train_cv.py` over the full 266-scene NDMI record (2021–2026),
4 expanding chronological folds, each test block strictly later than its training/
validation data. Conditioning uses the four station weather variables plus a
day-of-year encoding. Metrics are masked to in-field pixels (MAE, PSNR, SSIM).

- `cv_summary.csv` — per-model mean ± std over the four test folds.
- `cv_results.json` — per-fold train/val/test dates, sizes, and metrics for
  persistence, climatology, `unet_lstm_v2`, `convlstm` and `image_transformer`.

Reproduce:

    python scripts/train_cv.py --folds 4 --epochs 120 --patience 12 --batch 8 \
        --models unet_lstm_v2,convlstm,image_transformer --out artifacts/models/cv

These are the numbers reported in Table 2 of the manuscript.
