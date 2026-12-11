# Results of the paper

Each folder is one run of `scripts/train_cv.py` (see `scripts/run_experiments.sh`),
4 folds, at most 120 epochs, early stopping with patience 12, batch 8, seed 42.

| Folder | Field | Design | Paper |
|---|---|---|---|
| `cv/` | A (Csolnok, 266 scenes) | walk-forward, masked loss | main table, Figs. of forecasts and stress maps |
| `cv_random/` | A | shuffled sample folds (leaky) | random vs walk-forward split |
| `cv_filled/` | A | walk-forward, loss over the whole window | mask in training |
| `cv_sz24/` | B (SZ-24, 274 scenes) | walk-forward, masked loss | main table, second field |
| `cv_sz24_random/` | B | shuffled sample folds (leaky) | random vs walk-forward split |
| `cv_sz24_filled/` | B | walk-forward, loss over the whole window | mask in training |

Files in each folder:

- `cv_summary.csv`: mean ± std over the four test folds (masked MAE, PSNR, SSIM).
- `cv_results.json`: per fold, the dates and sizes of train/val/test, the metrics of
  every model, the full training history (loss and metrics per epoch), best epoch,
  epochs run, training time and parameter count.
- `predictions_fold{1..4}.npz`: per test sample, the observed image `y`, mask `w`,
  last input `last` (persistence), each model's forecast, `dates`, the auxiliary
  inputs `aux` with `aux_names`, `gap_days`, and per-sample in-field MAE
  (`mae_persistence`, `mae_<model>`).
- `train.log`: console output of the run.
