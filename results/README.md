# Results of the paper

All forecasting results in the paper come from `results/seeds/`: every design trained
with five seeds (1 to 5) in 4 walk-forward or random folds, at most 120 epochs, early
stopping with patience 12, batch 8. Seeds change the initial weights and the batch
order, not the folds.

How they were made (Git Bash, from the repository root, GPU environment as in the scripts):

    bash scripts/run_seeds.sh        # the eight single-field designs, about 11 h
    bash scripts/run_transfer.sh     # pooled training and transfer, about 1 h
    python tools/aggregate_seeds.py  # summaries, ensembles, paired tests (tf210 env)
    python tools/change_skill.py     # skill on stress-class changes, ensemble probability

The full test forecasts of every seed are written to `artifacts/models/seeds/`
(about 1 GB, not in git). The repository keeps everything the figures and tables need.

| Folder in `seeds/` | Field tested | Design | Paper |
|---|---|---|---|
| `cv/` | A (Csolnok) | walk-forward, masked loss; incl. residual model without gap | main table, ablations, ensembles, Figs. of forecasts and stress maps |
| `cv_sz24/` | B (SZ-24) | same as `cv/` | main table, ablations, ensembles |
| `cv_noweather/`, `cv_sz24_noweather/` | A, B | season as the only auxiliary input | ablations |
| `cv_random/`, `cv_sz24_random/` | A, B | shuffled sample folds (leaky) | random vs walk-forward split |
| `cv_filled/`, `cv_sz24_filled/` | A, B | loss over the whole window | mask in training |
| `pooled_A/`, `pooled_B/` | A, B | trained on both fields | training on both fields |
| `transfer_BtoA/`, `transfer_AtoB/` | A, B | trained on the other field | transfer |

Files in each design folder:

- `summary.csv`: per model, MAE/PSNR/SSIM mean over seeds and folds, SD over the folds
  of the seed means, SD over seeds, mean within-fold SD, share of seeds and of runs
  that beat persistence.
- `ensemble.csv`: the same metrics for the mean forecast of the five seeds.
- `paired.json`: Wilcoxon tests against persistence (all samples and by revisit gap,
  single runs and ensemble), stress-map agreement (accuracy, kappa, drought-fraction
  error), Brier score of the ensemble drought probability, ordering of model pairs
  over seeds, and training counts (best epoch <= 2, persistence start kept).
- `seed<k>/cv_results.json`: per fold, dates, sizes, metrics, full training history,
  best epoch, training time, parameter count.
- `seed<k>/samples.npz`: per test sample and fold, the in-field MAE of every model
  and of persistence, the dates and the revisit gap.
- `median_run_fold*.npz` (`cv/` and `cv_sz24/` only): for each model and fold, the test
  forecasts of the seed with the median MAE, used for the example figures.

`seeds/change_skill.json` holds the class accuracy and F1 on pixels whose stress class
changes, and the reliability of the ensemble drought probability, for every design.

`single_seed_v1/` holds an earlier single-seed run (seed 42) of the first six designs,
made before missing weather readings were filled with the training mean. It is kept for
reference only and is not used in the paper.
