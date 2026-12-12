# Results of the paper

Field A uses the homogeneous Sentinel-2 L2A record `data/ndmi/ndmi_csolnok_l2a.npz` (251 scenes).
The earlier results with the mixed-source record of field A (`ndmi_266.npz`) are kept in
`mixed_sources_v1/` and are not used in the paper.

All forecasting results in the paper come from `results/seeds/`: every design trained
with five seeds (1 to 5) in 4 walk-forward or random folds, at most 120 epochs, early
stopping with patience 12, batch 8. Seeds change the initial weights and the batch
order, not the folds.

How they were made (Git Bash, from the repository root, GPU environment as in the scripts):

    bash scripts/run_seeds.sh        # the eight single-field designs, about 11 h
    bash scripts/run_transfer.sh     # pooled training and transfer, about 1 h
    bash scripts/run_pooled_own_cutoff.sh   # pooled training tested on B with B's own cutoff
    python tools/aggregate_seeds.py  # summaries, ensembles, paired tests (tf210 env)
    python tools/change_skill.py cv cv_sz24   # skill on stress-class changes, ensemble probability
    python tools/transfer_overlap.py # transfer error inside and outside the training field's outline

The full test forecasts of every seed are written to `artifacts/models/seeds/`
(about 1 GB, not in git). The repository keeps everything the figures and tables need.

| Folder in `seeds/` | Field tested | Design | Paper |
|---|---|---|---|
| `cv/` | A (Csolnok) | walk-forward, masked loss; incl. residual model without gap | main table, ablations, ensembles, Figs. of forecasts and stress maps |
| `cv_sz24/` | B (SZ-24) | same as `cv/` | main table, ablations, ensembles |
| `cv_noweather/`, `cv_sz24_noweather/` | A, B | season as the only auxiliary input | ablations |
| `cv_random/`, `cv_sz24_random/` | A, B | shuffled sample folds (leaky) | random vs walk-forward split |
| `cv_filled/`, `cv_sz24_filled/` | A, B | loss over the whole window | mask in training |
| `cv_std/`, `cv_sz24_std/` | A, B | weather inputs standardized with training-fold statistics | ablations |
| `pooled_A/`, `pooled_B/` | A, B | trained on both fields | training on both fields |
| `pooled_B_own_cutoff/` | B | trained on both fields, cutoff set by field B's test block | training on both fields |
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

`seeds/change_skill.json` holds, for both fields, the class accuracy and F1 on pixels whose
stress class changes, the accuracy on pixels that keep their class, and the reliability of
the ensemble drought probability. It also scores the reference forecasts on the same pixels:
linear extrapolation, the mean of the last three images, seasonal climatology, damped
persistence and a smoothed persistence probability.

`seeds/transfer_overlap.json` splits the error of the transferred models into the test-field
pixels inside and outside the outline of the training field, against the same models trained
on the test field and persistence.

`single_seed_v1/` holds an earlier single-seed run (seed 42) of the first six designs,
made before missing weather readings were filled with the training mean. It is kept for
reference only and is not used in the paper.
