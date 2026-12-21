# Results of the paper

Field A uses the Sentinel-2 L2A record `data/ndmi/ndmi_csolnok_l2a.npz` (251 scenes).

All forecasting results in the paper come from `results/seeds/`: every design trained
with five seeds (1 to 5) in 4 walk-forward or random folds, at most 120 epochs, early
stopping with patience 12, batch 8. Seeds change the initial weights and the batch
order, not the folds.

How they were made (Git Bash, from the repository root, GPU environment as in the scripts):

    bash scripts/run_seeds.sh        # the eight single-field designs, about 11 h
    bash scripts/run_transfer.sh     # pooled training and transfer, about 1 h
    python tools/aggregate_seeds.py  # summaries, ensembles, paired tests (tf210 env)
    python tools/change_skill.py cv cv_sz24   # skill on stress-class changes, ensemble probability
    python tools/transfer_overlap.py # transfer error inside and outside the training field's outline

The horizon benchmark (weather inputs v2, 1 to 6 images ahead) and the decomposed forecaster:

    python scripts/download_extra_weather.py --station Csolnok --out data/weather/csolnok_extra_daily.csv
    python scripts/download_extra_weather.py --station Pusztaszabolcs --out data/weather/pusztaszabolcs_extra_daily.csv
    bash scripts/run_horizons.sh     # deep models, 5 seeds, both fields, about 11 h on the GPU
    python tools/aggregate_seeds.py  # adds results/seeds/v2_*
    CUDA_VISIBLE_DEVICES=-1 python tools/pixel_model.py --field A --horizons 1,2,3,4,6   # about 1 h each
    CUDA_VISIBLE_DEVICES=-1 python tools/pixel_model.py --field B --horizons 1,2,3,4,6
    CUDA_VISIBLE_DEVICES=-1 python tools/horizon_analysis.py   # skill vs horizon, references, tests, figures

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
| `transfer_BtoA/`, `transfer_AtoB/` | A, B | trained on the other field | transfer |
| `v2_cv/`, `v2_cv_sz24/` | A, B | weather inputs v2 (station record plus rain, soil profile, drought index, water deficit; see `wren.weather.AUX_V2`), one image ahead | horizon benchmark |
| `v2_cv[_sz24]_h{2,3,4,6}/` | A, B | the same, 2 to 6 images ahead (U-Net-LSTM, residual, transformer) | horizon benchmark |
| `v2_cv[_sz24]_h{2,3,4,6}_convlstm/` | A, B | the same for ConvLSTM | horizon benchmark |
| `cv_seq1/`, `cv_sz24_seq1/` | A, B | one input image instead of three (`--seq 1`, `scripts/run_seq1.sh`); compared with `cv/` and `cv_sz24/` on their shared test targets in `seq1_vs_seq3.txt` (`tools/compare_seq1.py`) | not yet in the paper |
| `v2_cv_seq1*/`, `v2_cv_sz24_seq1*/` | A, B | one input image with the 14-value vector at horizons 1, 2, 3, 4 and 6 (`scripts/run_horizons_seq1.sh`); compared with the matching `v2_*` horizon designs in `seq1_vs_seq3.txt` | not yet in the paper |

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

## Horizon benchmark and decomposed forecaster

`pixel/<design>/` (design `cv`, `cv_h2`, ..., `cv_sz24_h6`; written by `tools/pixel_model.py`):
the decomposed forecaster (field-mean shift by ridge regression, then the pixel deviation by
gradient boosting) and its reference variants, on the same folds and test samples as the deep
models. `summary.json` holds per-fold metrics and the settings chosen on validation;
`samples.npz` holds per test sample the in-field MAE of each variant and seed, the observed and
last images, the decomposed forecast and its stress-class probabilities.

`horizons/` (written by `tools/horizon_analysis.py`): `summary.json` with, per field and
horizon, the MAE of every model and of the seasonal references (anomaly persistence and damped
anomaly persistence) per fold and on average, skill against persistence and against anomaly
persistence, folds better than persistence, the Newey-West (HAC) paired tests (max(default, 2h)
lags) and Holm-adjusted p-values over the 90 table entries, skill by lead time, and drought
Brier scores with Newey-West tests against smoothed persistence and smoothed anomaly
persistence; `horizon_table.csv` (the paper's table), `per_fold.csv`, `lead_time.csv`,
`settings.csv` (ridge penalty and shrinkage factors chosen on validation per fold),
`reliability.json` (reliability diagram data); and `deep_samples_<field>_h<h>.npz`, the
per-sample MAE and Brier score of the deep models' seed ensembles, so the figures can be
redrawn without `artifacts/`.

`pixel_hist1/` holds the tree models with the last image as their only image input (`tools/pixel_model.py --history 1`), at horizons 1, 2, 3, 4 and 6, on the same test samples as the matching `pixel/` designs. `pixel_hist1/hist1_vs_hist3.txt` compares the two (`tools/compare_hist1.py`). Not yet in the paper.
