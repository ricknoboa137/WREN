# WREN: field-scale Sentinel-2 NDMI forecasting against persistence

Code, data and results of the paper

> E. Noboa, M. Verőné Wojtaszek and G. Eigner, "Forecasting Field-Scale Sentinel-2 NDMI Imagery:
> An Evaluation Protocol and a Multi-Horizon Benchmark Compared with Persistence".

## Funding

Funded by the European Union and the Government of Hungary, GINOP Plusz-2.1.1-21, project Water Resources in Efficient Networks (WREN), grant number GINOP_PLUSZ-2.1.1-21-2022-00040.

## Where to find what

- `data/` holds the NDMI stacks of both fields, the field boundaries and the station records (`data/README.md`).
- `results/` holds the results behind every table and figure, with the commands that made them (`results/README.md`).
- `wren/`, `scripts/` and `tools/` hold the package, the training scripts and the analysis and figure scripts.
- `requirements.txt` lists the Python packages; `scripts/setup_gpu_env.ps1` builds a GPU environment on Windows.

The rest of this file describes the package and the first pipeline it grew from.

---

## WREN: Water Resource and NDMI Modelling

Spatiotemporal soil-moisture / water-stress modelling for the **Csolnok** field,
combining Sentinel-2 **NDMI** imagery with in-situ **weather-station** soil data.

This repository consolidates two exploratory notebooks
(`Weather_Stations_DataAnalysis.ipynb` and `MoistureLSTM.ipynb`) into a small,
reusable Python package plus a single clean pipeline notebook.

## What changed (the preprocessing fix)

The original notebooks cropped each NDMI raster to the field but filled the area
**outside** the field with `1.0` (or `0.0`). NDMI is physically bounded to
`[-1, 1]`, so those fill values are *valid* moisture readings — the model could
not tell "outside the field" from "very wet soil", and the loss was computed
over meaningless pixels.

Now the preprocessing:

1. **Zooms in and crops** every raster to the field-of-interest polygon
   (`crop=True`), so each image is a tight window around the field.
2. Sets everything **outside the polygon to a true null** (`NaN`) instead of a
   fake value, and carries a boolean **validity mask** alongside the data.
3. Standardizes every image to `128 × 112` by centre padding/cropping with the
   same null sentinel.
4. Feeds the network a null→`0` substituted copy while **masking the loss and
   metrics** (MAE / PSNR / SSIM) so the null region is ignored during training.

## Layout

```
wren/                     # the package
  config.py               # paths + constants (override via config.yaml)
  preprocessing.py        # NDMI crop-to-field, null outside, standardize  <-- the fix
  interpolation.py        # IDW interpolation of weather-station points
  weather.py              # load/aggregate soil data, match to NDMI dates
  datasets.py             # build model-ready tensors + masks
  metrics.py              # masked MAE / PSNR / SSIM + streaming R^2
  models.py               # U-Net-LSTM + image transformer, fusion MLP, ViT
  waterstress.py          # classify predicted NDMI -> stress label map
  baselines.py            # mean / linear (Ridge) reference baselines
scripts/preprocess.py     # CLI: cache the cropped NDMI stack to .npz
scripts/download_ndmi.py  # extend the NDMI series from Sentinel-2 (Planetary Computer)
scripts/download_weather.py  # extend the soil/weather series from the aszalymonitoring API
notebooks/WREN_pipeline.ipynb   # clean end-to-end driver
tools/make_figures.py     # draws the figures of the paper (manuscript: repo WREN-Journal)
tools/extended_analysis.py  # data analyses and reference forecasts of the paper (no training)
config.example.yaml       # copy to config.yaml and set your paths
```

## Main goal

Forecast the **future NDMI moisture image** for the field (same spatial shape,
null outside) and **label every pixel** as drought / water-stress / healthy, so
the stressed sections of the field can be marked.

The models:

- **Conditioned forecaster** — from a sequence of past NDMI images, forecast the
  next NDMI image (a per-pixel future moisture map), conditioned on an auxiliary
  vector (weather + soil readings from the last observed date + target
  day-of-year). Two interchangeable architectures with identical `(H, W, 1)`
  output, both compiled with `compile_unet_lstm` and trained on
  `make_conditioned_sequences`:
  - `models.build_unet_lstm(..., aux_dim>0)` — U-Net encoder/decoder with an
    LSTM temporal bottleneck (~67M params).
  - `models.build_image_transformer(..., aux_dim>0)` — spatiotemporal ViT:
    patchify each frame, attend over the patch tokens, un-patchify back to the
    image (~0.4M params, much lighter, no OOM).

  The notebook trains both on a shared train/val split and compares their
  histories, masked validation metrics, predicted images, and water-stress maps
  side by side.
- **Water-stress labelling** (`wren.waterstress`) — classify the predicted image
  into drought / water-stress / healthy via NDMI thresholds
  (`config.WATER_STRESS_THRESHOLDS`), producing the final labelled stress map and
  per-class area fractions.
- **Fusion MLP** *(optional, non-spatial)* — predict the station's daily soil
  moisture/temperature from `[recent NDMI history + air_temperature +
  relative_humidity + day-of-year]`. NDMI alone barely correlates with the point
  sensor, so weather + season carry the signal. Always compared against **mean**
  and **linear (Ridge)** baselines (`wren.baselines`). An image-only ViT
  (`models.build_transformer`) is kept as a baseline showing the NDMI-only
  collapse.

## Setup

```bash
conda activate tf210            # or any env with the requirements below
pip install -r requirements.txt
```

No configuration is needed: the reproducible dataset ships in [`data/`](data/)
and `wren/config.py` points at it by default. Copy `config.example.yaml` to
`config.yaml` only if you want to override paths (e.g. to use your own raw
GeoTIFFs). See [`data/README.md`](data/README.md) for what is included and how to
regenerate the raw inputs.

## Data

| File | What | Size |
|------|------|------|
| `data/ndmi/ndmi_csolnok_l2a.npz` | field A: 251 field-cropped Sentinel-2 L2A NDMI scenes (2021–2026), the model input | 5 MB |
| `data/weather/csolnok_weather_daily.csv` | daily station record (air/soil temp, humidity, soil moisture) | 0.4 MB |
| `data/field/Hatar_73_tomb.*` | field boundary polygon (EOV / EPSG:23700) | <2 KB |
| `data/ndmi/ndmi_sz24.npz` | second field (SZ-24, Seregélyes): 274 NDMI scenes, Level-2A only | 4 MB |
| `data/weather/pusztaszabolcs_weather_daily.csv` | daily record of the station nearest to SZ-24 (15.3 km) | 0.3 MB |
| `data/field/SZ_24_EOV.*` | SZ-24 boundary polygon (EOV) | <2 KB |

The 81 GB of raw Sentinel-2 GeoTIFFs are **not** committed; regenerate them with
`scripts/download_ndmi.py` + `scripts/preprocess.py` (see **Refreshing the data**).

## Reproduce the results

Everything below runs from the shipped `data/` (no raw rasters needed):

```bash
# All training runs of the paper (Git Bash, GPU; about 12 h on an 8 GB laptop GPU)
#   -> artifacts/models/seeds/<design>/seed1..5/
bash scripts/run_seeds.sh        # eight single-field designs, 5 seeds each
bash scripts/run_transfer.sh     # pooled training on both fields and transfer

# Summaries, ensembles, paired tests, change skill -> results/seeds/ (tf210 env)
python tools/aggregate_seeds.py
python tools/change_skill.py

# Figures + data analyses for the paper (regenerates into the WREN-Journal repo; tf210 env)
python tools/extended_analysis.py
python tools/make_figures.py
```

`scripts/train_cv.py` evaluates persistence and climatology baselines against the
U-Net–LSTM, the ConvLSTM, the spatiotemporal transformer and the residual U-Net–LSTM
(`unet_lstm_res`: predicts the change from the last image and also receives the
revisit gap; `unet_lstm_res_nogap`: the same without the gap), with weather + season
conditioning, reporting masked MAE/PSNR/SSIM per fold. Options used for the
experiments: `--split random` (shuffled sample folds, the leaky design), `--loss filled`
(no mask in the loss), `--no-weather` (season only), `--seed`, and
`--cache/--weather-csv/--station` for the second field. Missing weather readings are
filled with the mean of the training samples of the fold, in every segment. The
residual models keep their untrained state (exact persistence) if no epoch improves
the validation loss. `scripts/train_multi.py` trains on both fields together or on one
field and tests on the other, with each field's own folds and a common date cutoff.

Each run saves, per fold and model, the full Keras training history (loss and every
metric per epoch), best epoch, training time and parameter count (`cv_results.json`),
and the test predictions with dates, weather inputs, revisit gaps and per-sample errors
(`predictions_fold*.npz`). See `results/README.md` for what is kept in the repository.

**GPU:** the `tf210` env sees the GPU only if its `Library/bin` is on `PATH`
(the run scripts set it). Without it TensorFlow silently falls back to CPU.

**Another Windows GPU machine:** `scripts/setup_gpu_env.ps1` builds a conda env `wren` with the
versions used for the paper (Python 3.10, TensorFlow 2.10.1, CUDA 11.2, cuDNN 8.1, pinned
packages) and checks that TensorFlow sees the GPU. Point the run scripts at it with
`WREN_ENV=/c/Users/<user>/anaconda3/envs/wren` (Git Bash). TensorFlow 2.10 needs an NVIDIA
driver that supports CUDA 11.2.

## Usage

```bash
# 1) (optional) re-cache the cropped-to-field NDMI stack from raw GeoTIFFs
python scripts/preprocess.py --out data/ndmi/ndmi_csolnok_l2a.npz

# 2) open the pipeline notebook and run top to bottom
jupyter notebook notebooks/WREN_pipeline.ipynb
```

Or from Python:

```python
from wren import config as C, preprocessing as pp, datasets, models

cfg = C.Config.load()
items = pp.process_folder(cfg.paths.ndmi_folder, cfg.paths.shapefile)
X, y, w = datasets.make_ndmi_sequences(items, sequence_length=3)
model = models.compile_unet_lstm(models.build_unet_lstm(X.shape[1:]))
model.fit(X, y, sample_weight=w, epochs=10, validation_split=0.2)
```

## Refreshing the data

Both input series can be brought up to date with self-contained scripts (no
credentials, append-only — existing data is never rewritten):

```bash
# NDMI scenes (Sentinel-2 L2A via Microsoft Planetary Computer, cloud < 20%)
python scripts/download_ndmi.py --start 2024-11-11 --end 2026-12-09

# Weather/soil daily means (Csolnok station, Hungarian drought-monitoring API).
# Resumes from the day after the station's last row in the pivoted CSV.
python scripts/download_weather.py --station Csolnok --todate 2026-12-31
```

`download_weather.py` pulls the four variables WREN uses — air temperature,
relative humidity, and soil temperature/moisture at 10 cm — from the documented
`api.php` endpoint (`getvariables` / `getstations` / `getmeas`), collapses the
hourly readings to a daily mean (reproducing the original dataset exactly), and
appends only new days to `pivoted_all_data.csv`. The variable ids and station
coordinates are resolved from the API at runtime, not hardcoded. (The historical
export contains some duplicate daily rows per station; `weather.daily_means`
collapses them by group-mean, so they do not affect training.)

## Trained models

Train both forecasters with early stopping and save the best weights:

```bash
python scripts/train_and_save.py    # -> artifacts/models/ (git-ignored)
```

This writes `unet_lstm.weights.h5`, `image_transformer.weights.h5`, a full
`SavedModel` per model (best effort), and `manifest.json` (architecture args +
validation metrics). Reload weights by rebuilding the architecture:

```python
from wren import models
m = models.build_image_transformer((3, 128, 112, 1), 1, aux_dim=6)
m.load_weights("artifacts/models/image_transformer.weights.h5")
```

Model files are large (the U-Net is ~67M params) and stay out of git; re-run the
script to regenerate them.

## Notes

- Rasters and the field shapefile use the Hungarian EOV CRS (**EPSG:23700**).
  The `Hatar_73_tomb` shapefile ships without a `.prj`; the loader assigns the
  CRS explicitly.
- NDMI filenames encode the acquisition date in the third underscore-separated
  token (`S2A_MSIL1C_20210308T095031_..._NDMI.tif`); the pipeline parses it to
  order the time series and match weather records.

## Contributing / continuing the work

The repo is self-contained — code, the reproducible dataset, and the scripts that
regenerate or extend both data sources — so a collaborator can clone, install,
and reproduce the paper's numbers immediately, then build on them. Good entry
points:

- **Extend the record.** `scripts/download_ndmi.py` and `scripts/download_weather.py`
  are append-only and resume from what is already present, so re-running them
  pulls only new scenes/days from the open sources.
- **Add a forecaster.** Add a `build_*` function in `wren/models.py` (output shape
  `(H, W, 1)`, optional `aux_dim`), then add its name to `scripts/train_cv.py`'s
  `--models`; walk-forward CV and the baselines come for free.
- **Change the evaluation.** `wren/evaluation.py` holds the fold logic and the
  masked metrics; the folds are leakage-safe (sequences built within each
  segment).

Please open an issue or pull request. New results should be reported with the
walk-forward CV protocol (mean ± std over folds) against the persistence and
climatology baselines, so they stay comparable with the paper.
