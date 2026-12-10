# WREN — Water Resource & NDMI Modelling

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
cp config.example.yaml config.yaml   # then edit the paths in config.yaml
```

The input data (NDMI GeoTIFFs, the field shapefile, the sensor CSV) lives
**outside** the repo and is git-ignored; point `config.yaml` at it.

## Usage

```bash
# 1) cache the cropped-to-field NDMI stack
python scripts/preprocess.py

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
