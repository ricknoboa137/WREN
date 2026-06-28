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
  metrics.py              # masked MAE / PSNR / SSIM
  models.py               # U-Net-LSTM (NDMI forecast) + Transformer (soil pred.)
scripts/preprocess.py     # CLI: cache the cropped NDMI stack to .npz
notebooks/WREN_pipeline.ipynb   # clean end-to-end driver
config.example.yaml       # copy to config.yaml and set your paths
```

The two models:

- **U-Net-LSTM** — from a sequence of past NDMI images, forecast the next NDMI
  image (water-stress map for the "next state").
- **Transformer** — from a single NDMI image, predict the day's soil moisture
  and temperature at the station.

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

## Notes

- Rasters and the field shapefile use the Hungarian EOV CRS (**EPSG:23700**).
  The `Hatar_73_tomb` shapefile ships without a `.prj`; the loader assigns the
  CRS explicitly.
- NDMI filenames encode the acquisition date in the third underscore-separated
  token (`S2A_MSIL1C_20210308T095031_..._NDMI.tif`); the pipeline parses it to
  order the time series and match weather records.
