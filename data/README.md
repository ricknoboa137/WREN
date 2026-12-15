# WREN data

Everything needed to reproduce the results ships here. The heavy raw inputs (the
81 GB of full Sentinel-2 GeoTIFFs) are **not** committed — instead we provide the
small processed artifacts the models actually consume, plus the scripts that
regenerate the raw data from the open sources.

```
data/
  ndmi/ndmi_csolnok_l2a.npz      # field A: 251 field-cropped NDMI scenes, Sentinel-2 L2A (model input)
  ndmi/ndmi_csolnok_l2a_manifest.csv  # every candidate scene of field A, kept or rejected, with cloud scores
  ndmi/ndmi_266.npz              # earlier field A record from mixed sources (kept for comparison, not used)
  weather/csolnok_weather_daily.csv   # daily station record for the field
  field/Hatar_73_tomb.{shp,shx,dbf}   # field boundary polygon (EOV)
  field/hungary_administrative_boundaries_national_polygon.*   # national boundary, study-area inset only
  ndmi/ndmi_sz24.npz             # second field (SZ-24): 274 NDMI scenes
  weather/pusztaszabolcs_weather_daily.csv   # station nearest to SZ-24
  field/SZ_24_EOV.*              # SZ-24 boundary polygon (EOV)
```

All of these are referenced by default in `wren/config.py`, so a fresh checkout
runs out of the box (no `config.yaml` needed).

## `ndmi/ndmi_csolnok_l2a.npz` (field A)

The cropped-to-field NDMI stack, i.e. the exact input to the forecasters, cached
by `scripts/preprocess.py`. Arrays:

- `ndmi` — `(251, 128, 112)` float32. NDMI = (B08 − B11)/(B08 + B11) on Sentinel-2
  Level-2A surface reflectance; pixels outside the field polygon are `NaN` (the explicit
  null that the project is built around). Range elsewhere is [−1, 1].
- `valid_mask` — `(251, 128, 112)` bool. True for the 5331 in-field pixels.
- `dates` — `(251, 3)` int `(year, month, day)`, chronological.

Scenes span **2021-01-09 → 2026-11-24**. Grid: Hungarian EOV (EPSG:23700), 10 m.
All scenes come from Microsoft Planetary Computer (Sentinel-2 L2A) with the same rules
as field B: scene cloud cover < 20 % and the field at least 80 % clear by the Scene
Classification Layer; the BOA offset of processing baseline 04.00 is read from each
product's metadata and removed. Of 307 candidate dates, 251 were kept
(`ndmi_csolnok_l2a_manifest.csv`). Regenerate with:

```bash
python scripts/download_ndmi.py --shapefile data/field/Hatar_73_tomb.shp \
    --existing <empty folder> --out <raw folder> --start 2021-01-01 --end 2026-12-10
python scripts/preprocess.py --ndmi-folder <raw folder> --out data/ndmi/ndmi_csolnok_l2a.npz
```

### Earlier record: `ndmi/ndmi_266.npz`

The first version of the study used 266 scenes from two sources: 166 scenes
(2021-02-01 → 2024-11-09) downloaded as NDMI GeoTIFFs from the Hungarian FIR portal
(https://fir.gov.hu), 91 at Level-1C and 75 at Level-2A, selected by hand, and 100 L2A
scenes from Planetary Computer from 2024-11-11 on. It is kept for comparison only; the
results obtained with it are in `results/mixed_sources_v1/`.

## `weather/csolnok_weather_daily.csv`

Daily station record for the Csolnok drought-monitoring station (the one over the
field), pivoted wide, one row per day. Columns:

`station_id, station_name, timestamp, year, month, day, station_eovx,
station_eovy, air_temperature, relative_humidity, soil_temperature, soil_moisture`

- `air_temperature` (°C), `relative_humidity` (%), `soil_temperature` (°C, 10 cm),
  `soil_moisture` (V/V %, 10 cm). Each value is the mean of that day's 24 hourly
  readings. Coverage **2020-10-02 → 2026-12-09**.
- Source: Hungarian drought-monitoring network
  (`https://aszalymonitoring.vizugy.hu`, free, no account). The historical export
  contains a few duplicate daily rows; `wren.weather.daily_means` collapses them
  by group-mean, so they do not affect training.

Regenerate / extend with:

```bash
python scripts/download_weather.py --station Csolnok --todate 2026-12-31 \
    --csv data/weather/csolnok_weather_daily.csv
```

## `field/Hatar_73_tomb.*`

The 53 ha field boundary near Csolnok, Hungary, as an ESRI shapefile in EOV
(EPSG:23700). The `.prj` is absent by design; the code assigns the CRS
(`wren.preprocessing.load_field`).

## `field/hungary_administrative_boundaries_national_polygon.*`

The national boundary of Hungary, used only to draw the location inset of the
study-area figure (`tools/extended_analysis.py`). It must sit next to the field
shapefile.

## Second field: SZ-24 (Seregélyes)

`field/SZ_24_EOV.*` is the 36.9 ha boundary of field SZ-24 near Seregélyes, 65 km
south of the Csolnok field, in EOV with a `.prj`. All 274 scenes (2021-01-09 to
2026-11-24) come from the Microsoft Planetary Computer with the same rules as the
later Csolnok scenes (scene cloud < 20%, field at least 80% clear by SCL, BOA offset
removed), so the record is Level-2A only. Regenerate with:

```bash
python scripts/download_ndmi.py --shapefile data/field/SZ_24_EOV.shp \
    --existing <empty folder> --out <raw folder> --start 2021-01-01 --end 2026-12-10
python scripts/preprocess.py --ndmi-folder <raw folder> \
    --shapefile data/field/SZ_24_EOV.shp --out data/ndmi/ndmi_sz24.npz
```

`weather/pusztaszabolcs_weather_daily.csv` is the Pusztaszabolcs station of the same
drought-monitoring network, the nearest one to SZ-24 (15.3 km), 2020-10-29 to
2026-12-10. Regenerate with `scripts/download_weather.py --station Pusztaszabolcs
--fromdate 2020-10-01 --csv <new csv with the header row>`.

## Extra station variables: `weather/*_extra_daily.csv`

`csolnok_extra_daily.csv` and `pusztaszabolcs_extra_daily.csv` (2020-10-01 to 2026-12-13, one
row per day) add, from the same drought-monitoring network: daily precipitation (sum of the
hourly record; empty on days with fewer than 20 hourly readings), soil moisture at 20, 30, 45,
60 and 75 cm, the network's drought index, and the soil water deficit at 35 and 80 cm.
`wren.weather.load_daily_table` joins them to the daily station file. Regenerate with
`scripts/download_extra_weather.py --station <name> --out <csv>`.

## Licensing / provenance

Sentinel-2 imagery is Copernicus open data. The weather data are published freely
by the Hungarian drought-monitoring service. The field polygon is provided by the
authors for this study. Please cite the WREN paper (see the top-level `README.md`)
if you use these data.
