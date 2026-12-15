"""Data-driven analyses for the extended WREN manuscript (no model training).

Everything here is computed directly from the NDMI rasters, the field polygon and the
station records, so the numbers are deterministic and the forecasters' results in the
paper (Table 2) are untouched.

Usage (from the repo root, project env with TensorFlow for the SSIM):
    python tools/extended_analysis.py

Writes vector figures and ``extended_results.json`` into the figures/ folder of the
paper repository (WREN-Journal), next to the figures made by make_figures.py.
"""
from __future__ import annotations

import datetime
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from make_figures import FIGDIR, save, load_pipeline  # noqa: E402
from wren import config as C, datasets, preprocessing as pp, waterstress  # noqa: E402

R = 2.0  # NDMI dynamic range
RESULTS = {}


# ------------------------------------------------------------------ helpers
def metrics(y, p, m):
    """Masked MAE, PSNR and SSIM, computed as in the paper (Section 2.5)."""
    from wren.evaluation import masked_ssim
    mae = float(np.abs(p - y)[m].mean())
    ps = []
    for i in range(len(y)):
        mse = float(((p[i] - y[i])[m[i]] ** 2).mean())
        ps.append(10 * np.log10(R ** 2 / mse) if mse > 1e-10 else 100.0)
    ssim = float(np.mean([masked_ssim(y[i], p[i], m[i], R=R) for i in range(len(y))]))
    return {"mae": round(mae, 4), "psnr": round(float(np.mean(ps)), 2), "ssim": round(ssim, 4)}


def per_sample_mae(y, p, m):
    return np.array([np.abs(p[i] - y[i])[m[i]].mean() for i in range(len(y))])


def date_of(it):
    return datetime.date(it["year"], it["month"], it["day"])


def kappa(a, b, k=3):
    cm = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            cm[i, j] = np.sum((a == i) & (b == j))
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return float(po), float((po - pe) / (1 - pe)), cm


def boxplot(ax, data, labels):
    """Box plot with category labels (works with old and new Matplotlib)."""
    ax.boxplot(data)
    ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels)


def season(month):
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA"}.get(month, "SON")


# ------------------------------------------------------------------ main
def main():
    from sklearn.model_selection import train_test_split
    cfg, items, df, daily, cols = load_pipeline()
    n_img = len(items)
    dates = [date_of(it) for it in items]
    levels = [os.path.basename(it["filepath"]).split("_")[1][3:] for it in items]   # L1C / L2A
    stack = np.stack([it["ndmi"] for it in items])            # (T,H,W), NaN outside
    valid = ~np.isnan(stack)

    # ---------------------------------------------------------- data inventory
    gaps = np.diff([d.toordinal() for d in dates])
    bnd = pp.load_field(cfg.paths.shapefile)
    geom = bnd.geometry.iloc[0]
    cen = bnd.to_crs("EPSG:4326").geometry.iloc[0].centroid
    st = df[df.station_name == cfg.station_name]
    st_x, st_y = float(st.station_eovx.iloc[0]), float(st.station_eovy.iloc[0])
    # EOV: station_eovy is the easting, station_eovx the northing
    dist_km = float(np.hypot(geom.centroid.x - st_y, geom.centroid.y - st_x) / 1000)
    sd = daily[daily.station_name == cfg.station_name]
    in_field = valid.sum(axis=(1, 2))
    RESULTS["inventory"] = {
        "n_scenes": n_img, "first": str(dates[0]), "last": str(dates[-1]),
        "per_year": {str(y): int(sum(d.year == y for d in dates)) for y in sorted({d.year for d in dates})},
        "per_level": {lv: int(levels.count(lv)) for lv in sorted(set(levels))},
        "per_month": {str(mn): int(sum(d.month == mn for d in dates)) for mn in range(1, 13)},
        "gap_days": {"median": float(np.median(gaps)), "mean": round(float(gaps.mean()), 1),
                     "p90": float(np.percentile(gaps, 90)), "max": int(gaps.max()),
                     "share_le_5": round(float((gaps <= 5).mean()), 3),
                     "share_gt_30": round(float((gaps > 30).mean()), 3)},
        "field_area_ha": round(geom.area / 1e4, 2), "field_perimeter_m": round(geom.length, 0),
        "centroid_lat": round(cen.y, 4), "centroid_lon": round(cen.x, 4),
        "station_distance_km": round(dist_km, 2),
        "station_days": int(len(sd)), "station_first": f"{int(sd.year.min())}",
        "in_field_pixels_median": int(np.median(in_field)),
        "in_field_pixels_min": int(in_field.min()), "in_field_pixels_max": int(in_field.max()),
        "window_pixels": int(stack[0].size),
    }

    # Figure: study area (Hungary inset, field polygon over one scene, station)
    import geopandas as gpd
    import rasterio
    from rasterio.plot import plotting_extent
    hu_path = os.path.join(os.path.dirname(cfg.paths.shapefile),
                           "hungary_administrative_boundaries_national_polygon.shp")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1], "wspace": 0.35})
    if not os.path.exists(hu_path):
        raise FileNotFoundError(f"national boundary for the study-area inset not found: {hu_path}")
    hu = gpd.read_file(hu_path)
    hu = hu.to_crs("EPSG:23700") if hu.crs is not None else hu.set_crs("EPSG:4326").to_crs("EPSG:23700")
    hu.boundary.plot(ax=ax[0], color="k", lw=0.8)
    ax[0].plot(geom.centroid.x, geom.centroid.y, marker="*", color="#d62728", ms=14)
    ax[0].annotate("A", (geom.centroid.x, geom.centroid.y), xytext=(6, 4), textcoords="offset points", fontsize=10)
    fb = gpd.read_file(os.path.join(os.path.dirname(cfg.paths.shapefile), "SZ_24_EOV.shp"))
    geom_b = (fb.set_crs("EPSG:23700") if fb.crs is None else fb.to_crs("EPSG:23700")).geometry.union_all()
    cb = geom_b.centroid
    ax[0].plot(cb.x, cb.y, marker="*", color="#d62728", ms=14)
    ax[0].annotate("B", (cb.x, cb.y), xytext=(6, -10), textcoords="offset points", fontsize=10)
    RESULTS["field_b_distance_km"] = round(float(np.hypot(cb.x - geom.centroid.x, cb.y - geom.centroid.y)) / 1000, 1)
    ax[0].set_title("Location in Hungary", fontsize=10); ax[0].set_xticks([]); ax[0].set_yticks([])
    ax[0].set_aspect("equal")
    # one scene per field on the same date (2021-05-04), stored in the repository
    scene_dir = os.path.join(os.path.dirname(os.path.dirname(cfg.paths.shapefile)), "ndmi", "study_area")
    for j, (name, g, color) in enumerate([("A", geom, "#d62728"), ("B", geom_b, "#d62728")], start=1):
        with rasterio.open(os.path.join(scene_dir, f"field_{name}_20210504.tif")) as src:
            arr = src.read(1, masked=True).filled(np.nan)
            ext = plotting_extent(src)
        im = ax[j].imshow(arr, cmap="winter", vmin=-0.4, vmax=0.6, extent=ext)
        gpd.GeoSeries([g]).boundary.plot(ax=ax[j], color=color, lw=1.8)
        if name == "A":
            ax[j].plot(st_y, st_x, marker="^", color="#ff7f0e", mec="k", ms=10, ls="", label="Weather station")
            ax[j].legend(loc="lower left", fontsize=8)
        else:
            # the Pusztaszabolcs station lies outside the scene: mark it on the panel edge in its
            # direction from the field centroid, with its distance
            import pandas as _pd
            sb = _pd.read_csv(os.path.join(os.path.dirname(cfg.paths.weather_csv), "pusztaszabolcs_weather_daily.csv"),
                             nrows=1)
            sbx, sby = float(sb.station_eovy.iloc[0]), float(sb.station_eovx.iloc[0])   # easting, northing
            dkm = float(np.hypot(sbx - cb.x, sby - cb.y)) / 1000
            RESULTS["field_b_station_km"] = round(dkm, 1)
            ux, uy = (sbx - cb.x) / (dkm * 1000), (sby - cb.y) / (dkm * 1000)
            hx, hy = 0.44 * (ext[1] - ext[0]), 0.44 * (ext[3] - ext[2])     # stay inside the frame
            t = min(hx / abs(ux) if ux else np.inf, hy / abs(uy) if uy else np.inf)
            mx, my = (ext[0] + ext[1]) / 2 + t * ux, (ext[2] + ext[3]) / 2 + t * uy
            ax[j].plot(mx, my, marker="^", color="#ff7f0e", mec="k", ms=10, ls="",
                       label=f"Weather station\n({dkm:.1f} km away)")
            ax[j].annotate("", xy=(mx, my), xytext=(cb.x, cb.y),
                           arrowprops=dict(arrowstyle="-|>", color="#ff7f0e", lw=1.2, ls="--"))
            ax[j].legend(loc="lower left", fontsize=8)
        ax[j].set_xlim(ext[0], ext[1]); ax[j].set_ylim(ext[2], ext[3])
        ax[j].set_title(f"Field {name} on NDMI (2021-05-04)", fontsize=10)
        ax[j].set_xlabel("EOV easting (m)")
        ax[j].ticklabel_format(style="plain", useOffset=False); ax[j].tick_params(labelsize=7)
        ax[j].xaxis.set_major_locator(plt.MaxNLocator(4))
    ax[1].set_ylabel("EOV northing (m)")
    fig.colorbar(im, ax=ax[1:], shrink=0.8, label="NDMI")
    save(fig, "fig_study_area.pdf")

    # ---------------------------------------------------------- field statistics
    fmean = np.array([np.nanmean(s) for s in stack])
    fq25 = np.array([np.nanpercentile(s, 25) for s in stack])
    fq75 = np.array([np.nanpercentile(s, 75) for s in stack])
    fstd = np.array([np.nanstd(s) for s in stack])
    months = np.array([d.month for d in dates])
    RESULTS["ndmi"] = {
        "field_mean_min": round(float(fmean.min()), 3), "field_mean_max": round(float(fmean.max()), 3),
        "field_mean_all": round(float(fmean.mean()), 3),
        "within_field_std_median": round(float(np.median(fstd)), 3),
        "monthly_median": {str(mn): round(float(np.median(fmean[months == mn])), 3) for mn in range(1, 13)},
    }
    # lag-1 behavior of the field mean
    dmean = np.diff(fmean)
    RESULTS["ndmi"]["lag1_corr_field_mean"] = round(float(np.corrcoef(fmean[:-1], fmean[1:])[0, 1]), 3)
    RESULTS["ndmi"]["abs_change_median"] = round(float(np.median(np.abs(dmean))), 3)

    # Figure: field-mean time series with station soil moisture and air temperature
    import pandas as pd
    sdd = sd.copy()
    sdd["date"] = pd.to_datetime(sdd[["year", "month", "day"]])
    sdd = sdd.sort_values("date")
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True,
                           gridspec_kw={"height_ratios": [1.4, 1]})
    dts = pd.to_datetime(dates)
    ax[0].fill_between(dts, fq25, fq75, color="#1f77b4", alpha=0.2, label="interquartile range")
    ax[0].plot(dts, fmean, color="#1f77b4", lw=1)
    ax[0].scatter(dts, fmean, s=12, marker="o", color="#1f77b4", label="field mean")
    ax[0].axhline(0.0, color="#8c510a", lw=0.8, ls="--")
    ax[0].axhline(0.2, color="#1a9850", lw=0.8, ls="--")
    ax[0].set_ylabel("Field NDMI")
    ax[0].legend(loc="lower left", fontsize=8, ncol=3)
    ax[0].grid(alpha=0.3)
    ax[1].plot(sdd.date, sdd.soil_moisture, color="#2ca02c", lw=0.8)
    ax[1].set_ylabel("Soil moisture (% vol.)", color="#2ca02c")
    a2 = ax[1].twinx()
    a2.plot(sdd.date, sdd.air_temperature, color="#ff7f0e", lw=0.6, alpha=0.8)
    a2.set_ylabel("Air temperature (°C)", color="#ff7f0e")
    ax[1].grid(alpha=0.3)
    save(fig, "fig_timeseries.pdf")

    # Figure: monthly distribution of field-mean NDMI + scenes per year
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    boxplot(ax[0], [fmean[months == mn] for mn in range(1, 13)], [str(mn) for mn in range(1, 13)])
    ax[0].axhline(0.0, color="#8c510a", lw=0.8, ls="--"); ax[0].axhline(0.2, color="#1a9850", lw=0.8, ls="--")
    ax[0].set_xlabel("Month"); ax[0].set_ylabel("Field NDMI"); ax[0].grid(alpha=0.3)
    yrs = sorted({d.year for d in dates})
    ax[1].bar([str(y) for y in yrs], [sum(d.year == y for d in dates) for y in yrs], color="#1f77b4")
    ax[1].set_ylabel("Scenes"); ax[1].grid(alpha=0.3, axis="y")
    save(fig, "fig_monthly.pdf")

    # Figure: per-pixel temporal mean, standard deviation, and persistence error
    tmean = np.nanmean(stack, axis=0)
    tstd = np.nanstd(stack, axis=0)
    pe = np.abs(stack[1:] - stack[:-1])
    pmae = np.nanmean(pe, axis=0)
    fieldpx = valid.mean(axis=0) > 0.5
    for a in (tmean, tstd, pmae):
        a[~fieldpx] = np.nan
    RESULTS["spatial"] = {
        "pixel_temporal_std_median": round(float(np.nanmedian(tstd)), 3),
        "pixel_temporal_std_p95": round(float(np.nanpercentile(tstd, 95)), 3),
        "pixel_persistence_mae_p5": round(float(np.nanpercentile(pmae, 5)), 3),
        "pixel_persistence_mae_p95": round(float(np.nanpercentile(pmae, 95)), 3),
        "corr_std_vs_persistence_mae": round(float(np.corrcoef(tstd[fieldpx], pmae[fieldpx])[0, 1]), 3),
    }
    fig, ax = plt.subplots(1, 3, figsize=(11, 4))
    for a, img, t, cm in zip(ax, [tmean, tstd, pmae],
                             ["Temporal mean NDMI", "Temporal std of NDMI", "Mean |NDMI change| (persistence error)"],
                             ["winter", "magma", "magma"]):
        im = a.imshow(img, cmap=cm)
        a.set_title(t, fontsize=9); a.set_xticks([]); a.set_yticks([])
        fig.colorbar(im, ax=a, shrink=0.75)
    save(fig, "fig_spatial_stats.pdf")

    # ---------------------------------------------------------- sequences and split
    X, aux, y, w, _ = datasets.make_conditioned_sequences(items, daily, cfg.station_name,
                                                          sequence_length=cfg.sequence_length)
    S = cfg.sequence_length
    N = len(X)
    idx = np.arange(N)
    tr, va = train_test_split(idx, test_size=0.2, random_state=42)
    m = w.astype(bool)
    yy = y[..., 0]
    # NaN-aware inputs (raw stack) for the baselines
    seq_raw = np.stack([stack[i:i + S] for i in range(N)])         # (N,S,H,W)
    last = X[:, -1, ..., 0]                                         # persistence as in the paper (null -> 0)

    def nanfill(a, fb):
        return np.where(np.isnan(a), fb, a).astype("float32")

    from wren.evaluation import walk_forward_folds
    folds = walk_forward_folds(len(items), n_folds=4, initial_frac=0.5, val_items=24)
    fold_test = [np.arange(f["test"][0], f["test"][1] - S) for f in folds]      # sample indices
    fold_train = [np.arange(f["train"][0], f["train"][1] - S) for f in folds]
    doy_t = np.array([date_of(items[i + S]).timetuple().tm_yday for i in range(N)])

    with np.errstate(all="ignore"):
        mean3 = nanfill(np.nanmean(seq_raw, axis=1), last)
        prev = nanfill(seq_raw[:, -2], last)
        linex = np.clip(2 * last - prev, -1, 1)
        fmlast = np.array([np.nanmean(seq_raw[k, -1]) for k in range(N)])
        flat = np.where(m, fmlast[:, None, None], 0.0).astype("float32")
        # climatologies from the training targets of each fold (as in train_cv.py)
        climimg = np.zeros_like(last); seas = np.zeros_like(last); damped = np.zeros_like(last)
        RESULTS["damped_persistence_phi"] = []
        for trs, tes in zip(fold_train, fold_test):
            clim = yy[trs].mean(axis=0)
            climimg[tes] = clim
            # damped persistence: clim + phi (last - clim), phi fitted on the training samples
            a1, a0 = (yy[trs] - clim)[m[trs]], (last[trs] - clim)[m[trs]]
            phi = float(np.sum(a1 * a0) / np.sum(a0 ** 2))
            RESULTS["damped_persistence_phi"].append(round(phi, 3))
            damped[tes] = clim + phi * (last[tes] - clim)
            for k in tes:
                dd = np.abs(doy_t[trs] - doy_t[k]); dd = np.minimum(dd, 365 - dd)
                sel = trs[dd <= 30]
                seas[k] = yy[sel].mean(axis=0) if len(sel) else clim

    base = {"Persistence (last image)": last, "Mean of the last three images": mean3,
            "Linear extrapolation": linex, "Damped persistence": damped, "Field-mean persistence": flat,
            "Training climatology": climimg, "Seasonal climatology (±30 days)": seas}

    def fold_mean(fn):
        """Mean and standard deviation over the four walk-forward test folds."""
        vals = [fn(tes) for tes in fold_test]
        out = {}
        for key in vals[0]:
            arr = np.array([v[key] for v in vals], dtype=float)
            out[key] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4)}
        return out

    RESULTS["walk_forward_test_samples"] = [int(len(x)) for x in fold_test]
    RESULTS["baselines_walk_forward"] = {k: fold_mean(lambda tes, v=v: metrics(yy[tes], v[tes], m[tes]))
                                         for k, v in base.items()}
    RESULTS["baselines_all"] = {k: metrics(yy, v, m) for k, v in base.items()
                                if not k.startswith(("Training", "Seasonal", "Damped"))}

    # chronological split: last 20% of the sequences as validation
    cut = int(round(0.8 * N))
    trc, vac = idx[:cut], idx[cut:]
    climc = nanfill(np.nanmean(stack[[i + S for i in trc]], axis=0), 0.0)
    RESULTS["chronological"] = {
        "n_val": int(len(vac)), "val_first": str(date_of(items[vac[0] + S])),
        "Persistence (last image)": metrics(yy[vac], last[vac], m[vac]),
        "Training climatology": metrics(yy[vac], np.broadcast_to(climc, last.shape)[vac], m[vac]),
    }
    # overlap between random train and validation sets
    tgt_val = {i + S for i in va}
    inputs_train = {i + j for i in tr for j in range(S)}
    RESULTS["split_overlap"] = {
        "val_targets_seen_as_train_inputs": int(len(tgt_val & inputs_train)), "n_val": int(len(va))}

    # ---------------------------------------------------------- masking ablation
    full = np.ones_like(m)
    abl = {}
    for name, pred in [("Persistence (last image)", last), ("Training climatology", climimg)]:
        r = {"masked": fold_mean(lambda tes: metrics(yy[tes], pred[tes], m[tes]))}
        for fill in (0.0, 1.0):
            r[f"fill_{fill:g}"] = fold_mean(lambda tes, fill=fill: metrics(
                np.where(m[tes], yy[tes], fill), np.where(m[tes], pred[tes], fill), full[tes]))
        abl[name] = r
    RESULTS["masking_ablation"] = abl

    # ---------------------------------------------------------- error vs gap and season
    pmae_s = per_sample_mae(yy, last, m)
    gap_t = np.array([(date_of(items[i + S]) - date_of(items[i + S - 1])).days for i in range(N)])
    mon_t = np.array([items[i + S]["month"] for i in range(N)])
    from scipy.stats import spearmanr
    rho, pval = spearmanr(gap_t, pmae_s)
    seas_lbl = np.array([season(mn) for mn in mon_t])
    RESULTS["persistence_error"] = {
        "spearman_gap": round(float(rho), 3), "spearman_p": float(f"{pval:.2g}"),
        "mae_gap_le_5": round(float(pmae_s[gap_t <= 5].mean()), 4), "n_gap_le_5": int((gap_t <= 5).sum()),
        "mae_gap_6_15": round(float(pmae_s[(gap_t > 5) & (gap_t <= 15)].mean()), 4),
        "n_gap_6_15": int(((gap_t > 5) & (gap_t <= 15)).sum()),
        "mae_gap_gt_15": round(float(pmae_s[gap_t > 15].mean()), 4), "n_gap_gt_15": int((gap_t > 15).sum()),
        "by_season": {s: {"mae": round(float(pmae_s[seas_lbl == s].mean()), 4), "n": int((seas_lbl == s).sum())}
                      for s in ["DJF", "MAM", "JJA", "SON"]},
    }
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].scatter(gap_t, pmae_s, s=12, alpha=0.7, edgecolor="k", linewidth=0.3)
    ax[0].set_xlabel("Days between last input and target"); ax[0].set_ylabel("Persistence MAE")
    ax[0].set_title(f"Spearman ρ = {rho:.2f}", fontsize=9); ax[0].grid(alpha=0.3)
    order = ["DJF", "MAM", "JJA", "SON"]
    boxplot(ax[1], [pmae_s[seas_lbl == s] for s in order], order)
    ax[1].set_ylabel("Persistence MAE"); ax[1].set_xlabel("Season of target"); ax[1].grid(alpha=0.3)
    save(fig, "fig_persistence_error.pdf")

    # ---------------------------------------------------------- water-stress analyses
    th = C.WATER_STRESS_THRESHOLDS
    fr = np.array([[np.mean(np.digitize(s[~np.isnan(s)], th) == k) for k in range(3)] for s in stack])
    RESULTS["stress"] = {
        "mean_fraction": {lbl: round(float(fr[:, k].mean()), 3) for k, lbl in enumerate(C.WATER_STRESS_LABELS)},
        "scenes_majority_drought": int((fr[:, 0] > 0.5).sum()),
        "scenes_majority_healthy": int((fr[:, 2] > 0.5).sum()),
        "summer_drought_fraction_by_year": {
            str(yv): round(float(fr[[i for i, d in enumerate(dates) if d.year == yv and d.month in (6, 7, 8)], 0].mean()), 3)
            for yv in yrs},
    }
    # (a) one stacked bar per scene, no interpolation across revisit gaps;
    # (b) mean fractions per meteorological season (December counted with the following winter)
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.4), gridspec_kw={"height_ratios": [1, 1.1], "hspace": 0.55})
    bottom = np.zeros(len(dts))
    for k in range(3):
        ax[0].bar(dts, fr[:, k], bottom=bottom, width=4, color=C.WATER_STRESS_COLORS[k],
                  label=C.WATER_STRESS_LABELS[k], linewidth=0)
        bottom += fr[:, k]
    for yv in yrs[1:]:
        ax[0].axvline(pd.Timestamp(yv, 1, 1), color="0.3", lw=0.8, ls=":")
    ax[0].set_ylim(0, 1); ax[0].set_ylabel("Fraction of field")
    # start at 1 January of the first year so that its year tick is drawn
    ax[0].set_xlim(min(dts.min(), pd.Timestamp(dts.min().year, 1, 1)) - pd.Timedelta(days=6),
                   dts.max() + pd.Timedelta(days=6))
    ax[0].set_title("(a) Individual scenes", loc="left")
    ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False)

    seas_of = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
               6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    syear = np.array([d.year + (1 if d.month == 12 else 0) for d in dates])
    sname = np.array([seas_of[d.month] for d in dates])
    groups, x, ticks = [], 0.0, []
    for yv in sorted(set(syear)):
        for s in ["DJF", "MAM", "JJA", "SON"]:
            sel = (syear == yv) & (sname == s)
            if sel.any():
                groups.append((x, yv, s, fr[sel].mean(axis=0), int(sel.sum())))
            x += 1
        x += 0.8
    xs = np.array([g[0] for g in groups]); vals = np.array([g[3] for g in groups])
    bottom = np.zeros(len(groups))
    for k in range(3):
        ax[1].bar(xs, vals[:, k], bottom=bottom, width=0.85, color=C.WATER_STRESS_COLORS[k], linewidth=0)
        bottom += vals[:, k]
    for g in groups:
        ax[1].text(g[0], 1.02, str(g[4]), ha="center", va="bottom", fontsize=6.5)
    ax[1].set_xticks(xs); ax[1].set_xticklabels([g[2] for g in groups], fontsize=6.5, rotation=90)
    for yv in sorted(set(syear)):
        xx = [g[0] for g in groups if g[1] == yv]
        ax[1].text(np.mean(xx), -0.24, str(yv), ha="center", va="top", fontsize=9, transform=ax[1].get_xaxis_transform())
    ax[1].set_ylim(0, 1.1); ax[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax[1].set_ylabel("Mean fraction of field")
    ax[1].set_title("(b) Seasonal means", loc="left", pad=14)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_stress_fractions.pdf")

    # agreement of the stress maps with the observed maps on the walk-forward test folds
    def agreement(yt, pr, mk):
        a = np.digitize(yt[mk], th); b = np.digitize(pr[mk], th)
        po, kp, _ = kappa(a, b)
        fe = np.mean([abs(np.mean(np.digitize(pr[i][mk[i]], th) == 0) - np.mean(np.digitize(yt[i][mk[i]], th) == 0))
                      for i in range(len(yt))])
        return {"overall_accuracy": po, "kappa": kp, "drought_fraction_abs_error": float(fe)}

    agree = {k: fold_mean(lambda tes, v=v: agreement(yy[tes], v[tes], m[tes])) for k, v in base.items()}
    # learned models: kappa per training seed (tools/aggregate_seeds.py), mean over seeds and folds
    seeds_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "seeds", "cv")
    learned = {"unet_lstm_res": "Residual U-Net--LSTM", "unet_lstm_res_nogap": "Residual U-Net--LSTM, no gap",
               "unet_lstm_v2": "U-Net--LSTM", "convlstm": "ConvLSTM", "image_transformer": "Image transformer"}
    pj = os.path.join(seeds_dir, "paired.json")
    if os.path.exists(pj):
        pv = json.load(open(pj))["paired_vs_persistence"]
        # the persistence kappa of the seed runs must equal the one computed here
        assert abs(pv["unet_lstm_res"]["stress_kappa"]["persistence"] - agree["Persistence (last image)"]["kappa"]["mean"]) < 2e-3
        for key, label in learned.items():
            agree[label] = {q: {"mean": pv[key][s]["mean"], "std": pv[key][s]["sd_folds"], "std_seeds": pv[key][s]["sd_seeds"]}
                            for q, s in (("overall_accuracy", "stress_accuracy"), ("kappa", "stress_kappa"),
                                         ("drought_fraction_abs_error", "drought_fraction_error"))}
    RESULTS["stress_agreement_walk_forward"] = agree

    # threshold sensitivity of the persistence stress maps (all sequences)
    sens = {}
    for t1, t2 in [(-0.1, 0.1), (0.0, 0.2), (0.1, 0.3)]:
        a = np.digitize(yy[m], (t1, t2)); b = np.digitize(last[m], (t1, t2))
        po, kp, _ = kappa(a, b)
        sens[f"{t1:g},{t2:g}"] = {"overall_accuracy": round(po, 3), "kappa": round(kp, 3),
                                   "observed_drought_fraction": round(float(np.mean(a == 0)), 3)}
    RESULTS["threshold_sensitivity"] = sens

    with open(os.path.join(FIGDIR, "extended_results.json"), "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh, indent=2, ensure_ascii=False)
    print(json.dumps(RESULTS, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
