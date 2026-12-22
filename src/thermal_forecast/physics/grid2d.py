"""Vectorized 2D boundary-layer thermal fields for interactive map overlays."""

from __future__ import annotations

import base64
import datetime as dt
import io
import math
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

from thermal_forecast.ingest.meps import _find_name, _to_degc, _to_hpa, open_netcdf
from thermal_forecast.viz.maps import compute_convergence_1e4


def _magnus_dewpoint_c(t_c: np.ndarray, rh_frac: np.ndarray) -> np.ndarray:
    """Fast vectorized dewpoint (°C) from temperature (°C) and RH (0-1 fraction)."""
    rh_pct = np.clip(rh_frac * 100.0, 0.5, 100.0)
    a, b = 17.625, 243.04
    gamma = np.log(rh_pct / 100.0) + (a * t_c) / (b + t_c)
    return (b * gamma) / (a - gamma)


def _select_nearest_level_2d(field_3d: np.ndarray, coord_3d: np.ndarray, target: float) -> np.ndarray:
    """Pick field values at the vertical level closest to target for each (y, x) column."""
    idx = np.argmin(np.abs(coord_3d - target), axis=0)
    return np.take_along_axis(field_3d, idx[None, :, :], axis=0)[0]


CU_SKY_LABELS: dict[int, str] = {
    0: "No Thermals",
    1: "Blue / Dry",
    2: "Cumulus (XC)",
    3: "Spread-Out / OvC",
    4: "OD / Showers",
}
CU_SKY_COLORS: list[str] = ["#64748b", "#38bdf8", "#22c55e", "#f59e0b", "#ef4444"]


def compute_cumulus_regime_2d(
    w_star_ms: np.ndarray,
    zi_raw_m: np.ndarray,
    lcl_m_agl: np.ndarray,
    low_cloud_pct: np.ndarray,
    mid_cloud_pct: np.ndarray,
    tcc_pct: np.ndarray,
    od_risk_pct: np.ndarray,
    dd_850hpa_c: np.ndarray | None = None,
) -> np.ndarray:
    """Classify each 2D grid cell into 5 pilot-facing sky/cumulus regimes (0..4)."""
    w = np.nan_to_num(w_star_ms, nan=0.0)
    zi_r = np.nan_to_num(zi_raw_m, nan=0.0)
    lcl = np.nan_to_num(lcl_m_agl, nan=9999.0)
    lcc = np.nan_to_num(low_cloud_pct, nan=0.0)
    mcc = np.nan_to_num(mid_cloud_pct, nan=0.0)
    tcc = np.nan_to_num(tcc_pct, nan=0.0)
    od = np.nan_to_num(od_risk_pct, nan=0.0)
    dd850 = np.nan_to_num(dd_850hpa_c, nan=10.0) if dd_850hpa_c is not None else np.full_like(w, 10.0)

    code = np.zeros(w.shape, dtype=np.int8)
    conv = w >= 0.35
    code[conv] = 1  # Blue / Dry thermals

    has_cu = conv & ((zi_r >= lcl - 100.0) | ((lcc >= 12.0) & (zi_r >= lcl - 250.0)))
    code[has_cu] = 2  # Fair-weather Cumulus (XC)

    spread_out = conv & (
        (lcc > 72.0)
        | (mcc > 65.0)
        | (tcc > 82.0)
        | ((zi_r >= lcl - 100.0) & (dd850 < 2.0) & (lcc > 55.0))
    )
    code[spread_out] = 3  # Spread-Out / Overcast lid

    code[od >= 45.0] = 4  # Overdevelopment / Showers (highest priority)
    return code


def compute_od_risk_2d(
    cape_jkg: np.ndarray,
    precip_mmh: np.ndarray,
    lcl_m_agl: np.ndarray,
) -> np.ndarray:
    """Compute 0-100% overdevelopment, CuNim & rain-shower risk from CAPE, precip, and LCL."""
    cape = np.maximum(0.0, np.nan_to_num(cape_jkg, nan=0.0))
    precip = np.maximum(0.0, np.nan_to_num(precip_mmh, nan=0.0))
    lcl = np.nan_to_num(lcl_m_agl, nan=1500.0)
    cape_term = np.clip(cape / 1000.0, 0.0, 1.0) * 55.0
    precip_term = np.clip(precip / 1.5, 0.0, 1.0) * 40.0
    low_lcl_boost = np.where((cape > 250.0) & (lcl < 1200.0), 15.0, 0.0)
    return np.clip(cape_term + precip_term + low_lcl_boost, 0.0, 100.0)


def _match_time_indices(ds_hyb, ds_sfc) -> list[tuple[dt.datetime, int, int, int | None]]:
    """Return list of (valid_utc, hyb_idx, sfc_idx, sfc_time_h_idx)."""
    t_hyb = np.atleast_1d(ds_hyb["time"].values).astype("datetime64[s]")
    t_sfc = np.atleast_1d(ds_sfc["time"].values).astype("datetime64[s]")
    t_h = (
        np.atleast_1d(ds_sfc["time_h"].values).astype("datetime64[s]")
        if "time_h" in ds_sfc.coords
        else None
    )

    out: list[tuple[dt.datetime, int, int, int | None]] = []
    for si, ts in enumerate(t_sfc):
        hi = int(np.argmin(np.abs(t_hyb - ts)))
        thi = int(np.argmin(np.abs(t_h - ts))) if t_h is not None else None
        valid_dt = dt.datetime.fromisoformat(str(ts)).replace(tzinfo=dt.timezone.utc)
        out.append((valid_dt, hi, si, thi))
    return out


def _compute_2d_dry_zi(
    p_hyb_hpa: np.ndarray,
    t_hyb_c: np.ndarray,
    z_hyb_agl_m: np.ndarray,
    p_sfc_hpa: np.ndarray,
    t2m_c: np.ndarray,
    lcl_m_agl: np.ndarray,
    parcel_excess_k: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2D dry convective top (zi_capped, zi_raw) in m AGL."""
    # Ensure bottom-up ordering (lowest median altitude first)
    med_z = np.nanmedian(z_hyb_agl_m, axis=(1, 2))
    if len(med_z) > 1 and med_z[0] > med_z[-1]:
        p_hyb_hpa = p_hyb_hpa[::-1]
        t_hyb_c = t_hyb_c[::-1]
        z_hyb_agl_m = z_hyb_agl_m[::-1]

    theta_sfc_k = (t2m_c + 273.15) * (1000.0 / np.maximum(p_sfc_hpa, 100.0)) ** 0.2854 + parcel_excess_k
    theta_env_k = (t_hyb_c + 273.15) * (1000.0 / np.maximum(p_hyb_hpa, 10.0)) ** 0.2854

    diff = theta_sfc_k[None, :, :] - theta_env_k
    n_lev, ny, nx = diff.shape
    zi = np.zeros((ny, nx), dtype=float)
    active = np.ones((ny, nx), dtype=bool)

    for k in range(n_lev):
        buoyant = diff[k] >= 0.0
        still_up = active & buoyant
        zi = np.where(still_up, np.maximum(0.0, z_hyb_agl_m[k]), zi)
        if k > 0:
            crossed = active & (~buoyant) & (diff[k - 1] > 0.0)
            if np.any(crossed):
                denom = diff[k - 1] - diff[k]
                frac = np.where(denom > 1e-6, diff[k - 1] / np.where(denom > 1e-6, denom, 1.0), 0.0)
                z_cross = z_hyb_agl_m[k - 1] + frac * (z_hyb_agl_m[k] - z_hyb_agl_m[k - 1])
                zi = np.where(crossed, np.maximum(0.0, z_cross), zi)
        active = active & buoyant

    zi_raw = np.where(np.isfinite(zi), zi, 0.0)
    return np.minimum(zi_raw, lcl_m_agl), zi_raw


def compute_2d_thermal_fields(
    hybrid_nc: Path,
    surface_nc: Path,
    bowen_ratio: float = 0.7,
    snow_cm: float | None = None,
    pg_sink_ms: float = 1.05,
    bowen_2d: np.ndarray | None = None,
    water_frac_2d: np.ndarray | None = None,
    soil_bowen_mult: float = 1.0,
    rain_7d_mm: float | None = None,
) -> dict[str, Any]:
    """Compute 2D thermal forecast grids across all timesteps in the cached NetCDF pair."""
    has_snow = snow_cm is not None and np.isfinite(snow_cm) and snow_cm > 2.0
    eff_bowen_scalar = 0.15 if has_snow else float(bowen_ratio)

    with open_netcdf(hybrid_nc) as ds_hyb, open_netcdf(surface_nc) as ds_sfc:
        x_m = np.asarray(ds_sfc["x"].values, dtype=float)
        y_m = np.asarray(ds_sfc["y"].values, dtype=float)
        lat = np.asarray(ds_sfc["lat"].values, dtype=float) if "lat" in ds_sfc.coords else None
        lon = np.asarray(ds_sfc["lon"].values, dtype=float) if "lon" in ds_sfc.coords else None
        if lat is None or lon is None:
            raise KeyError("Surface NetCDF is missing 2D lat/lon coordinates required for map overlay.")

        steps = _match_time_indices(ds_hyb, ds_sfc)

        s_p_name = _find_name(ds_sfc.data_vars, ("surface_pressure", "pressure"), ("surface_air_pressure", "air_pressure_at_sea_level"))
        s_z_name = _find_name(ds_sfc.data_vars, ("geopotential_height", "geopheight", "geomheight"))
        s_t_name = _find_name(ds_sfc.data_vars, ("air_temperature", "temperature"), ("air_temperature",))
        s_td_name = _find_name(ds_sfc.data_vars, ("dew_point_temperature", "dewpoint"), ("dew_point_temperature",))
        s_u_name = _find_name(ds_sfc.data_vars, ("eastward_wind", "windums"), ("eastward_wind",))
        s_v_name = _find_name(ds_sfc.data_vars, ("northward_wind", "windvms"), ("northward_wind",))
        s_g_name = _find_name(ds_sfc.data_vars, ("wind_speed_of_gust", "windgust", "gust"))
        s_cape_name = _find_name(ds_sfc.data_vars, ("convective_available_potential_energy", "cape"))
        s_pr_name = _find_name(ds_sfc.data_vars, ("precipitation_amount", "precipitationamount", "precipitation"))
        s_sw_name = _find_name(ds_sfc.data_vars, ("surface_downwelling_shortwave_flux", "shortwave_flux", "radiationglobal"))
        s_tcc_name = next((k for k in ds_sfc.data_vars if k.lower().startswith("cloud_area_fraction")), None)
        s_lcc_name = _find_name(ds_sfc.data_vars, ("low_cloud_area_fraction", "lowcloudcover", "low_cloud_cover"))
        s_mcc_name = _find_name(ds_sfc.data_vars, ("medium_cloud_area_fraction", "mediumcloudcover", "medium_cloud_cover"))

        h_p_name = _find_name(ds_hyb.data_vars, ("pressure", "air_pressure"), ("air_pressure_at_sea_level", "air_pressure"))
        h_t_name = _find_name(ds_hyb.data_vars, ("air_temperature", "temperature"), ("air_temperature",))
        h_z_name = _find_name(ds_hyb.data_vars, ("geometrical_height_above_topography", "geomheight", "geopheight", "height"))
        h_rh_name = _find_name(ds_hyb.data_vars, ("relative_humidity", "humidity"), ("relative_humidity",))
        h_u_name = _find_name(ds_hyb.data_vars, ("eastward_wind", "windums"), ("eastward_wind",))
        h_v_name = _find_name(ds_hyb.data_vars, ("northward_wind", "windvms"), ("northward_wind",))

        s_p_units = str(ds_sfc[s_p_name].attrs.get("units", "")) if s_p_name else ""
        s_p_std = str(ds_sfc[s_p_name].attrs.get("standard_name", "")).lower() if s_p_name else ""
        s_t_units = str(ds_sfc[s_t_name].attrs.get("units", "")) if s_t_name else ""
        s_td_units = str(ds_sfc[s_td_name].attrs.get("units", "")) if s_td_name else ""
        h_p_units = str(ds_hyb[h_p_name].attrs.get("units", ""))
        h_t_units = str(ds_hyb[h_t_name].attrs.get("units", ""))
        h_z_units = str(ds_hyb[h_z_name].attrs.get("units", ""))

        valid_times: list[dt.datetime] = []
        timesteps_data: list[dict[str, np.ndarray]] = []

        for valid_dt, hi, si, thi in steps:
            t2m_c = _to_degc(np.asarray(ds_sfc[s_t_name].isel(time=si).values, dtype=float), s_t_units)
            td2m_c = _to_degc(np.asarray(ds_sfc[s_td_name].isel(time=si).values, dtype=float), s_td_units)
            u10 = np.asarray(ds_sfc[s_u_name].isel(time=si).values, dtype=float)
            v10 = np.asarray(ds_sfc[s_v_name].isel(time=si).values, dtype=float)
            spd10 = np.hypot(u10, v10)

            if s_g_name:
                g_da = ds_sfc[s_g_name]
                if "time_h" in g_da.dims and thi is not None:
                    gust10 = np.asarray(g_da.isel(time_h=thi).values, dtype=float)
                elif "time" in g_da.dims:
                    gust10 = np.asarray(g_da.isel(time=si).values, dtype=float)
                else:
                    gust10 = np.asarray(g_da.values, dtype=float)
            else:
                gust10 = spd10.copy()

            if s_cape_name:
                cape_2d = np.maximum(0.0, np.asarray(ds_sfc[s_cape_name].isel(time=si).values, dtype=float))
            else:
                cape_2d = np.zeros_like(t2m_c)

            if s_pr_name:
                pr_da = ds_sfc[s_pr_name]
                if "time_h" in pr_da.dims and thi is not None:
                    precip_2d = np.asarray(pr_da.isel(time_h=thi).values, dtype=float)
                elif "time" in pr_da.dims:
                    precip_2d = np.asarray(pr_da.isel(time=si).values, dtype=float)
                else:
                    precip_2d = np.asarray(pr_da.values, dtype=float)
                pr_u = str(pr_da.attrs.get("units", "")).lower()
                if pr_u == "m":
                    precip_2d = precip_2d * 1000.0
                precip_2d = np.maximum(0.0, np.nan_to_num(precip_2d, nan=0.0))
            else:
                precip_2d = np.zeros_like(t2m_c)

            if s_tcc_name:
                tcc = np.asarray(ds_sfc[s_tcc_name].isel(time=si).values, dtype=float)
                if np.isfinite(tcc).any() and np.nanmax(tcc) <= 1.05:
                    tcc = tcc * 100.0
            else:
                tcc = np.full_like(t2m_c, np.nan)

            if s_lcc_name:
                lcc = np.asarray(ds_sfc[s_lcc_name].isel(time=si).values, dtype=float)
                if np.isfinite(lcc).any() and np.nanmax(lcc) <= 1.05:
                    lcc = lcc * 100.0
            else:
                lcc = np.zeros_like(t2m_c)

            if s_mcc_name:
                mcc = np.asarray(ds_sfc[s_mcc_name].isel(time=si).values, dtype=float)
                if np.isfinite(mcc).any() and np.nanmax(mcc) <= 1.05:
                    mcc = mcc * 100.0
            else:
                mcc = np.zeros_like(t2m_c)

            if s_sw_name:
                sw = np.asarray(ds_sfc[s_sw_name].isel(time=si).values, dtype=float)
            else:
                sw = np.zeros_like(t2m_c)

            if s_z_name:
                elev_m = np.asarray(ds_sfc[s_z_name].isel(time=si).values, dtype=float)
                if "m2" in str(ds_sfc[s_z_name].attrs.get("units", "")).lower():
                    elev_m = elev_m / 9.80665
            else:
                elev_m = np.zeros_like(t2m_c)

            if s_p_name:
                p_sfc = _to_hpa(np.asarray(ds_sfc[s_p_name].isel(time=si).values, dtype=float), s_p_units)
                if s_p_std == "air_pressure_at_sea_level":
                    t_mean_k = t2m_c + 273.15 + 0.00325 * np.maximum(0.0, elev_m)
                    p_sfc = p_sfc * np.exp(-9.80665 * np.maximum(0.0, elev_m) / (287.05 * t_mean_k))
            else:
                p_sfc = np.full_like(t2m_c, 1000.0)

            lcl_m = np.maximum(0.0, 125.0 * (t2m_c - td2m_c))

            p_hyb = _to_hpa(np.asarray(ds_hyb[h_p_name].isel(time=hi).values, dtype=float), h_p_units)
            t_hyb = _to_degc(np.asarray(ds_hyb[h_t_name].isel(time=hi).values, dtype=float), h_t_units)
            z_hyb = np.asarray(ds_hyb[h_z_name].isel(time=hi).values, dtype=float)
            if "m2" in h_z_units.lower():
                z_hyb = z_hyb / 9.80665
            if "above_topography" not in h_z_name.lower() and np.any(np.isfinite(elev_m)):
                z_hyb = np.maximum(0.0, z_hyb - elev_m[None, :, :])

            zi_m, zi_raw_m = _compute_2d_dry_zi(p_hyb, t_hyb, z_hyb, p_sfc, t2m_c, lcl_m)

            # Lightweight 2D upper-air features for batch ML grid inference
            t1500 = _select_nearest_level_2d(t_hyb, z_hyb, 1500.0)
            t3000 = _select_nearest_level_2d(t_hyb, z_hyb, 3000.0)
            lapse_0_1500 = (t2m_c - t1500) / 1.5
            lapse_1500_3000 = (t1500 - t3000) / 1.5

            t850 = _select_nearest_level_2d(t_hyb, p_hyb, 850.0)
            t700 = _select_nearest_level_2d(t_hyb, p_hyb, 700.0)
            if h_rh_name:
                rh_hyb = np.asarray(ds_hyb[h_rh_name].isel(time=hi).values, dtype=float)
                if np.nanmax(rh_hyb) > 1.5:
                    rh_hyb = rh_hyb / 100.0
                rh850 = _select_nearest_level_2d(rh_hyb, p_hyb, 850.0)
                rh700 = _select_nearest_level_2d(rh_hyb, p_hyb, 700.0)
                dd_850 = t850 - _magnus_dewpoint_c(t850, rh850)
                dd_700 = t700 - _magnus_dewpoint_c(t700, rh700)
            else:
                dd_850 = np.full_like(t2m_c, np.nan)
                dd_700 = np.full_like(t2m_c, np.nan)

            if h_u_name and h_v_name:
                u_hyb = np.asarray(ds_hyb[h_u_name].isel(time=hi).values, dtype=float)
                v_hyb = np.asarray(ds_hyb[h_v_name].isel(time=hi).values, dtype=float)
                u850 = _select_nearest_level_2d(u_hyb, p_hyb, 850.0)
                v850 = _select_nearest_level_2d(v_hyb, p_hyb, 850.0)
                w850 = np.hypot(u850, v850)
                u600 = _select_nearest_level_2d(u_hyb, z_hyb, 600.0)
                v600 = _select_nearest_level_2d(v_hyb, z_hyb, 600.0)
                shear_600 = np.hypot(u600 - u10, v600 - v10)
            else:
                w850 = np.full_like(t2m_c, np.nan)
                shear_600 = np.full_like(t2m_c, np.nan)

            if bowen_2d is not None and bowen_2d.shape == t2m_c.shape:
                scaled_b = bowen_2d * float(soil_bowen_mult)
                b_grid = np.minimum(scaled_b, 0.15) if has_snow else scaled_b
                static_b = bowen_2d
            else:
                scaled_scalar = eff_bowen_scalar * float(soil_bowen_mult)
                b_grid = np.full_like(t2m_c, min(scaled_scalar, 0.15) if has_snow else scaled_scalar, dtype=float)
                static_b = b_grid

            if water_frac_2d is not None and water_frac_2d.shape == t2m_c.shape:
                w_frac = np.clip(water_frac_2d, 0.0, 1.0)
            else:
                w_frac = np.zeros_like(t2m_c, dtype=float)

            land_scale = np.clip(1.0 - w_frac, 0.0, 1.0)
            rn = np.maximum(0.0, 0.72 * np.nan_to_num(sw, nan=0.0) - 35.0)
            h_flux = (b_grid / (1.0 + b_grid)) * (0.9 * rn) * land_scale
            buoy_flux = h_flux / (1.225 * 1004.0)
            w_star = np.cbrt(np.maximum(0.0, (9.80665 / 288.0) * buoy_flux * zi_m))
            pg_climb = np.maximum(0.0, 0.45 * w_star - pg_sink_ms)

            conv = compute_convergence_1e4(u10, v10, x_m, y_m)
            od_risk = compute_od_risk_2d(cape_2d, precip_2d, lcl_m)
            cu_sky = compute_cumulus_regime_2d(w_star, zi_raw_m, lcl_m, lcc, mcc, tcc, od_risk, dd_850)

            valid_times.append(valid_dt)
            timesteps_data.append(
                {
                    "t2m_c": t2m_c,
                    "td2m_c": td2m_c,
                    "u10_ms": u10,
                    "v10_ms": v10,
                    "wind_speed_ms": spd10,
                    "wind_gust_ms": gust10,
                    "cape_jkg": cape_2d,
                    "precip_mmh": precip_2d,
                    "od_risk_pct": od_risk,
                    "cu_sky_code": cu_sky,
                    "low_cloud_pct": lcc,
                    "mid_cloud_pct": mcc,
                    "tcc_pct": tcc,
                    "sw_wm2": sw,
                    "lcl_m_agl": lcl_m,
                    "zi_m_agl": zi_m,
                    "zi_raw_m_agl": zi_raw_m,
                    "w_star_ms": w_star,
                    "pg_climb_ms": pg_climb,
                    "convergence_1e4": conv,
                    "bowen_2d": static_b,
                    "water_frac_2d": w_frac,
                    "lapse_0_1500m_ckm": lapse_0_1500,
                    "lapse_1500_3000m_ckm": lapse_1500_3000,
                    "dd_850hpa_c": dd_850,
                    "dd_700hpa_c": dd_700,
                    "wind_850hpa_ms": w850,
                    "shear_600m_ms": shear_600,
                    "elev_m": elev_m,
                }
            )

    bounds = [
        [float(np.nanmin(lat)), float(np.nanmin(lon))],
        [float(np.nanmax(lat)), float(np.nanmax(lon))],
    ]
    out_bowen_2d = timesteps_data[0]["bowen_2d"] if timesteps_data else np.full((len(y_m), len(x_m)), eff_bowen_scalar)
    out_water_2d = timesteps_data[0]["water_frac_2d"] if timesteps_data else np.zeros((len(y_m), len(x_m)))
    return {
        "valid_times": valid_times,
        "x_m": x_m,
        "y_m": y_m,
        "lat": lat,
        "lon": lon,
        "bounds": bounds,
        "y_ascending": bool(y_m[-1] > y_m[0]) if len(y_m) > 1 else True,
        "effective_bowen_ratio": float(np.nanmean(out_bowen_2d * float(soil_bowen_mult))) if not has_snow else float(np.nanmean(np.minimum(out_bowen_2d * float(soil_bowen_mult), 0.15))),
        "bowen_2d": out_bowen_2d,
        "water_frac_2d": out_water_2d,
        "snow_cm": snow_cm,
        "soil_bowen_mult": float(soil_bowen_mult),
        "rain_7d_mm": rain_7d_mm,
        "steps": timesteps_data,
    }


def render_layer_png_b64(
    arr_2d: np.ndarray,
    cmap_name: str,
    vmin: float,
    vmax: float,
    y_ascending: bool = True,
    alpha_scale: float = 0.88,
) -> str:
    """Encode a 2D field as a north-up RGBA PNG data URI for Leaflet imageOverlay."""
    data = arr_2d[::-1, :] if y_ascending else arr_2d
    if cmap_name == "cu_sky_discrete":
        cmap = matplotlib.colors.ListedColormap(CU_SKY_COLORS)
        idx = np.clip(np.rint(np.nan_to_num(data, nan=0.0)).astype(int), 0, len(CU_SKY_COLORS) - 1)
        rgba = (cmap(idx) * 255.0).astype(np.uint8)
    else:
        cmap = matplotlib.colormaps[cmap_name]
        span = max(1e-9, vmax - vmin)
        norm = np.clip((data - vmin) / span, 0.0, 1.0)
        rgba = (cmap(np.nan_to_num(norm, nan=0.0)) * 255.0).astype(np.uint8)
    alpha = np.where(np.isfinite(data), int(round(np.clip(alpha_scale, 0.0, 1.0) * 255)), 0).astype(
        np.uint8
    )
    rgba[..., 3] = alpha

    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def attach_ml_2d_fields(fields_2d: dict[str, Any], model_path: Path) -> dict[str, Any]:
    """Run vectorized CQR LightGBM across all 2D grid cells and attach ML map layers."""
    if not model_path.exists():
        fields_2d["has_ml_2d"] = False
        return fields_2d

    from thermal_forecast.ml.quantile_model import predict_quantiles_batch

    bundle = joblib.load(model_path)
    snow_cm = fields_2d.get("snow_cm")
    snow_val = float(snow_cm) if (snow_cm is not None and np.isfinite(snow_cm)) else 0.0

    for valid_dt, f in zip(fields_2d["valid_times"], fields_2d["steps"]):
        ny, nx = f["t2m_c"].shape
        doy = valid_dt.timetuple().tm_yday
        doy_sin = math.sin(2.0 * math.pi * doy / 365.25)
        doy_cos = math.cos(2.0 * math.pi * doy / 365.25)
        t_c = f["t2m_c"].ravel()
        td_c = f["td2m_c"].ravel()
        lcl = f["lcl_m_agl"].ravel()
        elev = f.get("elev_m", np.full((ny, nx), 100.0)).ravel()
        dd = np.maximum(0.0, t_c - td_c)

        df_grid = pd.DataFrame(
            {
                "sfc_t_c": t_c,
                "sfc_td_c": td_c,
                "dewpoint_depression_c": dd,
                "sblcl_m_agl": lcl,
                "mllcl_m_agl": lcl,
                "ccl_m_agl": lcl,
                "trigger_temp_c": t_c + 1.0,
                "zi_m_agl": f["zi_m_agl"].ravel(),
                "cape_jkg": np.zeros(ny * nx, dtype=float),
                "cin_jkg": np.zeros(ny * nx, dtype=float),
                "shear_600m_ms": f.get("shear_600m_ms", np.full((ny, nx), np.nan)).ravel(),
                "dir_shear_600m_deg": np.full(ny * nx, np.nan),
                "sfc_wind_ms": f["wind_speed_ms"].ravel(),
                "wind_850hpa_ms": f.get("wind_850hpa_ms", np.full((ny, nx), np.nan)).ravel(),
                "lapse_0_1500m_ckm": f.get("lapse_0_1500m_ckm", np.full((ny, nx), np.nan)).ravel(),
                "lapse_1500_3000m_ckm": f.get("lapse_1500_3000m_ckm", np.full((ny, nx), np.nan)).ravel(),
                "dd_850hpa_c": f.get("dd_850hpa_c", np.full((ny, nx), np.nan)).ravel(),
                "dd_700hpa_c": f.get("dd_700hpa_c", np.full((ny, nx), np.nan)).ravel(),
                "doy_sin": np.full(ny * nx, doy_sin),
                "doy_cos": np.full(ny * nx, doy_cos),
                "cloud_pct": f["tcc_pct"].ravel(),
                "wind_gust_ms": f["wind_gust_ms"].ravel(),
                "snow_depth_cm": np.full(ny * nx, snow_val),
            }
        )

        preds = predict_quantiles_batch(model_path, df_grid, bundle=bundle)
        if preds is None:
            continue
        land_scale = np.clip(1.0 - f.get("water_frac_2d", np.zeros((ny, nx))), 0.0, 1.0)
        sw_2d = f.get("sw_wm2", np.full((ny, nx), 500.0))
        w_2d = f.get("w_star_ms", np.full((ny, nx), 1.5))
        sw_gate = np.clip((np.nan_to_num(sw_2d, nan=0.0) - 40.0) / 140.0, 0.0, 1.0)
        w_gate = np.clip(np.nan_to_num(w_2d, nan=0.0) / 0.50, 0.0, 1.0)
        snow_gate = 0.0 if snow_val >= 5.0 else float(np.clip(1.0 - snow_val / 5.0, 0.0, 1.0))
        conv_gate = sw_gate * w_gate * snow_gate

        tt = preds["thermal_top_m"]
        cl = preds["pg_climb_ms"]
        zi_arr = f["zi_m_agl"]
        f["ml_thermal_top_m"] = np.where(
            conv_gate > 0.05,
            np.maximum(
                elev.reshape(ny, nx),
                tt["p50"].reshape(ny, nx) * conv_gate + zi_arr * (1.0 - conv_gate),
            ),
            zi_arr,
        )
        f["ml_thermal_top_uncert_m"] = ((tt["p90"] - tt["p10"]) / 2.0).reshape(ny, nx) * conv_gate
        f["ml_pg_climb_ms"] = np.where(
            conv_gate > 0.05, cl["p50"].reshape(ny, nx) * land_scale * conv_gate, 0.0
        )
        if "flyability_prob" in preds:
            f["ml_flyability_pct"] = (preds["flyability_prob"]["p50"].reshape(ny, nx) * 100.0) * land_scale * conv_gate
            fields_2d["has_ml_flyability"] = True

    fields_2d["has_ml_2d"] = True
    return fields_2d
