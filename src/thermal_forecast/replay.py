"""Historical convective-day replay engine (FMI 12Z sounding + regional AWS + CORINE 2024)."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
from fmiopendata.wfs import download_stored_query
from pyproj import Transformer

from thermal_forecast.config import ProjectConfig, core_box_bounds_epsg3067, latlon_to_epsg3067
from thermal_forecast.ingest.sounding import fetch_sounding_for_window, iso_z, to_utc
from thermal_forecast.ml.dataset import extract_ml_features
from thermal_forecast.physics.grid2d import compute_cumulus_regime_2d
from thermal_forecast.physics.thermo import compute_profile_diagnostics
from thermal_forecast.viz.maps import compute_convergence_1e4


def clear_sky_sw_wm2(lat_deg: float, lon_deg: float, ts_utc: dt.datetime) -> float:
    """Estimate clear-sky global shortwave radiation (W/m²) from solar elevation."""
    t = to_utc(ts_utc)
    doy = t.timetuple().tm_yday
    hour_utc = t.hour + t.minute / 60.0 + t.second / 3600.0
    gamma = 2.0 * math.pi / 365.0 * (doy - 1 + (hour_utc - 12.0) / 24.0)
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
    )
    eqtime_min = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    tst_min = (hour_utc * 60.0 + eqtime_min + 4.0 * lon_deg) % 1440.0
    ha_rad = math.radians(tst_min / 4.0 - 180.0)
    lat_rad = math.radians(lat_deg)
    sin_elev = math.sin(lat_rad) * math.sin(decl) + math.cos(lat_rad) * math.cos(decl) * math.cos(ha_rad)
    if sin_elev <= 0.0:
        return 0.0
    return float(1050.0 * (sin_elev ** 1.15))


def idw_interpolate_2d(
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    vals: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    power: float = 2.0,
) -> np.ndarray:
    """Inverse-distance-weighted 2D interpolation handling NaNs and exact station hits."""
    px = np.asarray(pts_x, dtype=float)
    py = np.asarray(pts_y, dtype=float)
    pv = np.asarray(vals, dtype=float)
    ok = np.isfinite(px) & np.isfinite(py) & np.isfinite(pv)
    ny, nx = len(grid_y), len(grid_x)
    if not np.any(ok):
        return np.full((ny, nx), np.nan, dtype=float)
    px, py, pv = px[ok], py[ok], pv[ok]
    if len(pv) == 1:
        return np.full((ny, nx), float(pv[0]), dtype=float)

    xx, yy = np.meshgrid(grid_x, grid_y)
    dx = xx[:, :, None] - px[None, None, :]
    dy = yy[:, :, None] - py[None, None, :]
    dist2 = dx * dx + dy * dy
    exact = dist2 < 1.0
    weights = 1.0 / np.maximum(dist2, 1.0) ** (power / 2.0)
    num = np.sum(weights * pv[None, None, :], axis=2)
    den = np.sum(weights, axis=2)
    out = num / den
    if np.any(exact):
        hit_any = np.any(exact, axis=2)
        hit_idx = np.argmax(exact, axis=2)
        out = np.where(hit_any, pv[hit_idx], out)
    return out


def _compute_zi_against_sounding(
    t2m_c: np.ndarray,
    p_sfc_hpa: float,
    snd_p_hpa: np.ndarray,
    snd_t_c: np.ndarray,
    snd_z_agl_m: np.ndarray,
    lcl_m_agl: np.ndarray,
    parcel_excess_k: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2D dry convective top (zi_capped, zi_raw) vs a single radiosonde theta(z) profile."""
    ok = np.isfinite(snd_p_hpa) & np.isfinite(snd_t_c) & np.isfinite(snd_z_agl_m)
    p = snd_p_hpa[ok]
    t = snd_t_c[ok]
    z = snd_z_agl_m[ok]
    order = np.argsort(z)
    p, t, z = p[order], t[order], z[order]

    # Sample ~40 vertical levels up to 4500 m AGL for fast vectorized crossing
    mask = z <= 4500.0
    p, t, z = p[mask], t[mask], z[mask]
    theta_env = (t + 273.15) * (1000.0 / np.maximum(p, 50.0)) ** 0.2854
    # Enforce non-decreasing envelope so noise near surface doesn't trap parcels
    theta_sfc = (t2m_c + 273.15) * (1000.0 / max(p_sfc_hpa, 800.0)) ** 0.2854 + parcel_excess_k

    ny, nx = t2m_c.shape
    zi = np.zeros((ny, nx), dtype=float)
    active = np.ones((ny, nx), dtype=bool)
    for k in range(len(z)):
        if z[k] < 20.0:
            continue
        buoyant = theta_sfc >= theta_env[k]
        zi = np.where(active & buoyant, float(z[k]), zi)
        active = active & buoyant
        if not np.any(active):
            break
    return np.minimum(zi, lcl_m_agl), zi


def build_replay_fields(
    date_str: str,
    cfg: ProjectConfig,
    corine: dict[str, np.ndarray] | None = None,
    start_hour_utc: int = 6,
    end_hour_utc: int = 18,
    step_hours: int = 2,
    pg_sink_ms: float = 1.05,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Reconstruct a 2D daylight thermal replay from real FMI 12Z sounding + regional AWS."""
    d = dt.date.fromisoformat(date_str)
    snd_start = dt.datetime.combine(d, dt.time(9, 0), tzinfo=dt.timezone.utc)
    snd_end = dt.datetime.combine(d, dt.time(15, 0), tzinfo=dt.timezone.utc)
    obs = fetch_sounding_for_window(
        cfg.radiosonde.name, snd_start, snd_end, sfc_elev_m=cfg.radiosonde.elev_m, prefer_hour_utc=12
    )
    obs_diag = compute_profile_diagnostics(obs)
    obs_feats = extract_ml_features(obs, obs_diag, obs["nominal_time"])

    aws_start = dt.datetime.combine(d, dt.time(start_hour_utc, 0), tzinfo=dt.timezone.utc)
    aws_end = dt.datetime.combine(d, dt.time(end_hour_utc, 0), tzinfo=dt.timezone.utc)
    resp = download_stored_query(
        "fmi::observations::weather::multipointcoverage",
        args=[
            "bbox=21.5,60.05,25.39,61.93",
            f"starttime={iso_z(aws_start)}",
            f"endtime={iso_z(aws_end)}",
            "timestep=60",
        ],
    )
    if not resp.data:
        raise RuntimeError(f"No historical AWS observations returned for {date_str}.")

    xmin, ymin, xmax, ymax = core_box_bounds_epsg3067(cfg.core_box)
    nx = int(round(cfg.core_box.width_km / 2.5)) + 1
    ny = int(round(cfg.core_box.height_km / 2.5)) + 1
    x_m = np.linspace(xmin, xmax, nx)
    y_m = np.linspace(ymin, ymax, ny)
    xx, yy = np.meshgrid(x_m, y_m)
    inv_tf = Transformer.from_crs("EPSG:3067", "EPSG:4326", always_xy=True)
    lon_2d, lat_2d = inv_tf.transform(xx, yy)

    if corine is not None and corine["bowen_2d"].shape == (ny, nx):
        bowen_2d = corine["bowen_2d"]
        water_2d = np.clip(corine["water_frac_2d"], 0.0, 1.0)
    else:
        bowen_2d = np.full((ny, nx), 0.70, dtype=float)
        water_2d = np.zeros((ny, nx), dtype=float)

    snd_z_agl = np.maximum(0.0, obs["z_m"] - obs["sfc_elev_m"])
    p_sfc_hpa = float(obs["p_hpa"][0])
    avail_times = sorted(resp.data.keys())

    valid_times: list[dt.datetime] = []
    steps: list[dict[str, np.ndarray]] = []
    snow_samples: list[float] = []

    for hr in range(start_hour_utc, end_hour_utc + 1, step_hours):
        vt = dt.datetime.combine(d, dt.time(hr, 0), tzinfo=dt.timezone.utc)
        ts_key = min(avail_times, key=lambda t: abs((to_utc(t) - vt).total_seconds()))
        st_map = resp.data[ts_key]

        xs, ys, ts_arr, tds_arr, us_arr, vs_arr, gs_arr, tccs_arr = [], [], [], [], [], [], [], []
        for sname, params in st_map.items():
            meta = resp.location_metadata.get(sname, {})
            slat = meta.get("latitude")
            slon = meta.get("longitude")
            if slat is None or slon is None:
                continue
            sx, sy = latlon_to_epsg3067(float(slat), float(slon))
            xs.append(sx)
            ys.append(sy)

            def _v(k: str) -> float:
                item = params.get(k)
                try:
                    return float(item["value"]) if item else float("nan")
                except Exception:
                    return float("nan")

            t_val = _v("Air temperature")
            td_val = _v("Dew-point temperature")
            wspd = _v("Wind speed")
            wdir = _v("Wind direction")
            gust = _v("Gust speed")
            cl = _v("Cloud amount")
            sn = _v("Snow depth")
            if np.isfinite(sn) and sn >= 0.0:
                snow_samples.append(sn)

            ts_arr.append(t_val)
            tds_arr.append(td_val)
            if np.isfinite(wspd) and np.isfinite(wdir):
                rad = math.radians(wdir)
                us_arr.append(-wspd * math.sin(rad))
                vs_arr.append(-wspd * math.cos(rad))
            else:
                us_arr.append(float("nan"))
                vs_arr.append(float("nan"))
            gs_arr.append(gust)
            tccs_arr.append(cl / 8.0 * 100.0 if (np.isfinite(cl) and 0.0 <= cl <= 8.0) else float("nan"))

        t2m_c = idw_interpolate_2d(xs, ys, ts_arr, x_m, y_m)
        td2m_c = idw_interpolate_2d(xs, ys, tds_arr, x_m, y_m)
        u10 = idw_interpolate_2d(xs, ys, us_arr, x_m, y_m)
        v10 = idw_interpolate_2d(xs, ys, vs_arr, x_m, y_m)
        spd10 = np.hypot(u10, v10)
        gust10 = idw_interpolate_2d(xs, ys, gs_arr, x_m, y_m)
        gust10 = np.where(np.isfinite(gust10), np.maximum(spd10, gust10), spd10 * 1.35)
        tcc_pct = idw_interpolate_2d(xs, ys, tccs_arr, x_m, y_m)
        if not np.any(np.isfinite(tcc_pct)):
            tcc_pct = np.full((ny, nx), 25.0, dtype=float)
        else:
            tcc_pct = np.clip(np.nan_to_num(tcc_pct, nan=25.0), 0.0, 100.0)

        sw_clear = clear_sky_sw_wm2(cfg.core_box.center_lat, cfg.core_box.center_lon, vt)
        sw_wm2 = sw_clear * (1.0 - 0.65 * (tcc_pct / 100.0) ** 2)

        lcl_m = np.maximum(0.0, 125.0 * (t2m_c - td2m_c))
        zi_m, zi_raw_m = _compute_zi_against_sounding(t2m_c, p_sfc_hpa, obs["p_hpa"], obs["t_c"], snd_z_agl, lcl_m)

        snow_med = float(np.median(snow_samples)) if snow_samples else 0.0
        b_grid = np.minimum(bowen_2d, 0.15) if snow_med > 2.0 else bowen_2d
        land_scale = np.clip(1.0 - water_2d, 0.0, 1.0)
        rn = np.maximum(0.0, 0.72 * sw_wm2 - 35.0)
        h_flux = (b_grid / (1.0 + b_grid)) * (0.9 * rn) * land_scale
        buoy_flux = h_flux / (1.225 * 1004.0)
        w_star = np.cbrt(np.maximum(0.0, (9.80665 / 288.0) * buoy_flux * zi_m))
        pg_climb = np.maximum(0.0, 0.45 * w_star - pg_sink_ms)
        conv = compute_convergence_1e4(u10, v10, x_m, y_m)
        cu_sky = compute_cumulus_regime_2d(
            w_star,
            zi_raw_m,
            lcl_m,
            tcc_pct,
            np.zeros((ny, nx), dtype=float),
            tcc_pct,
            np.zeros((ny, nx), dtype=float),
            np.full((ny, nx), obs_feats["dd_850hpa_c"]),
        )

        valid_times.append(vt)
        steps.append(
            {
                "t2m_c": t2m_c,
                "td2m_c": td2m_c,
                "u10_ms": u10,
                "v10_ms": v10,
                "wind_speed_ms": spd10,
                "wind_gust_ms": gust10,
                "cu_sky_code": cu_sky,
                "tcc_pct": tcc_pct,
                "sw_wm2": sw_wm2,
                "lcl_m_agl": lcl_m,
                "zi_m_agl": zi_m,
                "zi_raw_m_agl": zi_raw_m,
                "w_star_ms": w_star,
                "pg_climb_ms": pg_climb,
                "convergence_1e4": conv,
                "bowen_2d": bowen_2d,
                "water_frac_2d": water_2d,
                "lapse_0_1500m_ckm": np.full((ny, nx), obs_feats["lapse_0_1500m_ckm"]),
                "lapse_1500_3000m_ckm": np.full((ny, nx), obs_feats["lapse_1500_3000m_ckm"]),
                "dd_850hpa_c": np.full((ny, nx), obs_feats["dd_850hpa_c"]),
                "dd_700hpa_c": np.full((ny, nx), obs_feats["dd_700hpa_c"]),
                "wind_850hpa_ms": np.full((ny, nx), obs_feats["wind_850hpa_ms"]),
                "shear_600m_ms": np.full((ny, nx), obs_feats["shear_600m_ms"]),
                "elev_m": np.full((ny, nx), obs["sfc_elev_m"]),
            }
        )

    snow_cm = float(np.median(snow_samples)) if snow_samples else 0.0
    bounds = [
        [float(np.nanmin(lat_2d)), float(np.nanmin(lon_2d))],
        [float(np.nanmax(lat_2d)), float(np.nanmax(lon_2d))],
    ]
    fields_2d = {
        "valid_times": valid_times,
        "x_m": x_m,
        "y_m": y_m,
        "lat": lat_2d,
        "lon": lon_2d,
        "bounds": bounds,
        "y_ascending": True,
        "effective_bowen_ratio": float(np.nanmean(np.minimum(bowen_2d, 0.15) if snow_cm > 2.0 else bowen_2d)),
        "bowen_2d": bowen_2d,
        "water_frac_2d": water_2d,
        "snow_cm": snow_cm,
        "steps": steps,
    }
    return fields_2d, obs, obs_diag
