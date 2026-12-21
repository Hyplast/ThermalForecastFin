"""Discover, download, cache, and extract FMI MEPS hybrid & surface grids (EPSG:3067)."""

from __future__ import annotations

import datetime as dt
import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import metpy.calc as mpcalc
import numpy as np
import requests
import xarray as xr
from metpy.units import units

from thermal_forecast.config import DomainBox, Site, latlon_to_epsg3067
from thermal_forecast.ingest.sounding import iso_z, to_utc

WFS_URL = "https://opendata.fmi.fi/wfs"
DOWNLOAD_URL = "https://opendata.fmi.fi/download"

HYBRID_QUERY = "fmi::forecast::harmonie::hybrid::grid"
SURFACE_QUERY = "fmi::forecast::harmonie::surface::grid"

HYBRID_PRODUCER = "harmonie_scandinavia_hybrid"
SURFACE_PRODUCER = "harmonie_scandinavia_surface"

HYBRID_PARAMS = "Pressure,GeomHeight,Temperature,Humidity,WindUMS,WindVMS,VerticalVelocityMMS"
SURFACE_PARAMS = (
    "Pressure,GeopHeight,Temperature,DewPoint,Humidity,WindUMS,WindVMS,WindGust,"
    "CAPE,PrecipitationAmount,TotalCloudCover,LowCloudCover,MediumCloudCover,HighCloudCover,RadiationGlobal"
)

_ORIGIN_RE = re.compile(r"origintime=([0-9T:\-]+Z)")


def discover_meps_runs(stored_query: str = HYBRID_QUERY, timeout: int = 20) -> list[dt.datetime]:
    """Parse available MEPS forecast origintimes from FMI WFS metadata."""
    resp = requests.get(
        WFS_URL,
        params={
            "service": "WFS",
            "version": "2.0.0",
            "request": "getFeature",
            "storedquery_id": stored_query,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    origins: set[dt.datetime] = set()
    for el in root.iter():
        if el.text and "origintime=" in el.text:
            text = html.unescape(el.text.strip())
            for match in _ORIGIN_RE.findall(text):
                origins.add(dt.datetime.strptime(match, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc))
    return sorted(origins)


def select_forecast_origin(
    available_origins: list[dt.datetime],
    target_time_utc: dt.datetime,
    min_lead_hours: int = 3,
) -> tuple[dt.datetime | None, bool]:
    """Select an origin time avoiding data-assimilation leakage where possible.

    Returns (origin_time, is_leakage).
    """
    target = to_utc(target_time_utc)
    if not available_origins:
        return (None, True)

    origins = sorted(to_utc(o) for o in available_origins)
    cutoff = target - dt.timedelta(hours=min_lead_hours)

    non_leaky = [o for o in origins if o <= cutoff]
    if non_leaky:
        return (non_leaky[-1], False)

    prior = [o for o in origins if o <= target]
    if prior:
        chosen = prior[0]
        lead_h = (target - chosen).total_seconds() / 3600.0
        return (chosen, lead_h < min_lead_hours)

    # All retained runs are newer than target_time_utc (e.g., stale sounding / latest run only).
    return (origins[0], True)


def _compact_ts(ts: dt.datetime) -> str:
    return to_utc(ts).strftime("%Y%m%dT%HZ")


def select_daylight_forecast_date(
    now_utc: dt.datetime | None = None,
    explicit_date: str | None = None,
) -> dt.date:
    """Choose today (before 13Z) or tomorrow (13Z+) for a full daylight forecast."""
    if explicit_date:
        return dt.date.fromisoformat(explicit_date)
    now = to_utc(now_utc) if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now.hour >= 13:
        return (now + dt.timedelta(days=1)).date()
    return now.date()


def download_meps_daylight_forecast(
    producer: str,
    params: str,
    origin_time: dt.datetime | None,
    forecast_date: dt.date,
    box: DomainBox,
    out_dir: Path,
    start_hour_utc: int = 6,
    end_hour_utc: int = 18,
    timestep_min: int = 120,
    levels: str | None = None,
    force: bool = False,
    timeout: int = 150,
) -> Path:
    """Download and cache a multi-hour daylight MEPS crop (EPSG:3067) for forecast_date."""
    out_dir.mkdir(parents=True, exist_ok=True)
    init_tag = _compact_ts(origin_time) if origin_time else "latest"
    day_tag = forecast_date.strftime("%Y%m%d")
    out_path = out_dir / (
        f"meps_{producer}_init{init_tag}_day{day_tag}_{start_hour_utc:02d}-{end_hour_utc:02d}Z_"
        f"dt{timestep_min}m_{int(box.width_km)}km_3067.nc"
    )
    if out_path.exists() and out_path.stat().st_size > 1024 and not force:
        return out_path

    t_start = dt.datetime.combine(forecast_date, dt.time(start_hour_utc, 0), tzinfo=dt.timezone.utc)
    t_end = dt.datetime.combine(forecast_date, dt.time(end_hour_utc, 0), tzinfo=dt.timezone.utc)
    width_m = int(round(box.width_km * 1000.0))
    height_m = int(round(box.height_km * 1000.0))
    nx = int(round(box.width_km / 2.5)) + 1
    ny = int(round(box.height_km / 2.5)) + 1

    origin_modes: list[dict[str, str]] = (
        [{"origintime": iso_z(origin_time)}, {}] if origin_time else [{}]
    )
    last_err = ""
    for o_args in origin_modes:
        q: dict[str, str] = {
            "producer": producer,
            "param": params,
            "format": "netcdf",
            "projection": "EPSG:3067",
            "gridcenter": f"{box.center_lon},{box.center_lat},{width_m},{height_m}",
            "gridsize": f"{nx},{ny}",
            "starttime": iso_z(t_start),
            "endtime": iso_z(t_end),
            "timestep": str(timestep_min),
        }
        if levels:
            q["levels"] = levels
        q.update(o_args)
        url = _build_url(q)
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200 or not resp.content:
            last_err = f"HTTP {resp.status_code}: {resp.text[:250]}"
            continue
        head = resp.content[:64].lstrip().lower()
        if head.startswith((b"<?xml", b"<html", b"<ows:", b"<exception")):
            last_err = f"XML/HTML response: {resp.text[:250]}"
            continue
        out_path.write_bytes(resp.content)
        return out_path

    raise RuntimeError(f"Failed downloading daylight {producer} NetCDF ({last_err}).")


def _build_url(params: dict[str, str]) -> str:
    return f"{DOWNLOAD_URL}?" + "&".join(f"{k}={v}" for k, v in params.items())


def download_meps_crop(
    producer: str,
    params: str,
    origin_time: dt.datetime | None,
    target_time_utc: dt.datetime,
    box: DomainBox,
    out_dir: Path,
    levels: str | None = None,
    force: bool = False,
    timeout: int = 120,
) -> Path:
    """Download and cache a server-side cropped EPSG:3067 NetCDF file from FMI."""
    out_dir.mkdir(parents=True, exist_ok=True)
    init_tag = _compact_ts(origin_time) if origin_time else "latest"
    valid_tag = _compact_ts(target_time_utc)
    out_path = out_dir / f"meps_{producer}_init{init_tag}_valid{valid_tag}_{int(box.width_km)}km_3067.nc"

    if out_path.exists() and out_path.stat().st_size > 1024 and not force:
        return out_path

    t_start = to_utc(target_time_utc) - dt.timedelta(minutes=90)
    t_end = to_utc(target_time_utc) + dt.timedelta(minutes=90)

    time_modes: list[dict[str, str]] = [
        {"starttime": iso_z(t_start), "endtime": iso_z(t_end), "timestep": "60"},
        {"timesteps": "1"},
    ]
    origin_modes: list[dict[str, str]] = (
        [{"origintime": iso_z(origin_time)}, {}] if origin_time else [{}]
    )

    width_m = int(round(box.width_km * 1000.0))
    height_m = int(round(box.height_km * 1000.0))
    nx = int(round(box.width_km / 2.5)) + 1
    ny = int(round(box.height_km / 2.5)) + 1

    last_err = ""
    for o_args in origin_modes:
        for t_args in time_modes:
            q: dict[str, str] = {
                "producer": producer,
                "param": params,
                "format": "netcdf",
                "projection": "EPSG:3067",
                "gridcenter": f"{box.center_lon},{box.center_lat},{width_m},{height_m}",
                "gridsize": f"{nx},{ny}",
            }
            if levels:
                q["levels"] = levels
            q.update(o_args)
            q.update(t_args)
            url = _build_url(q)
            resp = requests.get(url, timeout=timeout)
            if resp.status_code != 200 or not resp.content:
                last_err = f"HTTP {resp.status_code}: {resp.text[:250]}"
                continue
            head = resp.content[:64].lstrip().lower()
            if head.startswith((b"<?xml", b"<html", b"<ows:", b"<exception")):
                last_err = f"XML/HTML response: {resp.text[:250]}"
                continue
            out_path.write_bytes(resp.content)
            return out_path

    raise RuntimeError(f"Failed downloading {producer} NetCDF ({last_err}).")


def open_netcdf(path: Path) -> xr.Dataset:
    """Open NetCDF with netCDF4 engine, falling back to scipy if needed."""
    try:
        return xr.open_dataset(path, engine="netcdf4")
    except Exception:
        return xr.open_dataset(path, engine="scipy")


def _find_name(mapping: Any, candidates: tuple[str, ...], std_names: tuple[str, ...] = ()) -> str | None:
    keys = list(mapping.keys())
    lower_map = {k.lower(): k for k in keys}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    if std_names:
        for k in keys:
            sn = str(mapping[k].attrs.get("standard_name", "")).lower()
            if sn in std_names:
                return k
    for c in candidates:
        for k in keys:
            if c.lower() in k.lower():
                return k
    return None


def _to_degc(values: np.ndarray, unit_str: str) -> np.ndarray:
    u = unit_str.lower()
    if u in ("k", "kelvin") or (u == "" and np.isfinite(values).any() and np.nanmedian(values) > 150.0):
        return values - 273.15
    return values


def _to_hpa(values: np.ndarray, unit_str: str) -> np.ndarray:
    u = unit_str.lower()
    if u in ("pa", "pascal") or (u == "" and np.isfinite(values).any() and np.nanmax(values) > 2000.0):
        return values / 100.0
    return values


def _to_rh_percent(values: np.ndarray, unit_str: str) -> np.ndarray:
    u = unit_str.lower()
    if u in ("1", "fraction", "ratio") or (u == "" and np.isfinite(values).any() and np.nanmax(values) <= 1.5):
        return np.clip(values * 100.0, 0.01, 100.0)
    return np.clip(values, 0.01, 100.0)


def _to_cloud_pct(values: float, unit_str: str) -> float:
    if not np.isfinite(values):
        return float("nan")
    u = unit_str.lower()
    if u in ("1", "fraction", "ratio") or (values <= 1.05 and "%" not in u):
        return float(np.clip(values * 100.0, 0.0, 100.0))
    if "octa" in u or "okta" in u or (values <= 8.0 and "%" not in u and u != ""):
        return float(np.clip(values / 8.0 * 100.0, 0.0, 100.0))
    return float(np.clip(values, 0.0, 100.0))


def _select_nearest_time(ds: xr.Dataset, target_time_utc: dt.datetime) -> tuple[xr.Dataset, dt.datetime]:
    target_np = np.datetime64(to_utc(target_time_utc).replace(tzinfo=None), "s")
    ds_out = ds
    primary_valid = to_utc(target_time_utc)
    time_coords = [
        k for k in ds.coords
        if k.lower() in ("time", "valid_time", "time_h") and ds[k].ndim == 1
        and np.issubdtype(ds[k].dtype, np.datetime64)
    ]
    for tc in time_coords:
        t_vals = np.atleast_1d(ds_out[tc].values)
        t_idx = int(np.argmin(np.abs(t_vals.astype("datetime64[s]") - target_np)))
        if tc.lower() in ("time", "valid_time"):
            primary_valid = dt.datetime.fromisoformat(str(t_vals[t_idx].astype("datetime64[s]"))).replace(
                tzinfo=dt.timezone.utc
            )
        ds_out = ds_out.isel({tc: t_idx})
    return ds_out, primary_valid


def _locate_grid_column(
    ds_t: xr.Dataset, lat: float, lon: float
) -> tuple[xr.Dataset, float, float, float, float]:
    """Select nearest column using EPSG:3067 projected coords when present, else lat/lon."""
    x_name = _find_name(ds_t.coords, ("x", "easting", "projection_x_coordinate"), ("projection_x_coordinate",))
    y_name = _find_name(ds_t.coords, ("y", "northing", "projection_y_coordinate"), ("projection_y_coordinate",))
    lat_name = _find_name(ds_t.coords, ("lat", "latitude"), ("latitude",))
    lon_name = _find_name(ds_t.coords, ("lon", "longitude"), ("longitude",))

    dx_m = float("nan")
    dy_m = float("nan")

    if x_name and y_name:
        x_arr = np.asarray(ds_t[x_name].values, dtype=float)
        y_arr = np.asarray(ds_t[y_name].values, dtype=float)
        if x_arr.ndim == 1 and y_arr.ndim == 1 and np.nanmax(np.abs(x_arr)) > 1000.0:
            tx, ty = latlon_to_epsg3067(lat, lon)
            ix = int(np.argmin(np.abs(x_arr - tx)))
            iy = int(np.argmin(np.abs(y_arr - ty)))
            x_dim = ds_t[x_name].dims[0]
            y_dim = ds_t[y_name].dims[0]
            dx_m = float(np.abs(np.median(np.diff(x_arr)))) if len(x_arr) > 1 else float("nan")
            dy_m = float(np.abs(np.median(np.diff(y_arr)))) if len(y_arr) > 1 else float("nan")
            return ds_t.isel({y_dim: iy, x_dim: ix}), float(x_arr[ix]), float(y_arr[iy]), dx_m, dy_m

    if lat_name and lon_name:
        lat_arr = np.asarray(ds_t[lat_name].values, dtype=float)
        lon_arr = np.asarray(ds_t[lon_name].values, dtype=float)
        if lat_arr.ndim == 1 and lon_arr.ndim == 1:
            iy = int(np.argmin(np.abs(lat_arr - lat)))
            ix = int(np.argmin(np.abs(lon_arr - lon)))
            y_dim = ds_t[lat_name].dims[0]
            x_dim = ds_t[lon_name].dims[0]
            gx, gy = latlon_to_epsg3067(float(lat_arr[iy]), float(lon_arr[ix]))
            if len(lat_arr) > 1:
                dy_m = float(np.abs(np.median(np.diff(lat_arr))) * 111_320.0)
            if len(lon_arr) > 1:
                dx_m = float(np.abs(np.median(np.diff(lon_arr))) * 111_320.0 * np.cos(np.deg2rad(lat)))
            return ds_t.isel({y_dim: iy, x_dim: ix}), gx, gy, dx_m, dy_m
        dist2 = (lat_arr - lat) ** 2 + ((lon_arr - lon) * np.cos(np.deg2rad(lat))) ** 2
        iy, ix = np.unravel_index(int(np.argmin(dist2)), dist2.shape)
        y_dim, x_dim = ds_t[lat_name].dims
        gx, gy = latlon_to_epsg3067(float(lat_arr[iy, ix]), float(lon_arr[iy, ix]))
        return ds_t.isel({y_dim: iy, x_dim: ix}), gx, gy, dx_m, dy_m

    raise KeyError(f"Could not detect horizontal coords. coords={list(ds_t.coords)} vars={list(ds_t.data_vars)}")


def _scalar(col: xr.Dataset, candidates: tuple[str, ...], std_names: tuple[str, ...] = ()) -> tuple[float, str]:
    name = _find_name(col.data_vars, candidates, std_names)
    if not name:
        return (float("nan"), "")
    arr = np.asarray(col[name].values, dtype=float)
    val = float(arr.reshape(-1)[0]) if arr.size else float("nan")
    return (val, str(col[name].attrs.get("units", "")))


def _array(col: xr.Dataset, candidates: tuple[str, ...], std_names: tuple[str, ...] = ()) -> tuple[np.ndarray | None, str]:
    name = _find_name(col.data_vars, candidates, std_names)
    if not name:
        return (None, "")
    return (np.asarray(col[name].values, dtype=float).reshape(-1), str(col[name].attrs.get("units", "")))


def extract_meps_profile(
    hybrid_nc: Path,
    surface_nc: Path,
    target_time_utc: dt.datetime,
    lat: float,
    lon: float,
) -> dict[str, Any]:
    """Extract surface-anchored MEPS hybrid profile for (lat, lon)."""
    with open_netcdf(surface_nc) as ds_sfc:
        sfc_t, sfc_valid = _select_nearest_time(ds_sfc, target_time_utc)
        sfc_col, sfc_gx, sfc_gy, sfc_dx, sfc_dy = _locate_grid_column(sfc_t, lat, lon)
        sfc_dims = dict(ds_sfc.sizes)
        sfc_vars = list(ds_sfc.data_vars)

        p_sfc_raw, p_sfc_u = _scalar(sfc_col, ("surface_pressure", "pressure"), ("surface_air_pressure", "air_pressure_at_sea_level"))
        p_sfc_hpa = float(_to_hpa(np.array([p_sfc_raw]), p_sfc_u)[0])

        z_sfc_raw, z_sfc_u = _scalar(sfc_col, ("geopheight", "geomheight", "altitude", "elevation"))
        sfc_elev_m = float(z_sfc_raw / 9.80665 if "m2" in z_sfc_u.lower() else z_sfc_raw)
        if not np.isfinite(sfc_elev_m):
            sfc_elev_m = 0.0

        t2m_raw, t2m_u = _scalar(sfc_col, ("temperature", "air_temperature", "t2m"), ("air_temperature",))
        t2m_c = float(_to_degc(np.array([t2m_raw]), t2m_u)[0])

        # FMI NetCDF exports surface pressure under air_pressure_at_sea_level_1 (MSLP).
        # Reduce MSLP to approximate station pressure when standard_name is sea-level pressure.
        p_sfc_var = _find_name(sfc_col.data_vars, ("surface_pressure", "pressure"), ("surface_air_pressure", "air_pressure_at_sea_level"))
        p_std = str(sfc_col[p_sfc_var].attrs.get("standard_name", "")).lower() if p_sfc_var else ""
        if p_std == "air_pressure_at_sea_level" and np.isfinite(p_sfc_hpa) and np.isfinite(t2m_c) and sfc_elev_m > 0:
            t_mean_k = t2m_c + 273.15 + 0.00325 * sfc_elev_m
            p_sfc_hpa = float(p_sfc_hpa * np.exp(-9.80665 * sfc_elev_m / (287.05 * t_mean_k)))

        td2m_raw, td2m_u = _scalar(sfc_col, ("dewpoint", "dew_point", "td2m"), ("dew_point_temperature",))
        rh2m_raw, rh2m_u = _scalar(sfc_col, ("humidity", "relative_humidity", "rh"), ("relative_humidity",))
        if np.isfinite(td2m_raw):
            td2m_c = float(_to_degc(np.array([td2m_raw]), td2m_u)[0])
        elif np.isfinite(t2m_c) and np.isfinite(rh2m_raw):
            rh_pct = float(_to_rh_percent(np.array([rh2m_raw]), rh2m_u)[0])
            td2m_c = float(
                mpcalc.dewpoint_from_relative_humidity(t2m_c * units.degC, rh_pct * units.percent).to("degC").magnitude
            )
        else:
            td2m_c = float("nan")

        u10_ms, _ = _scalar(sfc_col, ("windums", "eastward_wind", "u10"), ("eastward_wind",))
        v10_ms, _ = _scalar(sfc_col, ("windvms", "northward_wind", "v10"), ("northward_wind",))
        gust_ms, _ = _scalar(sfc_col, ("windgust", "gust", "wind_speed_of_gust"))
        cape_jkg, _ = _scalar(sfc_col, ("cape", "convective_available_potential_energy"))

        lcc_raw, lcc_u = _scalar(sfc_col, ("low_cloud_area_fraction", "lowcloudcover", "low_cloud_cover"))
        mcc_raw, mcc_u = _scalar(sfc_col, ("medium_cloud_area_fraction", "mediumcloudcover", "medium_cloud_cover", "mid_cloud_cover"))
        hcc_raw, hcc_u = _scalar(sfc_col, ("high_cloud_area_fraction", "highcloudcover", "high_cloud_cover"))
        # Match total cloud cover by excluding low/medium/high prefixes.
        tcc_name = _find_name(sfc_col.data_vars, ("totalcloudcover", "total_cloud_cover", "cloud_area_fraction"))
        if tcc_name and any(tcc_name.lower().startswith(p) for p in ("low_", "medium_", "high_")):
            tcc_name = next(
                (k for k in sfc_col.data_vars if k.lower().startswith("cloud_area_fraction")),
                None,
            )
        if tcc_name:
            tcc_arr = np.asarray(sfc_col[tcc_name].values, dtype=float)
            tcc_raw = float(tcc_arr.reshape(-1)[0]) if tcc_arr.size else float("nan")
            tcc_u = str(sfc_col[tcc_name].attrs.get("units", ""))
        else:
            tcc_raw, tcc_u = float("nan"), ""
        rad_global, _ = _scalar(
            sfc_col, ("surface_downwelling_shortwave_flux", "shortwave_flux", "radiationglobal", "global_radiation")
        )

        surface = {
            "p_sfc_hpa": p_sfc_hpa,
            "sfc_elev_m": sfc_elev_m,
            "t2m_c": t2m_c,
            "td2m_c": td2m_c,
            "u10_ms": u10_ms,
            "v10_ms": v10_ms,
            "wind_gust_ms": gust_ms,
            "cape_jkg": cape_jkg,
            "total_cloud_pct": _to_cloud_pct(tcc_raw, tcc_u),
            "low_cloud_pct": _to_cloud_pct(lcc_raw, lcc_u),
            "mid_cloud_pct": _to_cloud_pct(mcc_raw, mcc_u),
            "high_cloud_pct": _to_cloud_pct(hcc_raw, hcc_u),
            "radiation_global_wm2": rad_global,
        }

    with open_netcdf(hybrid_nc) as ds_hyb:
        hyb_t, hyb_valid = _select_nearest_time(ds_hyb, target_time_utc)
        hyb_col, hyb_gx, hyb_gy, hyb_dx, hyb_dy = _locate_grid_column(hyb_t, lat, lon)
        hyb_dims = dict(ds_hyb.sizes)
        hyb_vars = list(ds_hyb.data_vars)

        p_arr, p_u = _array(hyb_col, ("pressure", "air_pressure"), ("air_pressure",))
        t_arr, t_u = _array(hyb_col, ("temperature", "air_temperature"), ("air_temperature",))
        if p_arr is None or t_arr is None:
            raise KeyError(f"Hybrid NetCDF missing Pressure or Temperature. vars={hyb_vars}")
        p_hpa = _to_hpa(p_arr, p_u)
        t_c = _to_degc(t_arr, t_u)

        z_name = _find_name(hyb_col.data_vars, ("geometrical_height_above_topography", "geomheight", "geopheight", "altitude", "height"))
        if z_name:
            z_arr = np.asarray(hyb_col[z_name].values, dtype=float).reshape(-1)
            z_u = str(hyb_col[z_name].attrs.get("units", ""))
            z_m = z_arr / 9.80665 if "m2" in z_u.lower() else z_arr
            if "above_topography" in z_name.lower():
                z_m = z_m + sfc_elev_m
        else:
            z_m = np.full_like(p_hpa, np.nan)

        rh_arr, rh_u = _array(hyb_col, ("humidity", "relative_humidity", "rh"), ("relative_humidity",))
        if rh_arr is not None:
            rh_pct = _to_rh_percent(rh_arr, rh_u)
            td_c = np.full_like(t_c, np.nan)
            ok_td = np.isfinite(t_c) & np.isfinite(rh_pct)
            if np.any(ok_td):
                td_c[ok_td] = (
                    mpcalc.dewpoint_from_relative_humidity(
                        t_c[ok_td] * units.degC, rh_pct[ok_td] * units.percent
                    )
                    .to("degC")
                    .magnitude
                )
        else:
            td_c = np.full_like(t_c, np.nan)

        u_arr, _ = _array(hyb_col, ("windums", "eastward_wind", "u_wind"), ("eastward_wind",))
        v_arr, _ = _array(hyb_col, ("windvms", "northward_wind", "v_wind"), ("northward_wind",))
        u_ms = u_arr if u_arr is not None else np.full_like(t_c, np.nan)
        v_ms = v_arr if v_arr is not None else np.full_like(t_c, np.nan)

    valid = np.isfinite(p_hpa) & np.isfinite(t_c)
    p_hpa, z_m, t_c, td_c, u_ms, v_ms = (
        p_hpa[valid],
        z_m[valid],
        t_c[valid],
        td_c[valid],
        u_ms[valid],
        v_ms[valid],
    )

    # Filter underground / duplicate-surface hybrid levels before anchoring 2m/10m surface values.
    if np.isfinite(p_sfc_hpa):
        above = p_hpa < (p_sfc_hpa - 0.5)
        if np.any(np.isfinite(z_m)) and sfc_elev_m > 0:
            above = above & (~np.isfinite(z_m) | (z_m > sfc_elev_m + 5.0))
        p_hpa, z_m, t_c, td_c, u_ms, v_ms = (
            p_hpa[above],
            z_m[above],
            t_c[above],
            td_c[above],
            u_ms[above],
            v_ms[above],
        )

    raw_levels_above_sfc = int(len(p_hpa))
    if np.isfinite(p_sfc_hpa) and np.isfinite(t2m_c):
        p_hpa = np.concatenate(([p_sfc_hpa], p_hpa))
        z_m = np.concatenate(([sfc_elev_m + 2.0], z_m))
        t_c = np.concatenate(([t2m_c], t_c))
        td_c = np.concatenate(([td2m_c], td_c))
        u_ms = np.concatenate(([u10_ms], u_ms))
        v_ms = np.concatenate(([v10_ms], v_ms))

    order = np.argsort(p_hpa)[::-1]
    p_hpa, z_m, t_c, td_c, u_ms, v_ms = (
        p_hpa[order],
        z_m[order],
        t_c[order],
        td_c[order],
        u_ms[order],
        v_ms[order],
    )

    return {
        "valid_time": hyb_valid or sfc_valid,
        "sfc_valid_time": sfc_valid,
        "p_hpa": p_hpa,
        "z_m": z_m,
        "t_c": t_c,
        "td_c": td_c,
        "u_ms": u_ms,
        "v_ms": v_ms,
        "sfc_elev_m": sfc_elev_m,
        "surface": surface,
        "grid_meta": {
            "hybrid_dims": hyb_dims,
            "hybrid_vars": hyb_vars,
            "surface_dims": sfc_dims,
            "surface_vars": sfc_vars,
            "grid_x": hyb_gx,
            "grid_y": hyb_gy,
            "dx_m": hyb_dx if np.isfinite(hyb_dx) else sfc_dx,
            "dy_m": hyb_dy if np.isfinite(hyb_dy) else sfc_dy,
            "levels_above_sfc": raw_levels_above_sfc,
        },
    }


def extract_site_surface_winds(
    surface_nc: Path, target_time_utc: dt.datetime, sites: dict[str, Site]
) -> dict[str, dict[str, float]]:
    """Extract 10 m wind (u, v), gust, 2 m T/Td, and cloud cover for each configured airfield."""
    out: dict[str, dict[str, float]] = {}
    with open_netcdf(surface_nc) as ds_sfc:
        sfc_t, _ = _select_nearest_time(ds_sfc, target_time_utc)
        for icao, site in sites.items():
            col, _, _, _, _ = _locate_grid_column(sfc_t, site.lat, site.lon)
            u10, _ = _scalar(col, ("windums", "eastward_wind", "u10"), ("eastward_wind",))
            v10, _ = _scalar(col, ("windvms", "northward_wind", "v10"), ("northward_wind",))
            gust, _ = _scalar(col, ("windgust", "gust", "wind_speed_of_gust"))
            t_raw, t_u = _scalar(col, ("temperature", "air_temperature", "t2m"), ("air_temperature",))
            tcc_name = _find_name(col.data_vars, ("totalcloudcover", "total_cloud_cover", "cloud_area_fraction"))
            if tcc_name and any(tcc_name.lower().startswith(p) for p in ("low_", "medium_", "high_")):
                tcc_name = next((k for k in col.data_vars if k.lower().startswith("cloud_area_fraction")), None)
            if tcc_name:
                tcc_arr = np.asarray(col[tcc_name].values, dtype=float)
                tcc_raw = float(tcc_arr.reshape(-1)[0]) if tcc_arr.size else float("nan")
                tcc_u = str(col[tcc_name].attrs.get("units", ""))
            else:
                tcc_raw, tcc_u = float("nan"), ""
            out[icao] = {
                "u10_ms": u10,
                "v10_ms": v10,
                "wind_gust_ms": gust,
                "t2m_c": float(_to_degc(np.array([t_raw]), t_u)[0]),
                "total_cloud_pct": _to_cloud_pct(tcc_raw, tcc_u),
            }
    return out
