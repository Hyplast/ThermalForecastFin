"""MET Norway THREDDS 30-member MEPS lagged ensemble confidence extractor."""

from __future__ import annotations

import datetime as dt
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import requests
import xarray as xr

from thermal_forecast.ingest.sounding import iso_z, to_utc
from thermal_forecast.physics.grid2d import _magnus_dewpoint_c

THREDDS_CATALOG_URL = "https://thredds.met.no/thredds/catalog/mepslatest/catalog.xml"
THREDDS_DODSC_BASE = "https://thredds.met.no/thredds/dodsC/mepslatest"


def discover_latest_meps_ensemble_url(timeout: int = 15) -> str:
    """Return OPeNDAP URL of the newest 30-member MEPS lagged ensemble file."""
    resp = requests.get(THREDDS_CATALOG_URL, timeout=timeout)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    names = sorted(
        el.attrib.get("name", "")
        for el in root.iter()
        if el.attrib.get("name", "").startswith("meps_lagged_6_h_latest_2_5km_")
        and el.attrib.get("name", "").endswith(".nc")
    )
    if not names:
        raise RuntimeError("No MEPS lagged ensemble files found on MET Norway THREDDS.")
    return f"{THREDDS_DODSC_BASE}/{names[-1]}"


def classify_confidence(lcl_spread_m: float, tcc_std_pct: float, wind_spread_ms: float) -> str:
    """Classify forecast confidence from 30-member P90-P10 spread and cloud std dev."""
    if lcl_spread_m < 250.0 and tcc_std_pct < 20.0 and wind_spread_ms < 2.0:
        return "HIGH"
    if lcl_spread_m < 550.0 and tcc_std_pct < 35.0 and wind_spread_ms < 3.5:
        return "MEDIUM"
    return "LOW"


def _col_values(ds_sub: xr.Dataset, var_name: str, n_times: int) -> np.ndarray | None:
    if var_name not in ds_sub.data_vars:
        return None
    arr = np.asarray(ds_sub[var_name].values, dtype=float)
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        arr = arr[None, :] if n_times == 1 else arr[:, None]
    return arr


def fetch_meps_ensemble_spread(
    valid_times_utc: list[dt.datetime],
    lat: float,
    lon: float,
    url: str | None = None,
) -> dict[str, Any]:
    """Slice a single (time, 30 members) column from MET Norway THREDDS OPeNDAP."""
    ens_url = url or discover_latest_meps_ensemble_url()
    source_file = ens_url.rsplit("/", 1)[-1]

    with xr.open_dataset(ens_url) as ds:
        lat_2d = np.asarray(ds["latitude"].values, dtype=float)
        lon_2d = np.asarray(ds["longitude"].values, dtype=float)
        dist2 = (lat_2d - lat) ** 2 + ((lon_2d - lon) * np.cos(np.deg2rad(lat))) ** 2
        iy, ix = np.unravel_index(int(np.argmin(dist2)), dist2.shape)

        t_vals = np.atleast_1d(ds["time"].values).astype("datetime64[s]")
        t_indices = [
            int(np.argmin(np.abs(t_vals - np.datetime64(to_utc(vt).replace(tzinfo=None), "s"))))
            for vt in valid_times_utc
        ]
        n_times = len(t_indices)
        sub = ds.isel(time=t_indices, y=int(iy), x=int(ix))

        t2m_raw = _col_values(sub, "air_temperature_2m", n_times)
        rh2m_raw = _col_values(sub, "relative_humidity_2m", n_times)
        u10 = _col_values(sub, "x_wind_10m", n_times)
        v10 = _col_values(sub, "y_wind_10m", n_times)
        gust = _col_values(sub, "wind_speed_of_gust", n_times)
        tcc_raw = _col_values(sub, "cloud_area_fraction", n_times)

    n_members = int(t2m_raw.shape[1]) if t2m_raw is not None else 0
    t2m_c = (t2m_raw - 273.15) if (t2m_raw is not None and np.nanmedian(t2m_raw) > 150.0) else t2m_raw
    rh_frac = (rh2m_raw / 100.0) if (rh2m_raw is not None and np.nanmax(rh2m_raw) > 1.5) else rh2m_raw
    td2m_c = _magnus_dewpoint_c(t2m_c, rh_frac) if (t2m_c is not None and rh_frac is not None) else None
    lcl_m = np.maximum(0.0, 125.0 * (t2m_c - td2m_c)) if (t2m_c is not None and td2m_c is not None) else None
    wspd = np.hypot(u10, v10) if (u10 is not None and v10 is not None) else None
    tcc_pct = (tcc_raw * 100.0) if (tcc_raw is not None and np.nanmax(tcc_raw) <= 1.5) else tcc_raw

    frames: list[dict[str, Any]] = []
    for i, vt in enumerate(valid_times_utc):
        def _spread(arr: np.ndarray | None) -> tuple[float, float, float, float]:
            if arr is None:
                return (float("nan"), float("nan"), float("nan"), float("nan"))
            row = arr[i]
            row = row[np.isfinite(row)]
            if row.size == 0:
                return (float("nan"), float("nan"), float("nan"), float("nan"))
            p10, p50, p90 = np.percentile(row, [10, 50, 90])
            return (float(p10), float(p50), float(p90), float(p90 - p10))

        l10, l50, l90, l_spr = _spread(lcl_m)
        t10, t50, t90, t_spr = _spread(t2m_c)
        w10, w50, w90, w_spr = _spread(wspd)
        g10, g50, g90, g_spr = _spread(gust)
        tcc_std = (
            float(np.nanstd(tcc_pct[i])) if (tcc_pct is not None and np.isfinite(tcc_pct[i]).any()) else float("nan")
        )
        conf = classify_confidence(
            l_spr if np.isfinite(l_spr) else 999.0,
            tcc_std if np.isfinite(tcc_std) else 50.0,
            w_spr if np.isfinite(w_spr) else 9.0,
        )
        frames.append(
            {
                "valid_utc": iso_z(vt),
                "confidence": conf,
                "lcl_p10_m": l10,
                "lcl_p50_m": l50,
                "lcl_p90_m": l90,
                "lcl_spread_m": l_spr,
                "t2m_spread_c": t_spr,
                "wind_p50_ms": w50,
                "wind_spread_ms": w_spr,
                "gust_p50_ms": g50,
                "gust_spread_ms": g_spr,
                "tcc_std_pct": tcc_std,
            }
        )

    return {
        "source_file": source_file,
        "n_members": n_members,
        "frames": frames,
    }
