"""Multi-station FMI AWS observation ingestion and MEPS surface verification."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fmiopendata.wfs import download_stored_query

from thermal_forecast.ingest.meps import (
    _locate_grid_column,
    _scalar,
    _select_nearest_time,
    _to_cloud_pct,
    _to_degc,
    open_netcdf,
)
from thermal_forecast.ingest.sounding import iso_z, to_utc

AWS_QUERY = "fmi::observations::weather::multipointcoverage"


def fetch_aws_observations(
    target_time_utc: dt.datetime,
    bbox_lonlat: tuple[float, float, float, float] = (21.5, 60.05, 25.39, 61.93),
    window_hours: int = 2,
) -> pd.DataFrame:
    """Fetch hourly FMI AWS observations inside bbox near target_time_utc."""
    target = to_utc(target_time_utc)
    start_dt = target - dt.timedelta(hours=window_hours)
    end_dt = target + dt.timedelta(hours=1)
    bbox_str = ",".join(f"{v:.2f}" for v in bbox_lonlat)

    resp = download_stored_query(
        AWS_QUERY,
        args=[
            f"bbox={bbox_str}",
            f"starttime={iso_z(start_dt)}",
            f"endtime={iso_z(end_dt)}",
            "timestep=60",
        ],
    )

    if not resp.data:
        return pd.DataFrame()

    # Select timestamp closest to target that has at least 5 stations with finite temperature.
    candidates: list[tuple[float, dt.datetime, int]] = []
    for ts, station_map in resp.data.items():
        ts_utc = to_utc(ts)
        n_valid_t = sum(
            1
            for vals in station_map.values()
            if "Air temperature" in vals and np.isfinite(float(vals["Air temperature"]["value"]))
        )
        candidates.append((abs((ts_utc - target).total_seconds()), ts, n_valid_t))

    viable = [c for c in candidates if c[2] >= 5]
    if not viable:
        viable = [c for c in candidates if c[2] > 0]
    if not viable:
        return pd.DataFrame()

    _, chosen_ts, _ = min(viable, key=lambda c: c[0])
    chosen_ts_utc = to_utc(chosen_ts)
    station_map = resp.data[chosen_ts]

    def _val(d: dict[str, Any], key: str) -> float:
        item = d.get(key)
        if not item:
            return float("nan")
        try:
            return float(item["value"])
        except Exception:
            return float("nan")

    rows: list[dict[str, Any]] = []
    for station_name, params in station_map.items():
        meta = resp.location_metadata.get(station_name, {})
        lat = float(meta.get("latitude", float("nan")))
        lon = float(meta.get("longitude", float("nan")))
        fmisid = meta.get("fmisid")
        if not (np.isfinite(lat) and np.isfinite(lon)):
            continue
        rows.append(
            {
                "obs_time_utc": iso_z(chosen_ts_utc),
                "station_name": station_name,
                "fmisid": int(fmisid) if fmisid is not None else -1,
                "lat": lat,
                "lon": lon,
                "t2m_c": _val(params, "Air temperature"),
                "td2m_c": _val(params, "Dew-point temperature"),
                "rh_pct": _val(params, "Relative humidity"),
                "wind_speed_ms": _val(params, "Wind speed"),
                "wind_gust_ms": _val(params, "Gust speed"),
                "wind_dir_deg": _val(params, "Wind direction"),
                "snow_depth_cm": _val(params, "Snow depth"),
                "cloud_oktas": _val(params, "Cloud amount"),
                "mslp_hpa": _val(params, "Pressure (msl)"),
            }
        )

    return pd.DataFrame(rows)


def verify_meps_against_aws(
    surface_nc: Path,
    aws_df: pd.DataFrame,
    origin_time: dt.datetime | None,
    valid_time: dt.datetime,
    out_parquet: Path | None = None,
) -> pd.DataFrame:
    """Compare MEPS surface forecast against all AWS stations and optionally append to Parquet."""
    if aws_df.empty:
        return pd.DataFrame()

    origin_str = iso_z(origin_time) if origin_time else "unknown"
    valid_str = iso_z(valid_time)
    records: list[dict[str, Any]] = []

    with open_netcdf(surface_nc) as ds_sfc:
        sfc_t, _ = _select_nearest_time(ds_sfc, valid_time)
        for row in aws_df.itertuples(index=False):
            col, _, _, _, _ = _locate_grid_column(sfc_t, row.lat, row.lon)
            t_raw, t_u = _scalar(col, ("temperature", "air_temperature", "t2m"), ("air_temperature",))
            td_raw, td_u = _scalar(col, ("dewpoint", "dew_point", "td2m"), ("dew_point_temperature",))
            u10, _ = _scalar(col, ("windums", "eastward_wind", "u10"), ("eastward_wind",))
            v10, _ = _scalar(col, ("windvms", "northward_wind", "v10"), ("northward_wind",))
            gust, _ = _scalar(col, ("windgust", "gust", "wind_speed_of_gust"))
            tcc_name = next((k for k in col.data_vars if k.lower().startswith("cloud_area_fraction")), None)
            if tcc_name:
                tcc_arr = np.asarray(col[tcc_name].values, dtype=float)
                tcc_pct = _to_cloud_pct(float(tcc_arr.reshape(-1)[0]) if tcc_arr.size else float("nan"), str(col[tcc_name].attrs.get("units", "")))
            else:
                tcc_pct = float("nan")

            m_t = float(_to_degc(np.array([t_raw]), t_u)[0])
            m_td = float(_to_degc(np.array([td_raw]), td_u)[0])
            m_spd = math.hypot(u10, v10) if (np.isfinite(u10) and np.isfinite(v10)) else float("nan")

            records.append(
                {
                    "origin_time_utc": origin_str,
                    "valid_time_utc": valid_str,
                    "obs_time_utc": row.obs_time_utc,
                    "fmisid": int(row.fmisid),
                    "station_name": row.station_name,
                    "lat": float(row.lat),
                    "lon": float(row.lon),
                    "obs_t2m_c": float(row.t2m_c),
                    "meps_t2m_c": m_t,
                    "bias_t_c": m_t - float(row.t2m_c) if np.isfinite(row.t2m_c) else float("nan"),
                    "obs_td2m_c": float(row.td2m_c),
                    "meps_td2m_c": m_td,
                    "bias_td_c": m_td - float(row.td2m_c) if np.isfinite(row.td2m_c) else float("nan"),
                    "obs_wind_ms": float(row.wind_speed_ms),
                    "meps_wind_ms": m_spd,
                    "bias_wind_ms": m_spd - float(row.wind_speed_ms) if np.isfinite(row.wind_speed_ms) else float("nan"),
                    "obs_gust_ms": float(row.wind_gust_ms),
                    "meps_gust_ms": gust,
                    "bias_gust_ms": gust - float(row.wind_gust_ms) if (np.isfinite(row.wind_gust_ms) and np.isfinite(gust)) else float("nan"),
                    "snow_depth_cm": float(row.snow_depth_cm),
                    "meps_tcc_pct": tcc_pct,
                }
            )

    ver_df = pd.DataFrame(records)
    if out_parquet is not None and not ver_df.empty:
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        if out_parquet.exists():
            prev = pd.read_parquet(out_parquet)
            combined = pd.concat([prev, ver_df], ignore_index=True)
        else:
            combined = ver_df
        combined = combined.drop_duplicates(
            subset=["origin_time_utc", "valid_time_utc", "fmisid"], keep="last"
        ).reset_index(drop=True)
        combined.to_parquet(out_parquet, index=False)

    return ver_df


def soil_bowen_multiplier(rain_7d_mm: float | None) -> float:
    """Scale boreal Bowen ratio by 7-day antecedent rainfall (dry heats faster, wet cools)."""
    if rain_7d_mm is None or not np.isfinite(rain_7d_mm):
        return 1.0
    r = float(rain_7d_mm)
    if r < 5.0:
        return 1.15
    if r < 20.0:
        return 1.00
    if r < 45.0:
        return 0.80
    return 0.65


def fetch_regional_surface_state(
    target_time_utc: dt.datetime,
    bbox_lonlat: tuple[float, float, float, float] = (21.5, 60.05, 25.39, 61.93),
) -> dict[str, Any]:
    """Fetch regional median AWS snow depth (cm) and 7-day rainfall (mm) for Bowen scaling."""
    snow_median_cm: float | None = None
    rain_7d_median_mm: float | None = None

    try:
        aws_df = fetch_aws_observations(target_time_utc, bbox_lonlat=bbox_lonlat, window_hours=3)
        if not aws_df.empty and "snow_depth_cm" in aws_df.columns:
            sv = aws_df["snow_depth_cm"].dropna()
            sv = sv[sv >= 0.0]
            if not sv.empty:
                snow_median_cm = float(sv.median())
    except Exception:
        pass

    try:
        end_dt = to_utc(target_time_utc)
        start_dt = end_dt - dt.timedelta(days=7)
        bbox_str = ",".join(f"{v:.2f}" for v in bbox_lonlat)
        resp = download_stored_query(
            "fmi::observations::weather::daily::multipointcoverage",
            args=[
                f"bbox={bbox_str}",
                f"starttime={iso_z(start_dt)}",
                f"endtime={iso_z(end_dt)}",
            ],
        )
        station_totals: dict[str, float] = {}
        for _, st_map in resp.data.items():
            for st_name, params in st_map.items():
                item = params.get("Precipitation amount") or params.get("rrday")
                if not item:
                    continue
                try:
                    val = float(item["value"])
                except Exception:
                    continue
                # FMI encodes trace/no-rain daily precipitation as -1 on some stations
                if np.isfinite(val):
                    station_totals[st_name] = station_totals.get(st_name, 0.0) + max(0.0, val)
        if station_totals:
            rain_7d_median_mm = float(np.median(list(station_totals.values())))
    except Exception:
        pass

    return {
        "snow_median_cm": snow_median_cm,
        "rain_7d_median_mm": rain_7d_median_mm,
        "soil_bowen_mult": soil_bowen_multiplier(rain_7d_median_mm),
    }
