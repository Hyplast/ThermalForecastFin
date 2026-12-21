"""Fetch Jokioinen Ilmala radiosonde soundings via FMI Open Data WFS."""

from __future__ import annotations

import datetime as dt
from typing import Any

import metpy.calc as mpcalc
import numpy as np
from fmiopendata.wfs import download_stored_query
from metpy.units import units

SOUNDING_QUERY = "fmi::observations::weather::sounding::multipointcoverage"


def to_utc(ts: dt.datetime) -> dt.datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def iso_z(ts: dt.datetime) -> str:
    return to_utc(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_float_array(obj: Any, attr: str) -> np.ndarray | None:
    raw = getattr(obj, attr, None)
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=float).reshape(-1)
    return arr if arr.size else None


def _estimate_hypsometric_alt_m(
    p_hpa: np.ndarray, t_c: np.ndarray, sfc_elev_m: float = 104.0
) -> np.ndarray:
    """Rough hypsometric altitude (m MSL) fallback when sounding lacks altitudes."""
    if len(p_hpa) == 0:
        return np.array([], dtype=float)
    alt = np.full_like(p_hpa, np.nan, dtype=float)
    alt[0] = sfc_elev_m
    rd_over_g = 287.05 / 9.80665
    for i in range(1, len(p_hpa)):
        if p_hpa[i] > 0 and p_hpa[i - 1] > 0 and np.isfinite(t_c[i]) and np.isfinite(t_c[i - 1]):
            t_mean_k = 0.5 * (t_c[i] + t_c[i - 1]) + 273.15
            alt[i] = alt[i - 1] + rd_over_g * t_mean_k * np.log(p_hpa[i - 1] / p_hpa[i])
    return alt


def parse_sounding_object(
    chosen: Any,
    place: str = "Jokioinen",
    sfc_elev_m: float = 104.0,
) -> dict[str, Any]:
    """Safely align and parse a single fmiopendata Sounding object."""
    nominal = to_utc(chosen.nominal_time)
    raw_launch = getattr(chosen, "start_time", None)
    if isinstance(raw_launch, dt.datetime):
        launch_time = to_utc(raw_launch)
        launch_estimated = False
    else:
        launch_time = nominal - dt.timedelta(minutes=45)
        launch_estimated = True

    p_raw = _to_float_array(chosen, "pressures")
    t_raw = _to_float_array(chosen, "temperatures")
    td_raw = _to_float_array(chosen, "dew_points")
    ws_raw = _to_float_array(chosen, "wind_speeds")
    wd_raw = _to_float_array(chosen, "wind_directions")
    alt_raw = _to_float_array(chosen, "altitudes")

    if p_raw is None or t_raw is None:
        raise RuntimeError(f"Sounding {chosen.id} missing pressures or temperatures.")

    # Align to the shortest present array; fmiopendata 0.5.0 can drop/shift rows near the top
    # when nil/NaN tokens appear in gml:doubleOrNilReasonTupleList.
    lengths = [len(a) for a in (p_raw, t_raw, td_raw, ws_raw, wd_raw, alt_raw) if a is not None]
    n = min(lengths)

    p = p_raw[:n]
    t = t_raw[:n]
    td = td_raw[:n] if td_raw is not None else np.full(n, np.nan, dtype=float)
    ws = ws_raw[:n] if ws_raw is not None else np.full(n, np.nan, dtype=float)
    wd = wd_raw[:n] if wd_raw is not None else np.full(n, np.nan, dtype=float)
    alt = alt_raw[:n] if alt_raw is not None else np.full(n, np.nan, dtype=float)

    # Stop before any unphysical pressure jump indicating column desynchronization.
    dp = np.diff(p)
    bad_jumps = np.where((dp > 5.0) | (p[1:] <= 0.0) | (np.abs(t[1:]) > 100.0))[0]
    if bad_jumps.size > 0:
        cut = int(bad_jumps[0]) + 1
        p, t, td, ws, wd, alt = p[:cut], t[:cut], td[:cut], ws[:cut], wd[:cut], alt[:cut]

    valid = np.isfinite(p) & (p > 0.0) & np.isfinite(t)
    p, t, td, ws, wd, alt = p[valid], t[valid], td[valid], ws[valid], wd[valid], alt[valid]
    order = np.argsort(p)[::-1]
    p, t, td, ws, wd, alt = p[order], t[order], td[order], ws[order], wd[order], alt[order]

    if not np.any(np.isfinite(alt)):
        alt = _estimate_hypsometric_alt_m(p, t, sfc_elev_m=sfc_elev_m)

    u = np.full_like(p, np.nan)
    v = np.full_like(p, np.nan)
    w_ok = np.isfinite(ws) & np.isfinite(wd)
    if np.any(w_ok):
        u_q, v_q = mpcalc.wind_components(ws[w_ok] * units("m/s"), wd[w_ok] * units.degrees)
        u[w_ok] = u_q.to("m/s").magnitude
        v[w_ok] = v_q.to("m/s").magnitude

    return {
        "name": chosen.name or place,
        "id": chosen.id,
        "nominal_time": nominal,
        "launch_time": launch_time,
        "launch_time_estimated": launch_estimated,
        "sfc_elev_m": float(alt[0]) if len(alt) and np.isfinite(alt[0]) else sfc_elev_m,
        "p_hpa": p,
        "z_m": alt,
        "t_c": t,
        "td_c": td,
        "u_ms": u,
        "v_ms": v,
    }


def fetch_sounding_for_window(
    place: str,
    start_utc: dt.datetime,
    end_utc: dt.datetime,
    sfc_elev_m: float = 104.0,
    prefer_hour_utc: int | None = None,
) -> dict[str, Any]:
    """Fetch a sounding within [start_utc, end_utc], preferring synoptic or given hour."""
    snd_resp = download_stored_query(
        SOUNDING_QUERY,
        args=[
            f"place={place}",
            f"starttime={iso_z(start_utc)}",
            f"endtime={iso_z(end_utc)}",
        ],
    )
    if not snd_resp.soundings:
        raise RuntimeError(f"No soundings returned for {place} in {iso_z(start_utc)}..{iso_z(end_utc)}.")

    if prefer_hour_utc is not None:
        exact = [
            s for s in snd_resp.soundings
            if s.nominal_time is not None and to_utc(s.nominal_time).hour == prefer_hour_utc
        ]
        candidates = exact if exact else snd_resp.soundings
        chosen = min(candidates, key=lambda s: abs(to_utc(s.nominal_time).hour - prefer_hour_utc))
    else:
        synoptic = [
            s for s in snd_resp.soundings
            if s.nominal_time is not None and to_utc(s.nominal_time).hour in (0, 12)
        ]
        candidates = synoptic if synoptic else snd_resp.soundings
        chosen = max(candidates, key=lambda s: to_utc(s.nominal_time))

    return parse_sounding_object(chosen, place=place, sfc_elev_m=sfc_elev_m)


def fetch_latest_jokioinen_sounding(
    place: str = "Jokioinen",
    lookback_hours: int = 36,
    sfc_elev_m: float = 104.0,
) -> dict[str, Any]:
    """Fetch the latest synoptic (00Z/12Z) sounding and record nominal & launch time."""
    end_dt = dt.datetime.now(dt.timezone.utc)
    start_dt = end_dt - dt.timedelta(hours=lookback_hours)
    return fetch_sounding_for_window(place, start_dt, end_dt, sfc_elev_m=sfc_elev_m)
