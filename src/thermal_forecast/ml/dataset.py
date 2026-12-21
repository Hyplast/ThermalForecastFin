"""Historical soaring ML dataset builder joining IGC flights with FMI 12Z soundings & AWS."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from fmiopendata.wfs import download_stored_query

from thermal_forecast.ingest.sounding import fetch_sounding_for_window, iso_z, to_utc
from thermal_forecast.physics.thermo import compute_profile_diagnostics

FEATURE_COLS: list[str] = [
    "sfc_t_c",
    "sfc_td_c",
    "dewpoint_depression_c",
    "sblcl_m_agl",
    "mllcl_m_agl",
    "ccl_m_agl",
    "trigger_temp_c",
    "zi_m_agl",
    "cape_jkg",
    "cin_jkg",
    "shear_600m_ms",
    "dir_shear_600m_deg",
    "sfc_wind_ms",
    "wind_850hpa_ms",
    "lapse_0_1500m_ckm",
    "lapse_1500_3000m_ckm",
    "dd_850hpa_c",
    "dd_700hpa_c",
    "doy_sin",
    "doy_cos",
    "cloud_pct",
    "wind_gust_ms",
    "snow_depth_cm",
]


def _interp_at_p(p_hpa: np.ndarray, values: np.ndarray, target_p: float) -> float:
    ok = np.isfinite(p_hpa) & np.isfinite(values)
    if np.count_nonzero(ok) < 2:
        return float("nan")
    p_asc = p_hpa[ok][::-1]
    v_asc = values[ok][::-1]
    if target_p < p_asc[0] or target_p > p_asc[-1]:
        return float("nan")
    return float(np.interp(target_p, p_asc, v_asc))


def _interp_at_z_agl(z_agl: np.ndarray, values: np.ndarray, target_z: float) -> float:
    ok = np.isfinite(z_agl) & np.isfinite(values)
    if np.count_nonzero(ok) < 2:
        return float("nan")
    z_ok, v_ok = z_agl[ok], values[ok]
    order = np.argsort(z_ok)
    z_ok, v_ok = z_ok[order], v_ok[order]
    if target_z < z_ok[0] or target_z > z_ok[-1]:
        return float("nan")
    return float(np.interp(target_z, z_ok, v_ok))


def extract_ml_features(
    prof: dict[str, Any],
    diag: dict[str, Any],
    ts_utc: dt.datetime,
    aws_extra: dict[str, float] | None = None,
) -> dict[str, float]:
    """Extract identical tabular physics features for both training and live inference."""
    p = np.asarray(prof["p_hpa"], dtype=float)
    t = np.asarray(prof["t_c"], dtype=float)
    td = np.asarray(prof["td_c"], dtype=float)
    u = np.asarray(prof["u_ms"], dtype=float)
    v = np.asarray(prof["v_ms"], dtype=float)
    z = np.asarray(prof.get("z_m", np.full_like(p, np.nan)), dtype=float)
    order = np.argsort(p)[::-1]
    p, t, td, u, v, z = p[order], t[order], td[order], u[order], v[order], z[order]

    sfc_elev = float(prof.get("sfc_elev_m", z[0] if len(z) and np.isfinite(z[0]) else 104.0))
    if np.count_nonzero(np.isfinite(z)) >= 2:
        z_agl = np.maximum(0.0, z - sfc_elev)
    else:
        z_agl = np.maximum(0.0, 44330.0 * (1.0 - (p / p[0]) ** (1.0 / 5.255)))

    t_sfc = float(diag.get("sfc_t_c", float("nan")))
    td_sfc = float(diag.get("sfc_td_c", float("nan")))
    dd_sfc = (t_sfc - td_sfc) if (np.isfinite(t_sfc) and np.isfinite(td_sfc)) else float("nan")

    u_sfc = float(diag.get("sfc_u_ms", float("nan")))
    v_sfc = float(diag.get("sfc_v_ms", float("nan")))
    sfc_wind = math.hypot(u_sfc, v_sfc) if (np.isfinite(u_sfc) and np.isfinite(v_sfc)) else float("nan")

    u850 = _interp_at_p(p, u, 850.0)
    v850 = _interp_at_p(p, v, 850.0)
    w850 = math.hypot(u850, v850) if (np.isfinite(u850) and np.isfinite(v850)) else float("nan")

    t850 = _interp_at_p(p, t, 850.0)
    td850 = _interp_at_p(p, td, 850.0)
    dd850 = (t850 - td850) if (np.isfinite(t850) and np.isfinite(td850)) else float("nan")

    t700 = _interp_at_p(p, t, 700.0)
    td700 = _interp_at_p(p, td, 700.0)
    dd700 = (t700 - td700) if (np.isfinite(t700) and np.isfinite(td700)) else float("nan")

    t0 = _interp_at_z_agl(z_agl, t, float(z_agl[0]))
    t1500 = _interp_at_z_agl(z_agl, t, 1500.0)
    t3000 = _interp_at_z_agl(z_agl, t, 3000.0)
    lapse_0_1500 = (t0 - t1500) / 1.5 if (np.isfinite(t0) and np.isfinite(t1500)) else float("nan")
    lapse_1500_3000 = (t1500 - t3000) / 1.5 if (np.isfinite(t1500) and np.isfinite(t3000)) else float("nan")

    doy = to_utc(ts_utc).timetuple().tm_yday
    doy_sin = math.sin(2.0 * math.pi * doy / 365.25)
    doy_cos = math.cos(2.0 * math.pi * doy / 365.25)

    extra = aws_extra or {}
    sfc_meta = prof.get("surface") or {}

    cloud_pct = extra.get("cloud_pct", sfc_meta.get("total_cloud_pct", float("nan")))
    gust_ms = extra.get("wind_gust_ms", sfc_meta.get("wind_gust_ms", float("nan")))
    snow_cm = extra.get("snow_depth_cm", float("nan"))

    return {
        "sfc_t_c": t_sfc,
        "sfc_td_c": td_sfc,
        "dewpoint_depression_c": dd_sfc,
        "sblcl_m_agl": float(diag.get("sblcl_m_agl", float("nan"))),
        "mllcl_m_agl": float(diag.get("mllcl_m_agl", float("nan"))),
        "ccl_m_agl": float(diag.get("ccl_m_agl", float("nan"))),
        "trigger_temp_c": float(diag.get("trigger_temp_c", float("nan"))),
        "zi_m_agl": float(diag.get("zi_m_agl", float("nan"))),
        "cape_jkg": float(diag.get("cape_jkg", float("nan"))),
        "cin_jkg": float(diag.get("cin_jkg", float("nan"))),
        "shear_600m_ms": float(diag.get("shear_600m_ms", float("nan"))),
        "dir_shear_600m_deg": float(diag.get("dir_shear_600m_deg", float("nan"))),
        "sfc_wind_ms": sfc_wind,
        "wind_850hpa_ms": w850,
        "lapse_0_1500m_ckm": lapse_0_1500,
        "lapse_1500_3000m_ckm": lapse_1500_3000,
        "dd_850hpa_c": dd850,
        "dd_700hpa_c": dd700,
        "doy_sin": doy_sin,
        "doy_cos": doy_cos,
        "cloud_pct": float(cloud_pct) if cloud_pct is not None else float("nan"),
        "wind_gust_ms": float(gust_ms) if gust_ms is not None else float("nan"),
        "snow_depth_cm": float(snow_cm) if snow_cm is not None else float("nan"),
    }


def _fetch_jokioinen_aws_12z(date_obj: dt.date) -> dict[str, float]:
    start = dt.datetime.combine(date_obj, dt.time(11, 0), tzinfo=dt.timezone.utc)
    end = dt.datetime.combine(date_obj, dt.time(13, 0), tzinfo=dt.timezone.utc)
    out = {"cloud_pct": float("nan"), "wind_gust_ms": float("nan"), "snow_depth_cm": float("nan")}
    try:
        resp = download_stored_query(
            "fmi::observations::weather::multipointcoverage",
            args=[
                "place=Jokioinen",
                f"starttime={iso_z(start)}",
                f"endtime={iso_z(end)}",
                "timestep=60",
            ],
        )
        if not resp.data:
            return out
        target = dt.datetime.combine(date_obj, dt.time(12, 0), tzinfo=dt.timezone.utc)
        ts = min(resp.data.keys(), key=lambda t: abs((to_utc(t) - target).total_seconds()))
        for _, vals in resp.data[ts].items():
            if "Cloud amount" in vals:
                v = float(vals["Cloud amount"]["value"])
                if np.isfinite(v) and 0.0 <= v <= 8.0:
                    out["cloud_pct"] = v / 8.0 * 100.0
            if "Gust speed" in vals:
                v = float(vals["Gust speed"]["value"])
                if np.isfinite(v):
                    out["wind_gust_ms"] = v
            if "Snow depth" in vals:
                v = float(vals["Snow depth"]["value"])
                if np.isfinite(v) and v >= 0.0:
                    out["snow_depth_cm"] = v
            break
    except Exception:
        pass
    return out


def fetch_historical_day_features(date_str: str) -> dict[str, Any] | None:
    """Fetch 12Z Jokioinen sounding + AWS extras for a single YYYY-MM-DD date."""
    try:
        d = dt.date.fromisoformat(date_str)
        start = dt.datetime.combine(d, dt.time(9, 0), tzinfo=dt.timezone.utc)
        end = dt.datetime.combine(d, dt.time(15, 0), tzinfo=dt.timezone.utc)
        prof = fetch_sounding_for_window(
            "Jokioinen", start, end, sfc_elev_m=104.0, prefer_hour_utc=12
        )
        if len(prof["p_hpa"]) < 10:
            return None
        diag = compute_profile_diagnostics(prof)
        aws_extra = _fetch_jokioinen_aws_12z(d)
        feats = extract_ml_features(prof, diag, prof["nominal_time"], aws_extra=aws_extra)
        feats["date"] = date_str
        feats["sounding_nominal_utc"] = iso_z(prof["nominal_time"])
        return feats
    except Exception:
        return None


def _select_balanced_days(daily: pd.DataFrame, max_days: int) -> pd.DataFrame:
    if len(daily) <= max_days:
        return daily.sort_values("date").reset_index(drop=True)
    years = sorted(daily["year"].unique())
    per_year = max(1, max_days // len(years))
    chosen_parts = []
    for y in years:
        sub = daily[daily["year"] == y].sort_values("flights", ascending=False).head(per_year)
        chosen_parts.append(sub)
    chosen = pd.concat(chosen_parts, ignore_index=True)
    if len(chosen) < max_days:
        remaining = daily[~daily["date"].isin(chosen["date"])].sort_values("flights", ascending=False)
        chosen = pd.concat([chosen, remaining.head(max_days - len(chosen))], ignore_index=True)
    return chosen.sort_values("date").reset_index(drop=True)


FMI_QUOTA_PROBE_URL = "https://opendata.fmi.fi/wfs?service=WFS&version=2.0.0&request=GetCapabilities"


def _wait_for_fmi_quota(min_remaining: int = 200, timeout: int = 15) -> None:
    """Probe FMI WFS rolling 5-min rate-limit headers and sleep until quota is sufficient."""
    while True:
        try:
            resp = requests.get(FMI_QUOTA_PROBE_URL, timeout=timeout)
        except Exception as exc:
            print(f"  [quota probe warning] {exc}; sleeping 10s...", flush=True)
            time.sleep(10.0)
            return

        rem_raw = resp.headers.get("x-5min-ratelimit-remaining")
        rst_raw = resp.headers.get("x-5min-ratelimit-reset")
        if rem_raw is None:
            return
        try:
            remaining = int(float(rem_raw))
            reset_s = float(rst_raw) if rst_raw is not None else 60.0
        except ValueError:
            return

        if resp.status_code == 429 or remaining < min_remaining:
            wait_s = max(5.0, reset_s + 3.0)
            print(
                f"  [FMI quota] remaining={remaining}/1000 (< {min_remaining}), "
                f"sleeping {wait_s:.0f}s for reset...",
                flush=True,
            )
            time.sleep(wait_s)
            continue
        return


def _save_dataset_checkpoint(combined: pd.DataFrame, out_parquet: Path) -> pd.DataFrame:
    if combined.empty:
        return combined
    combined = combined.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_parquet, index=False)
    return combined


def _fetch_chunk_rows(
    chunk_df: pd.DataFrame, workers: int
) -> tuple[list[dict[str, Any]], list[str]]:
    targets_by_date = {r["date"]: r for r in chunk_df.to_dict(orient="records")}
    rows: list[dict[str, Any]] = []
    failed_dates: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        future_map = {ex.submit(fetch_historical_day_features, d): d for d in targets_by_date}
        for fut in concurrent.futures.as_completed(future_map):
            d = future_map[fut]
            res = fut.result()
            if res is not None:
                tinfo = targets_by_date[d]
                res["year"] = int(tinfo["year"])
                res["flights"] = int(tinfo["flights"])
                res["is_flyable"] = int(tinfo["is_flyable"])
                res["igc_p90_max_alt_m"] = float(tinfo["igc_p90_max_alt_m"])
                res["igc_max_alt_m"] = float(tinfo["igc_max_alt_m"])
                res["igc_median_climb_p90_ms"] = float(tinfo["igc_median_climb_p90_ms"])
                ml_lcl = res.get("mllcl_m_agl", float("nan"))
                res["alt_residual_m"] = (
                    res["igc_p90_max_alt_m"] - (ml_lcl + 104.0)
                    if (np.isfinite(ml_lcl) and np.isfinite(res["igc_p90_max_alt_m"]))
                    else float("nan")
                )
                rows.append(res)
            else:
                failed_dates.append(d)
    return rows, failed_dates


def build_historical_soaring_dataset(
    igc_parquet: Path,
    out_parquet: Path,
    min_flights_per_day: int = 5,
    max_days: int = 300,
    non_flying_days: int = 100,
    batch_limit: int = 0,
    chunk_size: int = 40,
    workers: int = 2,
) -> pd.DataFrame:
    """Build a resumable 2022-2026 training Parquet with header-driven FMI quota pacing.

    batch_limit <= 0 processes all selected missing dates in checkpointed chunks.
    """
    igc = pd.read_parquet(igc_parquet).dropna(subset=["date"]).copy()
    igc["year"] = igc["date"].str.slice(0, 4).astype(int)
    igc = igc[(igc["year"] >= 2022) & (igc["year"] <= 2026)]
    all_flight_dates = set(igc["date"].astype(str).tolist())

    daily = (
        igc.groupby(["date", "year"], as_index=False)
        .agg(
            flights=("filename", "count"),
            igc_p90_max_alt_m=("max_alt_m", lambda s: float(s.dropna().quantile(0.9)) if not s.dropna().empty else float("nan")),
            igc_max_alt_m=("max_alt_m", "max"),
            igc_median_climb_p90_ms=("climb_p90_ms", "median"),
        )
    )
    daily = daily[daily["flights"] >= min_flights_per_day].copy()
    daily["is_flyable"] = 1
    selected = _select_balanced_days(daily, max_days=max_days)

    if non_flying_days > 0:
        neg_candidates: list[dict[str, Any]] = []
        max_existing_date = dt.date.fromisoformat(max(all_flight_dates)) if all_flight_dates else dt.date(2026, 9, 30)
        for yr in range(2022, 2027):
            cur = dt.date(yr, 4, 1)
            end_d = min(dt.date(yr, 9, 30), max_existing_date)
            while cur <= end_d:
                ds = cur.isoformat()
                if ds not in all_flight_dates:
                    neg_candidates.append(
                        {
                            "date": ds,
                            "year": yr,
                            "flights": 0,
                            "igc_p90_max_alt_m": float("nan"),
                            "igc_max_alt_m": float("nan"),
                            "igc_median_climb_p90_ms": float("nan"),
                            "is_flyable": 0,
                        }
                    )
                cur += dt.timedelta(days=1)
        if neg_candidates:
            neg_df = pd.DataFrame(neg_candidates)
            rng = np.random.default_rng(42)
            years_neg = sorted(neg_df["year"].unique())
            per_yr = max(1, non_flying_days // len(years_neg))
            chosen_neg = []
            for yr in years_neg:
                sub = neg_df[neg_df["year"] == yr]
                k = min(len(sub), per_yr)
                idx = rng.choice(len(sub), size=k, replace=False)
                chosen_neg.append(sub.iloc[idx])
            neg_sel = pd.concat(chosen_neg, ignore_index=True)
            selected = pd.concat([selected, neg_sel], ignore_index=True)

    existing_df = pd.read_parquet(out_parquet) if out_parquet.exists() else pd.DataFrame()
    if not existing_df.empty and "is_flyable" not in existing_df.columns:
        existing_df["is_flyable"] = (existing_df["flights"] >= min_flights_per_day).astype(int)
    done_dates = set(existing_df["date"].astype(str).tolist()) if not existing_df.empty else set()
    existing_year_counts = (
        existing_df["year"].value_counts().to_dict() if (not existing_df.empty and "year" in existing_df.columns) else {}
    )

    todo = selected[~selected["date"].isin(done_dates)].copy()
    if not todo.empty:
        todo["_yr_count"] = todo["year"].map(lambda y: int(existing_year_counts.get(y, 0)))
        todo = todo.sort_values(["_yr_count", "flights"], ascending=[True, False]).drop(
            columns=["_yr_count"]
        )
        if batch_limit is not None and batch_limit > 0:
            todo = todo.head(batch_limit)

    combined = existing_df.copy()
    if not todo.empty:
        total_todo = len(todo)
        n_chunks = math.ceil(total_todo / max(1, chunk_size))
        print(f"Fetching FMI 12Z soundings + AWS for {total_todo} day(s) in {n_chunks} chunk(s) (chunk={chunk_size}, workers={workers})...", flush=True)
        for ci in range(n_chunks):
            start_i = ci * chunk_size
            chunk = todo.iloc[start_i : start_i + chunk_size]
            _wait_for_fmi_quota(min_remaining=250)
            rows, failed = _fetch_chunk_rows(chunk, workers=workers)
            if failed and len(rows) < 0.6 * len(chunk):
                _wait_for_fmi_quota(min_remaining=400)
                retry_chunk = chunk[chunk["date"].isin(failed)]
                retry_rows, _ = _fetch_chunk_rows(retry_chunk, workers=workers)
                rows.extend(retry_rows)

            parts = [p for p in (combined, pd.DataFrame(rows)) if not p.empty]
            combined = _save_dataset_checkpoint(pd.concat(parts, ignore_index=True), out_parquet) if parts else combined
            print(
                f"  chunk {ci + 1}/{n_chunks}: +{len(rows)}/{len(chunk)} valid "
                f"(checkpoint total={len(combined)} days)",
                flush=True,
            )

    return combined
