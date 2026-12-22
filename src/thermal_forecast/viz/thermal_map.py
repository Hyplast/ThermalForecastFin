"""Interactive self-contained Leaflet thermal forecast map with site meteograms."""

from __future__ import annotations

import base64
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from thermal_forecast.config import RadiosondeConfig, Site, latlon_to_epsg3067
from thermal_forecast.ingest.sounding import iso_z
from thermal_forecast.physics.grid2d import CU_SKY_COLORS, CU_SKY_LABELS, render_layer_png_b64
from thermal_forecast.physics.thermo import compute_winch_score, winch_runway_components

try:
    HELSINKI_TZ = ZoneInfo("Europe/Helsinki")
except Exception:
    HELSINKI_TZ = dt.timezone(dt.timedelta(hours=2))

PUSH_API_BASE = "https://thermal-forecast-push.sseveri.workers.dev"

_SKY_PRIORITY: dict[int, str] = {
    2: "Good XC Cu",
    3: "Congestus / OD",
    1: "Flat Cu",
    4: "Blue / Dry",
    0: "No Thermals",
}


def write_forecast_summary_json(payload: dict[str, Any], output_json: Path) -> Path:
    """Write a compact summary.json consumed by the Web Push notification Worker."""
    frames = payload.get("frames") or []
    site_series = payload.get("site_series") or {}
    forecast_date = frames[0]["valid_utc"][:10] if frames and frames[0].get("valid_utc") else ""

    sites_out: dict[str, Any] = {}
    overall_peak_w = 0.0
    overall_peak_zi = 0.0
    overall_max_fly = 0.0
    best_sky_rank = -1
    sky_rank_order = [0, 4, 1, 3, 2]

    for icao, ss in site_series.items():
        summary = ss.get("summary") or {}
        fly_vals: list[float] = []
        for fr in frames:
            for card in fr.get("sites") or []:
                if card.get("icao") == icao:
                    if card.get("ml_flyability_pct") is not None:
                        fly_vals.append(float(card["ml_flyability_pct"]))
                    sc = int(card.get("sky_code") or 0)
                    if sc in sky_rank_order:
                        r = sky_rank_order.index(sc)
                        if r > best_sky_rank:
                            best_sky_rank = r
        max_fly = max(fly_vals) if fly_vals else 0.0
        peak_w = float(summary.get("peak_w_star_ms") or 0.0)
        peak_zi = float(summary.get("peak_zi_m") or 0.0)
        overall_peak_w = max(overall_peak_w, peak_w)
        overall_peak_zi = max(overall_peak_zi, peak_zi)
        overall_max_fly = max(overall_max_fly, max_fly)
        sites_out[icao] = {
            "name": ss.get("name") or icao,
            "best_status": summary.get("best_status") or "NO-GO",
            "best_score": float(summary.get("best_score") or 0.0),
            "peak_w_star_ms": round(peak_w, 2),
            "peak_zi_m": round(peak_zi, 0),
            "max_gust_ms": round(float(summary.get("max_gust_ms") or 0.0), 1),
            "flyable_window": summary.get("flyable_window") or "No window",
            "max_ml_flyability_pct": round(max_fly, 1),
        }

    best_sky_code = sky_rank_order[best_sky_rank] if best_sky_rank >= 0 else 0
    best_sky_label = CU_SKY_LABELS.get(best_sky_code, "No Thermals")
    flyable_overall = any(
        s["best_status"] in ("GO", "MARGINAL")
        and s["peak_w_star_ms"] >= 0.9
        and (s["max_ml_flyability_pct"] >= 50.0 or s["peak_w_star_ms"] >= 1.3)
        for s in sites_out.values()
    )

    doc = {
        "forecast_date": forecast_date,
        "origin_utc": payload.get("origin_utc") or "latest",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "peak_w_star_ms": round(overall_peak_w, 2),
        "peak_zi_m": round(overall_peak_zi, 0),
        "ml_flyability_pct": round(overall_max_fly, 1),
        "best_sky_label": best_sky_label,
        "flyable_overall": bool(flyable_overall),
        "sites": sites_out,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_json

LAYER_SPECS: list[dict[str, Any]] = [
    {
        "key": "w_star",
        "field": "w_star_ms",
        "label": "Thermal Climb (w*)",
        "unit": "m/s",
        "cmap": "plasma",
        "vmin": 0.0,
        "vmax": 3.5,
        "desc": "Deardorff convective velocity scale (SW + boreal Bowen ratio)",
    },
    {
        "key": "zi",
        "field": "zi_m_agl",
        "label": "Thermal Top (zi)",
        "unit": "m AGL",
        "cmap": "turbo",
        "vmin": 0.0,
        "vmax": 2500.0,
        "desc": "Dry convective top from MEPS hybrid profile (+0.5 K excess)",
    },
    {
        "key": "lcl",
        "field": "lcl_m_agl",
        "label": "Cloud Base (LCL)",
        "unit": "m AGL",
        "cmap": "viridis",
        "vmin": 0.0,
        "vmax": 2500.0,
        "desc": "Surface Espy LCL height above ground",
    },
    {
        "key": "convergence",
        "field": "convergence_1e4",
        "label": "10 m Convergence",
        "unit": "×10⁻⁴ s⁻¹",
        "cmap": "RdBu_r",
        "vmin": -2.5,
        "vmax": 2.5,
        "desc": "Positive (red) = converging air / sea-breeze lift lines",
    },
    {
        "key": "gust",
        "field": "wind_gust_ms",
        "label": "10 m Wind Gust",
        "unit": "m/s",
        "cmap": "magma_r",
        "vmin": 0.0,
        "vmax": 16.0,
        "desc": "Peak hourly 10 m gust speed",
    },
    {
        "key": "tcc",
        "field": "tcc_pct",
        "label": "Total Cloud Cover",
        "unit": "%",
        "cmap": "Blues",
        "vmin": 0.0,
        "vmax": 100.0,
        "desc": "Total sky cloud fraction (shading indicator)",
    },
    {
        "key": "bowen",
        "field": "bowen_2d",
        "label": "Boreal Bowen (CORINE 2024)",
        "unit": "H/LE",
        "cmap": "YlOrRd",
        "vmin": 0.0,
        "vmax": 1.4,
        "desc": "SYKE CORINE 2024 spatial Bowen ratio (lakes ~0.05, peat ~0.35, pine/esker ~1.0+)",
    },
    {
        "key": "od_risk",
        "field": "od_risk_pct",
        "label": "OD / Shower Risk",
        "unit": "%",
        "cmap": "YlOrRd",
        "vmin": 0.0,
        "vmax": 100.0,
        "desc": "Overdevelopment, CuNim & rain-shower risk (CAPE + precipitation)",
    },
    {
        "key": "cu_sky",
        "field": "cu_sky_code",
        "label": "Cumulus / Sky Type",
        "unit": "0–4",
        "cmap": "cu_sky_discrete",
        "vmin": 0.0,
        "vmax": 4.0,
        "desc": "Gray=None • Blue=Dry • Green=Cumulus XC • Amber=Spread-Out • Red=OD/Showers",
    },
]

ML_LAYER_SPECS: list[dict[str, Any]] = [
    {
        "key": "ml_top",
        "field": "ml_thermal_top_m",
        "label": "ML Thermal Top (P50)",
        "unit": "m MSL",
        "cmap": "turbo",
        "vmin": 0.0,
        "vmax": 2800.0,
        "desc": "CQR LightGBM calibrated thermal top (LOYO-validated on IGC flights)",
    },
    {
        "key": "ml_climb",
        "field": "ml_pg_climb_ms",
        "label": "ML Climb Rate (P50)",
        "unit": "m/s",
        "cmap": "plasma",
        "vmin": 0.0,
        "vmax": 4.5,
        "desc": "CQR LightGBM calibrated P90 30s climb rate (damped over water)",
    },
]

ML_FLYABILITY_SPEC: dict[str, Any] = {
    "key": "ml_flyability",
    "field": "ml_flyability_pct",
    "label": "ML Flyability Prob",
    "unit": "%",
    "cmap": "RdYlGn",
    "vmin": 0.0,
    "vmax": 100.0,
    "desc": "LOYO LightGBM probability of a ≥5-flight Finnish soaring day",
}


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return round(v, 4) if math.isfinite(v) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _colorbar_css(cmap_name: str, steps: int = 9) -> str:
    if cmap_name == "cu_sky_discrete":
        stops = []
        n = len(CU_SKY_COLORS)
        for i, col in enumerate(CU_SKY_COLORS):
            stops.append(f"{col} {i * (100 / n):.0f}%")
            stops.append(f"{col} {(i + 1) * (100 / n):.0f}%")
        return f"linear-gradient(90deg, {', '.join(stops)})"

    import matplotlib

    cmap = matplotlib.colormaps[cmap_name]
    colors = []
    for i in range(steps):
        frac = i / (steps - 1)
        r, g, b, _ = [int(round(c * 255)) for c in cmap(frac)]
        colors.append(f"rgb({r},{g},{b}) {int(round(frac * 100))}%")
    return f"linear-gradient(90deg, {', '.join(colors)})"


def _local_hhmm(ts_utc: dt.datetime) -> str:
    loc = ts_utc.astimezone(HELSINKI_TZ)
    return loc.strftime("%H:%M")


def summarize_site_daylight(
    site_frames: list[dict[str, Any]],
    time_labels_local: list[str],
) -> dict[str, Any]:
    """Summarize peak soaring/wind metrics and flyable window for one airfield."""
    if not site_frames:
        return {
            "peak_w_star_ms": 0.0,
            "peak_zi_m": 0.0,
            "peak_lcl_m": 0.0,
            "max_wind_ms": 0.0,
            "max_gust_ms": 0.0,
            "best_score": 0.0,
            "best_status": "NO-GO",
            "flyable_window": "No window",
        }

    def _safe_max(key: str) -> float:
        vals = [float(f[key]) for f in site_frames if f.get(key) is not None and math.isfinite(float(f[key]))]
        return max(vals) if vals else 0.0

    best_score = _safe_max("score")
    if any(f.get("status") == "GO" for f in site_frames):
        best_status = "GO"
    elif any(f.get("status") == "MARGINAL" for f in site_frames):
        best_status = "MARGINAL"
    else:
        best_status = "NO-GO"

    conv_idx = [
        i for i, f in enumerate(site_frames)
        if f.get("status") != "NO-GO" and float(f.get("w_star_ms", 0.0) or 0.0) >= 0.4
    ]
    winch_idx = [i for i, f in enumerate(site_frames) if f.get("status") != "NO-GO"]

    if conv_idx:
        # Longest contiguous thermal + winch window
        best_run = [conv_idx[0]]
        cur_run = [conv_idx[0]]
        for idx in conv_idx[1:]:
            if idx == cur_run[-1] + 1:
                cur_run.append(idx)
            else:
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                cur_run = [idx]
        if len(cur_run) > len(best_run):
            best_run = cur_run
        flyable_window = (
            f"{time_labels_local[best_run[0]]}–{time_labels_local[best_run[-1]]}"
            if len(best_run) > 1
            else time_labels_local[best_run[0]]
        )
    elif winch_idx:
        flyable_window = "Winch only (no thermals)"
    else:
        flyable_window = "No window"

    return {
        "peak_w_star_ms": _safe_max("w_star_ms"),
        "peak_zi_m": _safe_max("zi_m"),
        "peak_lcl_m": _safe_max("lcl_m"),
        "max_wind_ms": _safe_max("wind_speed_ms"),
        "max_gust_ms": _safe_max("wind_gust_ms"),
        "best_score": best_score,
        "best_status": best_status,
        "flyable_window": flyable_window,
    }


def _aggregate_igc_hotspots(igc_parquet: Path | None) -> list[dict[str, Any]]:
    if igc_parquet is None or not igc_parquet.exists():
        return []
    df = pd.read_parquet(igc_parquet)
    if df.empty:
        return []
    df = df.dropna(subset=["takeoff_lat", "takeoff_lon"]).copy()
    df["lat_bin"] = (df["takeoff_lat"] / 0.08).round() * 0.08
    df["lon_bin"] = (df["takeoff_lon"] / 0.15).round() * 0.15

    hotspots: list[dict[str, Any]] = []
    for (_, _), grp in df.groupby(["lat_bin", "lon_bin"]):
        if len(grp) < 5:
            continue
        sites_clean = grp["site"].fillna("").replace({"": "(unnamed)", "?": "(unnamed)"})
        top_site = str(sites_clean.value_counts().index[0])
        climbs = grp["climb_p90_ms"].dropna()
        alts = grp["max_alt_m"].dropna()
        hotspots.append(
            {
                "lat": float(grp["takeoff_lat"].median()),
                "lon": float(grp["takeoff_lon"].median()),
                "flights": int(len(grp)),
                "top_site": top_site,
                "p90_max_alt_m": float(alts.quantile(0.9)) if not alts.empty else None,
                "median_climb_p90_ms": float(climbs.median()) if not climbs.empty else None,
            }
        )
    hotspots.sort(key=lambda h: h["flights"], reverse=True)
    return hotspots


def build_thermal_map_html(
    fields_2d: dict[str, Any],
    sites: dict[str, Site],
    radiosonde_cfg: RadiosondeConfig,
    output_html: Path,
    origin_time: dt.datetime | None = None,
    skewt_png: Path | None = None,
    aws_summary: dict[str, Any] | None = None,
    igc_parquet: Path | None = None,
    shear_600m_ms: float = float("nan"),
    ml_forecast: dict[str, Any] | None = None,
    ensemble_spread: dict[str, Any] | None = None,
    airspace_geojson: Path | None = None,
    live_notams: dict[str, Any] | None = None,
) -> Path:
    """Write a self-contained interactive Leaflet HTML thermal map with site meteograms."""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    x_m = fields_2d["x_m"]
    y_m = fields_2d["y_m"]
    lat = fields_2d["lat"]
    lon = fields_2d["lon"]
    bounds = fields_2d["bounds"]
    y_asc = fields_2d["y_ascending"]
    valid_times: list[dt.datetime] = fields_2d["valid_times"]

    active_specs = list(LAYER_SPECS)
    if fields_2d.get("has_ml_2d"):
        active_specs.extend(ML_LAYER_SPECS)
    if fields_2d.get("has_ml_flyability"):
        active_specs.append(ML_FLYABILITY_SPEC)
    layers_meta = [
        {
            "key": spec["key"],
            "label": spec["label"],
            "unit": spec["unit"],
            "vmin": spec["vmin"],
            "vmax": spec["vmax"],
            "desc": spec["desc"],
            "gradient": _colorbar_css(spec["cmap"]),
        }
        for spec in active_specs
    ]

    step_ny, step_nx = max(1, len(y_m) // 11), max(1, len(x_m) // 11)
    frames: list[dict[str, Any]] = []
    time_labels_local: list[str] = []
    per_site_frames: dict[str, list[dict[str, Any]]] = {icao: [] for icao in sites}

    for valid_dt, f in zip(valid_times, fields_2d["steps"]):
        if "bowen_2d" not in f:
            f["bowen_2d"] = fields_2d.get("bowen_2d", np.full((len(y_m), len(x_m)), 0.7))
        if "water_frac_2d" not in f:
            f["water_frac_2d"] = fields_2d.get("water_frac_2d", np.zeros((len(y_m), len(x_m))))
        if "od_risk_pct" not in f:
            f["od_risk_pct"] = np.zeros((len(y_m), len(x_m)))
        if "cape_jkg" not in f:
            f["cape_jkg"] = np.zeros((len(y_m), len(x_m)))
        if "precip_mmh" not in f:
            f["precip_mmh"] = np.zeros((len(y_m), len(x_m)))
        if "cu_sky_code" not in f:
            f["cu_sky_code"] = np.zeros((len(y_m), len(x_m)), dtype=np.int8)
        loc_dt = valid_dt.astimezone(HELSINKI_TZ)
        tz_abbr = loc_dt.tzname() or "EET"
        loc_hhmm = _local_hhmm(valid_dt)
        time_labels_local.append(loc_hhmm)

        overlays = {
            spec["key"]: render_layer_png_b64(
                f[spec["field"]],
                spec["cmap"],
                spec["vmin"],
                spec["vmax"],
                y_ascending=y_asc,
                alpha_scale=0.78,
            )
            for spec in active_specs
        }

        vectors: list[dict[str, Any]] = []
        for iy in range(step_ny // 2, len(y_m), step_ny):
            for ix in range(step_nx // 2, len(x_m), step_nx):
                u = float(f["u10_ms"][iy, ix])
                v = float(f["v10_ms"][iy, ix])
                if not (math.isfinite(u) and math.isfinite(v)):
                    continue
                spd = math.hypot(u, v)
                dir_to = (math.degrees(math.atan2(u, v)) + 360.0) % 360.0
                vectors.append(
                    {
                        "lat": float(lat[iy, ix]),
                        "lon": float(lon[iy, ix]),
                        "spd": round(spd, 1),
                        "dir_to": round(dir_to, 0),
                    }
                )

        site_cards: list[dict[str, Any]] = []
        for icao, site in sites.items():
            sx, sy = latlon_to_epsg3067(site.lat, site.lon)
            ix = int(np.argmin(np.abs(x_m - sx)))
            iy = int(np.argmin(np.abs(y_m - sy)))
            u = float(f["u10_ms"][iy, ix])
            v = float(f["v10_ms"][iy, ix])
            gust = float(f["wind_gust_ms"][iy, ix])
            rc = winch_runway_components(u, v, site.runways_deg)
            gust_f = (
                max(0.0, gust - rc["wind_speed_ms"])
                if (math.isfinite(gust) and math.isfinite(rc["wind_speed_ms"]))
                else float("nan")
            )
            score, status = compute_winch_score(
                rc["wind_speed_ms"], gust, rc["crosswind_ms"], shear_600m_ms
            )
            card = {
                "icao": icao,
                "name": site.name,
                "lat": site.lat,
                "lon": site.lon,
                "wind_speed_ms": rc["wind_speed_ms"],
                "wind_gust_ms": gust,
                "gust_factor_ms": gust_f,
                "wind_dir_deg": rc["wind_dir_deg"],
                "best_runway": rc["best_runway"],
                "headwind_ms": rc["headwind_ms"],
                "crosswind_ms": rc["crosswind_ms"],
                "score": round(score, 0),
                "status": status,
                "t2m_c": float(f["t2m_c"][iy, ix]),
                "lcl_m": float(f["lcl_m_agl"][iy, ix]),
                "zi_m": float(f["zi_m_agl"][iy, ix]),
                "w_star_ms": float(f["w_star_ms"][iy, ix]),
                "pg_climb_ms": float(f["pg_climb_ms"][iy, ix]),
                "tcc_pct": float(f["tcc_pct"][iy, ix]),
                "sw_wm2": float(f["sw_wm2"][iy, ix]),
                "bowen": float(f["bowen_2d"][iy, ix]),
                "water_pct": float(f["water_frac_2d"][iy, ix] * 100.0),
                "cape_jkg": float(f["cape_jkg"][iy, ix]),
                "precip_mmh": float(f["precip_mmh"][iy, ix]),
                "od_risk_pct": float(f["od_risk_pct"][iy, ix]),
                "od_label": "HIGH" if float(f["od_risk_pct"][iy, ix]) >= 60.0 else ("MOD" if float(f["od_risk_pct"][iy, ix]) >= 25.0 else "LOW"),
                "sky_code": int(round(float(f["cu_sky_code"][iy, ix]))),
                "sky_label": CU_SKY_LABELS.get(int(round(float(f["cu_sky_code"][iy, ix]))), "No Thermals"),
                "ml_top_m": float(f["ml_thermal_top_m"][iy, ix]) if "ml_thermal_top_m" in f else None,
                "ml_climb_ms": float(f["ml_pg_climb_ms"][iy, ix]) if "ml_pg_climb_ms" in f else None,
                "ml_flyability_pct": float(f["ml_flyability_pct"][iy, ix]) if "ml_flyability_pct" in f else None,
            }
            site_cards.append(card)
            per_site_frames[icao].append(card)

        lead_h = (valid_dt - origin_time).total_seconds() / 3600.0 if origin_time else None
        sw_med = float(np.nanmedian(f["sw_wm2"])) if np.isfinite(f["sw_wm2"]).any() else 0.0
        w_max = float(np.nanmax(f["w_star_ms"])) if np.isfinite(f["w_star_ms"]).any() else 0.0
        tcc_med = float(np.nanmedian(f["tcc_pct"])) if np.isfinite(f["tcc_pct"]).any() else 0.0
        # Compact 41x41 probe grid ([::2, ::2]) for click-anywhere inspection
        pr_step = max(1, len(y_m) // 40)
        def _q(arr: np.ndarray | None, dec: int = 1) -> list[list[float | None]]:
            if arr is None:
                return []
            sub = arr[::pr_step, ::pr_step]
            return [[round(float(v), dec) if math.isfinite(float(v)) else None for v in row] for row in sub]

        probe_frame = {
            "w": _q(f.get("w_star_ms"), 2),
            "zi": _q(f.get("zi_m_agl"), 0),
            "lcl": _q(f.get("lcl_m_agl"), 0),
            "spd": _q(f.get("wind_speed_ms"), 1),
            "gust": _q(f.get("wind_gust_ms"), 1),
            "tcc": _q(f.get("tcc_pct"), 0),
            "sky": _q(f.get("cu_sky_code"), 0),
            "od": _q(f.get("od_risk_pct"), 0),
            "mtop": _q(f.get("ml_thermal_top_m"), 0),
            "mcl": _q(f.get("ml_pg_climb_ms"), 2),
            "mfly": _q(f.get("ml_flyability_pct"), 0),
        }
        frames.append(
            {
                "valid_utc": iso_z(valid_dt),
                "label": f"{loc_dt.strftime('%Y-%m-%d %H:%M')} {tz_abbr} ({valid_dt.strftime('%H:%MZ')})",
                "label_short": f"{loc_dt.strftime('%d.%m %H:%M')} {tz_abbr}",
                "local_hhmm": loc_hhmm,
                "lead_h": round(lead_h, 1) if lead_h is not None else None,
                "sw_med": round(sw_med, 0),
                "w_max": round(w_max, 2),
                "tcc_med": round(tcc_med, 0),
                "overlays": overlays,
                "vectors": vectors,
                "sites": site_cards,
                "probe": probe_frame,
            }
        )

    site_series: dict[str, Any] = {}
    for icao, site in sites.items():
        sframes = per_site_frames[icao]
        site_series[icao] = {
            "icao": icao,
            "name": site.name,
            "times_local": time_labels_local,
            "w_star_ms": [sf["w_star_ms"] for sf in sframes],
            "pg_climb_ms": [sf["pg_climb_ms"] for sf in sframes],
            "zi_m": [sf["zi_m"] for sf in sframes],
            "lcl_m": [sf["lcl_m"] for sf in sframes],
            "wind_speed_ms": [sf["wind_speed_ms"] for sf in sframes],
            "wind_gust_ms": [sf["wind_gust_ms"] for sf in sframes],
            "crosswind_ms": [sf["crosswind_ms"] for sf in sframes],
            "tcc_pct": [sf["tcc_pct"] for sf in sframes],
            "sw_wm2": [sf["sw_wm2"] for sf in sframes],
            "score": [sf["score"] for sf in sframes],
            "status": [sf["status"] for sf in sframes],
            "summary": summarize_site_daylight(sframes, time_labels_local),
        }

    skewt_b64 = ""
    if skewt_png is not None and skewt_png.exists():
        skewt_b64 = "data:image/png;base64," + base64.b64encode(skewt_png.read_bytes()).decode("ascii")

    hotspots = _aggregate_igc_hotspots(igc_parquet)
    airspace_data: dict[str, Any] = {}
    if airspace_geojson is not None and airspace_geojson.exists():
        airspace_data = json.loads(airspace_geojson.read_text(encoding="utf-8"))

    pr_step = max(1, len(y_m) // 40)
    b_src = fields_2d.get("bowen_2d")
    bowen_probe = (
        [[round(float(v), 2) if math.isfinite(float(v)) else None for v in row] for row in b_src[::pr_step, ::pr_step]]
        if b_src is not None
        else []
    )

    payload = _clean_json(
        {
            "origin_utc": iso_z(origin_time) if origin_time else "latest",
            "center": [radiosonde_cfg.lat, radiosonde_cfg.lon],
            "bounds": bounds,
            "bowen": fields_2d.get("effective_bowen_ratio"),
            "snow_cm": fields_2d.get("snow_cm"),
            "rain_7d_mm": fields_2d.get("rain_7d_mm"),
            "soil_bowen_mult": fields_2d.get("soil_bowen_mult", 1.0),
            "bowen_probe": bowen_probe,
            "sky_labels": CU_SKY_LABELS,
            "airspace": airspace_data,
            "live_notams": live_notams or {},
            "radiosonde": {
                "name": radiosonde_cfg.name,
                "wmo_id": radiosonde_cfg.wmo_id,
                "lat": radiosonde_cfg.lat,
                "lon": radiosonde_cfg.lon,
            },
            "layers": layers_meta,
            "frames": frames,
            "site_series": site_series,
            "hotspots": hotspots,
            "aws": aws_summary or {},
            "ml": ml_forecast or {},
            "ensemble": ensemble_spread or {},
            "surface_bias": fields_2d.get("surface_bias_applied") or {},
            "skewt_b64": skewt_b64,
        }
    )

    default_layer = "w_star" if any((fr["w_max"] or 0.0) >= 0.25 for fr in frames) else "gust"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Finland Thermal Forecast Map — Jokioinen 200×200 km</title>
  <link rel="manifest" href="/manifest.webmanifest" />
  <meta name="theme-color" content="#0f172a" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
  <meta name="apple-mobile-web-app-title" content="Thermal FI" />
  <link rel="apple-touch-icon" href="/icon-192.png" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    html, body, #map {{ margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
    .panel {{
      position: absolute; z-index: 1000;
      background: rgba(15, 23, 42, 0.90);
      backdrop-filter: blur(10px);
      color: #f1f5f9;
      border: 1px solid rgba(148, 163, 184, 0.25);
      border-radius: 12px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.42);
      padding: 10px 12px;
    }}
    #sidebar {{ top: 12px; left: 12px; width: 294px; max-height: calc(100% - 84px); overflow-y: auto; }}
    #sidebar h1 {{ font-size: 14px; margin: 0 0 1px; font-weight: 700; }}
    #sidebar .sub {{ font-size: 10.5px; color: #94a3b8; margin-bottom: 6px; }}
    .section-title {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.7px; color: #94a3b8; margin: 7px 0 4px; font-weight: 600; }}
    #layer-buttons {{ display: grid; grid-template-columns: 1fr 1fr; gap: 4px; }}
    .layer-btn {{
      display: block; width: 100%; text-align: left;
      background: rgba(30, 41, 59, 0.78); color: #e2e8f0;
      border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 7px;
      padding: 5px 6px; margin-bottom: 0; cursor: pointer;
      font-size: 11px; line-height: 1.2; transition: all 0.15s;
    }}
    .layer-btn:hover {{ background: rgba(51, 65, 85, 0.92); }}
    .layer-btn.active {{ background: #2563eb; border-color: #60a5fa; color: #fff; font-weight: 600; }}
    .toggle-row {{ display: flex; align-items: center; gap: 6px; font-size: 11.5px; margin: 2px 0; cursor: pointer; color: #cbd5e1; }}
    .toggle-row input {{ accent-color: #3b82f6; cursor: pointer; }}
    .slider-row {{ display: flex; align-items: center; gap: 8px; font-size: 11px; color: #cbd5e1; }}
    .slider-row input {{ flex: 1; accent-color: #3b82f6; }}
    #site-select {{
      width: 100%; padding: 6px 8px; border-radius: 8px; font-size: 12px;
      background: #1e293b; color: #f1f5f9; border: 1px solid #475569; cursor: pointer;
    }}
    .action-btn {{
      width: 100%; margin-top: 7px; padding: 7px 10px;
      background: #0f766e; color: #fff; border: 1px solid #2dd4bf55;
      border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer;
    }}
    .action-btn:hover {{ background: #115e59; }}
    #legend {{ top: 12px; right: 12px; width: 225px; }}
    #legend .title {{ font-size: 12px; font-weight: 600; margin-bottom: 4px; }}
    #legend .desc {{ font-size: 10px; color: #94a3b8; margin-bottom: 7px; line-height: 1.3; }}
    #legend .bar {{ height: 10px; border-radius: 5px; border: 1px solid rgba(255,255,255,0.2); }}
    #legend .ticks {{ display: flex; justify-content: space-between; font-size: 10px; color: #cbd5e1; margin-top: 3px; }}
    #timebar {{
      bottom: 24px; left: 50%; transform: translateX(-50%);
      display: flex; align-items: center; gap: 10px; width: min(620px, calc(100% - 32px));
    }}
    #playbtn {{
      background: #2563eb; color: #fff; border: none; border-radius: 8px;
      padding: 6px 11px; font-size: 12px; font-weight: 600; cursor: pointer; min-width: 66px;
    }}
    #timeslider {{ flex: 1; accent-color: #3b82f6; }}
    #timelabel {{ font-size: 11.5px; font-weight: 600; white-space: nowrap; }}
    #stats-pill {{
      margin-top: 7px; padding: 6px 8px; border-radius: 8px;
      background: rgba(30, 41, 59, 0.72); font-size: 11px; color: #cbd5e1; line-height: 1.45;
    }}
    #meteogram-drawer {{
      display: none; right: 12px; bottom: 82px; width: min(460px, calc(100% - 308px));
      padding: 12px 14px;
    }}
    #meteogram-drawer.open {{ display: block; }}
    #meteo-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
    #meteo-title {{ font-size: 13px; font-weight: 700; }}
    #meteo-sub {{ font-size: 10.5px; color: #94a3b8; margin-bottom: 6px; }}
    #meteo-close {{ background: #334155; color: #fff; border: none; border-radius: 6px; padding: 3px 8px; cursor: pointer; font-size: 11px; }}
    .meteo-svg {{ width: 100%; height: auto; display: block; margin-bottom: 6px; background: rgba(30,41,59,0.5); border-radius: 6px; cursor: pointer; }}
    .badge {{ display: inline-block; padding: 1px 6px; border-radius: 6px; font-size: 10px; font-weight: 700; color: #fff; }}
    .badge-GO {{ background: #16a34a; }}
    .badge-MARGINAL {{ background: #d97706; }}
    .badge-NO-GO {{ background: #dc2626; }}
    .badge-HIGH {{ background: #16a34a; }}
    .badge-MEDIUM {{ background: #d97706; }}
    .badge-LOW {{ background: #dc2626; }}
    .site-pin {{
      display: flex; align-items: center; gap: 3px;
      background: rgba(15, 23, 42, 0.90); color: #f8fafc;
      border: 1.5px solid #94a3b8; border-radius: 6px;
      padding: 2px 5px; font-size: 10px; font-weight: 700; white-space: nowrap;
      box-shadow: 0 2px 6px rgba(0,0,0,0.45);
    }}
    .site-pin.GO {{ border-color: #22c55e; }}
    .site-pin.MARGINAL {{ border-color: #f59e0b; }}
    .site-pin.NO-GO {{ border-color: #ef4444; }}
    .wind-arrow {{ font-size: 14px; font-weight: 700; text-align: center; line-height: 14px; color: #f8fafc; text-shadow: 0 0 3px #000, 0 0 3px #000; pointer-events: none; }}
    #modal, #notam-modal, #push-modal {{
      display: none; position: fixed; inset: 0; z-index: 2000;
      background: rgba(2, 6, 23, 0.78); backdrop-filter: blur(4px);
      align-items: center; justify-content: center; padding: 20px;
    }}
    #modal.open, #notam-modal.open, #push-modal.open {{ display: flex; }}
    #modal-card, #notam-modal-card, #push-modal-card {{
      background: #0f172a; border: 1px solid #334155; border-radius: 14px;
      max-width: 920px; width: min(920px, 100%); max-height: 92vh; overflow-y: auto; padding: 16px 20px; color: #f1f5f9;
    }}
    #push-modal-card {{ max-width: 460px; }}
    #modal-card img {{ max-width: 100%; border-radius: 8px; background: #fff; margin-top: 8px; }}
    #modal-close, #notam-modal-close, #push-modal-close {{ float: right; background: #334155; color: #fff; border: none; border-radius: 6px; padding: 5px 10px; cursor: pointer; }}
    .push-field {{ margin: 10px 0; }}
    .push-field label {{ display: block; font-size: 11px; color: #94a3b8; margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.5px; }}
    .push-field select {{ width: 100%; padding: 8px 10px; border-radius: 8px; background: #1e293b; color: #f1f5f9; border: 1px solid #475569; font-size: 13px; }}
    #push-ios-tip {{
      display: none; margin: 10px 0; padding: 10px 12px; border-radius: 8px;
      background: rgba(217, 119, 6, 0.16); border: 1px solid rgba(245, 158, 11, 0.5);
      font-size: 12px; line-height: 1.45; color: #fde68a;
    }}
    #push-status {{ margin-top: 10px; font-size: 12px; color: #cbd5e1; min-height: 18px; }}
    .notam-item {{
      border: 1px solid #334155; background: rgba(30, 41, 59, 0.78);
      border-radius: 8px; padding: 8px 10px; margin-bottom: 8px; font-size: 12px; line-height: 1.45;
    }}
    .notam-item.poly {{ border-left: 3px solid #f97316; }}
    #notam-meta, .notam-item span:not(.badge), .notam-item b {{ background: transparent; }}
    .notam-item a {{ color: #60a5fa; }}
    #notam-meta a {{ color: #60a5fa; }}
    .leaflet-popup-content-wrapper {{ background: #0f172a; color: #f1f5f9; border: 1px solid #475569; }}
    .leaflet-popup-tip {{ background: #0f172a; }}
    .popup-table {{ font-size: 11.5px; border-collapse: collapse; margin-top: 5px; width: 100%; }}
    .popup-table td {{ padding: 2px 6px 2px 0; }}
    .popup-table td:last-child {{ font-weight: 600; text-align: right; }}
    .popup-btn {{
      margin-top: 6px; width: 100%; padding: 5px 8px; border-radius: 6px;
      background: #2563eb; color: #fff; border: none; font-size: 11px; font-weight: 600; cursor: pointer;
    }}
    #attrib-note {{ position: absolute; bottom: 4px; left: 12px; z-index: 900; font-size: 10px; color: #e2e8f0; background: rgba(15,23,42,0.78); padding: 2px 6px; border-radius: 4px; }}
    #mobile-menu-btn {{
      display: none; position: absolute; top: 10px; left: 10px; z-index: 1250;
      background: rgba(15,23,42,0.92); color: #f8fafc; border: 1px solid #475569;
      border-radius: 8px; padding: 8px 12px; font-size: 13px; font-weight: 700; cursor: pointer;
    }}
    @media (max-width: 768px) {{
      #mobile-menu-btn {{ display: block; }}
      #sidebar {{ display: none; z-index: 1200; top: 50px; left: 8px; width: calc(100vw - 16px); max-height: calc(100vh - 132px); }}
      #sidebar.mobile-open {{ display: block; }}
      #sidebar.mobile-open ~ #legend {{ display: none; }}
      #legend {{ z-index: 950; top: 10px; right: 8px; width: 158px; padding: 7px 9px; }}
      #legend .desc {{ display: none; }}
      #meteogram-drawer {{ left: 8px; right: 8px; bottom: 78px; width: auto; max-height: 48vh; overflow-y: auto; z-index: 1150; }}
      #timebar {{ left: 8px; right: 8px; transform: none; width: auto; max-width: calc(100vw - 16px); bottom: 24px; padding: 6px 8px; gap: 6px; }}
      #playbtn {{ padding: 5px 8px; font-size: 11px; min-width: 56px; }}
      #timelabel {{ font-size: 10.5px; flex-shrink: 0; }}
      .layer-btn {{ padding: 7px 7px; font-size: 11.5px; }}
      .leaflet-bottom.leaflet-right {{ bottom: 72px !important; }}
      .leaflet-control-attribution {{ display: none; }}
      #attrib-note {{ font-size: 8px; left: 6px; right: 6px; bottom: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    }}
  </style>
</head>
<body>
  <div id="map"></div>
  <button id="mobile-menu-btn">☰ Layers</button>

  <div id="sidebar" class="panel">
    <h1>Finland Thermal Map</h1>
    <div class="sub" id="init-sub">MEPS 2.5 km • Jokioinen 200×200 km</div>
    <div class="section-title">Thermal & Weather Layer</div>
    <div id="layer-buttons"></div>
    <div class="section-title">Overlay Opacity</div>
    <div class="slider-row">
      <input type="range" id="opacity-slider" min="0.15" max="1.0" step="0.05" value="0.78" />
      <span id="opacity-val">78%</span>
    </div>
    <div class="section-title">Airfield Meteogram</div>
    <select id="site-select"><option value="">Select site for timeline…</option></select>
    <div class="section-title">Map Overlays</div>
    <label class="toggle-row"><input type="checkbox" id="chk-wind" checked /> 10 m Wind Arrows</label>
    <label class="toggle-row"><input type="checkbox" id="chk-sites" checked /> Winch-Tow Airfields</label>
    <label class="toggle-row"><input type="checkbox" id="chk-igc" /> IGC Thermal Hotspots (2021–2026)</label>
    <label class="toggle-row"><input type="checkbox" id="chk-sat-vis" /> Live Satellite Clouds (MTG Day/Night)</label>
    <label class="toggle-row"><input type="checkbox" id="chk-sat-ir" /> Live Satellite IR / Overdev (10.8 µm)</label>
    <label class="toggle-row"><input type="checkbox" id="chk-radar" /> Live FMI Rain Radar</label>
    <label class="toggle-row"><input type="checkbox" id="chk-notam" checked /> <span id="lbl-notam">Live NOTAMs &amp; Active D·R·P</span></label>
    <label class="toggle-row"><input type="checkbox" id="chk-airspace" /> Finnish Airspace (TMA / CTR)</label>
    <div id="stats-pill"></div>
    <button class="action-btn" id="btn-skewt">📊 Skew-T & AWS Verification</button>
    <button class="action-btn" id="btn-notams" style="background:#b45309;margin-top:6px;">⚠️ Live NOTAMs &amp; Airspace (<span id="notam-btn-cnt">0</span>)</button>
    <button class="action-btn" id="btn-push" style="background:#1d4ed8;margin-top:6px;">🔔 Flyable Day Alerts</button>
  </div>

  <div id="legend" class="panel">
    <div class="title" id="leg-title"></div>
    <div class="desc" id="leg-desc"></div>
    <div class="bar" id="leg-bar"></div>
    <div class="ticks"><span id="leg-min"></span><span id="leg-mid"></span><span id="leg-max"></span></div>
  </div>

  <div id="meteogram-drawer" class="panel">
    <div id="meteo-header">
      <div id="meteo-title">Site Meteogram</div>
      <button id="meteo-close">✕ Close</button>
    </div>
    <div id="meteo-sub"></div>
    <div id="meteo-charts"></div>
    <div style="font-size:10px;color:#94a3b8;">Click any time column in a chart to jump the map slider.</div>
  </div>

  <div id="timebar" class="panel">
    <button id="playbtn">▶ Play</button>
    <input type="range" id="timeslider" min="0" max="0" step="1" value="0" />
    <span id="timelabel"></span>
  </div>

  <div id="attrib-note">© FMI, SYKE CORINE 2024 &amp; EUMETSAT (CC BY 4.0) | NOTAM: ais.fi (verify sky.fintraffic.fi) | Map: OpenTopoMap/OSM</div>

  <div id="modal">
    <div id="modal-card">
      <button id="modal-close">✕ Close</button>
      <h2 style="margin:0 0 6px;font-size:16px;">Jokioinen Radiosonde Skew-T & AWS Verification</h2>
      <div id="aws-stats" style="font-size:12px;color:#cbd5e1;margin-bottom:8px;"></div>
      <img id="skewt-img" alt="Jokioinen Skew-T comparison" />
    </div>
  </div>

  <div id="notam-modal">
    <div id="notam-modal-card">
      <button id="notam-modal-close">✕ Close</button>
      <h2 style="margin:0 0 6px;font-size:16px;">Live Finnish Airspace &amp; NOTAMs (ais.fi)</h2>
      <div id="notam-meta" style="font-size:12px;color:#cbd5e1;margin-bottom:10px;"></div>
      <div id="notam-list"></div>
    </div>
  </div>

  <div id="push-modal">
    <div id="push-modal-card">
      <button id="push-modal-close">✕ Close</button>
      <h2 style="margin:0 0 6px;font-size:16px;">🔔 Flyable Day Alerts</h2>
      <p style="margin:0 0 8px;font-size:12px;color:#cbd5e1;line-height:1.45;">
        Get one browser push notification whenever a flyable thermal day shows up in the forecast — even when this tab is closed. No spam (max 1 alert per flying day).
      </p>
      <div id="push-ios-tip">
        <b>iPhone / iPad setup:</b> Apple requires PWA mode for Web Push. Tap <b>Share (↑) → Add to Home Screen</b>, open <b>Thermal FI</b> from your Home Screen, and then tap Enable Alerts.
      </div>
      <div class="push-field">
        <label for="push-site">Airfield / Area</label>
        <select id="push-site">
          <option value="ANY">Any Southern Finland airfield</option>
        </select>
      </div>
      <div class="push-field">
        <label for="push-preset">Notification Threshold</label>
        <select id="push-preset">
          <option value="relaxed">Any decent thermal day (w* ≥ 0.9 m/s, Fly ≥ 50%)</option>
          <option value="standard" selected>Good thermal / XC day (w* ≥ 1.2 m/s, Fly ≥ 65%)</option>
          <option value="strong">Strong XC day only (w* ≥ 1.6 m/s, Fly ≥ 75%)</option>
        </select>
      </div>
      <button class="action-btn" id="push-enable-btn" style="background:#2563eb;margin-top:8px;">Enable / Update Alerts</button>
      <button class="action-btn" id="push-unsub-btn" style="background:#7f1d1d;margin-top:6px;display:none;">Unsubscribe</button>
      <div id="push-status"></div>
    </div>
  </div>

  <script>
    const DATA = {json.dumps(payload, separators=(",", ":"))};
    const DEFAULT_LAYER = "{default_layer}";

    const map = L.map("map", {{ zoomControl: false }}).setView(DATA.center, 8);
    L.control.zoom({{ position: "bottomright" }}).addTo(map);

    const baseTopo = L.tileLayer("https://{{s}}.tile.opentopomap.org/{{z}}/{{x}}/{{y}}.png", {{
      maxZoom: 15, attribution: "OpenTopoMap (CC-BY-SA)"
    }});
    const baseOsm = L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
      maxZoom: 17, attribution: "© OpenStreetMap"
    }});
    const baseDark = L.tileLayer("https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png", {{
      maxZoom: 17, attribution: "© CARTO"
    }});
    baseTopo.addTo(map);
    L.control.layers(
      {{ "Terrain (OpenTopoMap)": baseTopo, "Street (OSM)": baseOsm, "Dark": baseDark }},
      {{}},
      {{ position: "bottomright" }}
    ).addTo(map);

    L.rectangle(DATA.bounds, {{ color: "#60a5fa", weight: 1.5, fill: false, dashArray: "6,4" }}).addTo(map);

    let activeLayer = DEFAULT_LAYER;
    let activeFrame = 0;
    let activeSite = null;
    let opacity = 0.78;
    let rasterOverlay = null;
    const windGroup = L.layerGroup().addTo(map);
    const siteGroup = L.layerGroup().addTo(map);
    const igcGroup = L.layerGroup();
    const satVisLayer = L.tileLayer.wms("https://view.eumetsat.int/geoserver/wms", {{
      layers: "mtg_fd:rgb_geocolour",
      format: "image/png",
      transparent: true,
      opacity: 0.72,
      attribution: "EUMETSAT MTG GeoColour"
    }});
    const satIrLayer = L.tileLayer.wms("https://view.eumetsat.int/geoserver/wms", {{
      layers: "msg_fes:ir108",
      format: "image/png",
      transparent: true,
      opacity: 0.68,
      attribution: "EUMETSAT MSG IR 10.8µm"
    }});
    const radarLayer = L.tileLayer.wms("https://openwms.fmi.fi/geoserver/Radar/wms", {{
      layers: "Radar:suomi_rr_eureffin",
      format: "image/png",
      transparent: true,
      opacity: 0.72,
      attribution: "FMI Rain Radar"
    }});
    const notamGroup = L.layerGroup().addTo(map);
    const liveNotams = DATA.live_notams || {{}};
    if (liveNotams.geojson && liveNotams.geojson.features) {{
      L.geoJSON(liveNotams.geojson, {{
        style: feat => {{
          const tp = (feat.properties && feat.properties.type) || "";
          if (tp === "EFP_H24") {{
            return {{ color: "#dc2626", weight: 2, dashArray: "3,3", fillColor: "#991b1b", fillOpacity: 0.22 }};
          }}
          return {{ color: "#f97316", weight: 2.2, fillColor: "#ef4444", fillOpacity: 0.24 }};
        }},
        onEachFeature: (feat, layer) => {{
          const p = feat.properties || {{}};
          const isH24 = p.type === "EFP_H24";
          const badge = isH24
            ? `<span class="badge badge-NO-GO">H24 PROHIBITED</span>`
            : `<span class="badge badge-MARGINAL">ACTIVE NOTAM</span>`;
          const sched = p.schedule ? `<br/>Schedule: <b>${{p.schedule}}</b>` : "";
          layer.bindPopup(
            `<b>${{p.name || p.code || "NOTAM Area"}}</b> ${{badge}}<br/>` +
            `Limits: <b>${{p.lower || "SFC"}} – ${{p.upper || "n/a"}}</b><br/>` +
            `Valid: <b>${{p.from_raw || ""}} → ${{p.to_raw || ""}}</b>${{sched}}<br/>` +
            `<span style="font-size:10.5px;color:#cbd5e1;">${{p.summary || ""}}</span><br/>` +
            `<span style="font-size:10px;color:#94a3b8;">${{p.notam_id || ""}} • <a href="https://sky.fintraffic.fi/" target="_blank" rel="noopener" style="color:#60a5fa;">Verify at sky.fintraffic.fi</a></span>`
          );
        }}
      }}).addTo(notamGroup);
    }}
    const airspaceGroup = L.layerGroup();
    if (DATA.airspace && DATA.airspace.features) {{
      L.geoJSON(DATA.airspace, {{
        style: feat => {{
          const tp = (feat.properties && feat.properties.type) || "";
          if (tp === "CTR") return {{ color: "#ef4444", weight: 2, dashArray: "5,4", fillColor: "#ef4444", fillOpacity: 0.12 }};
          if (tp === "TMA") return {{ color: "#d946ef", weight: 1.6, fillColor: "#d946ef", fillOpacity: 0.06 }};
          return {{ color: "#06b6d4", weight: 1.6, dashArray: "4,3", fillColor: "#06b6d4", fillOpacity: 0.08 }};
        }},
        onEachFeature: (feat, layer) => {{
          const p = feat.properties || {{}};
          layer.bindPopup(
            `<b>${{p.name || "Airspace"}}</b> (${{p.type || ""}})<br/>` +
            `Floor: <b>${{p.lower_ft != null ? p.lower_ft + " ft (" + p.lower_m + " m)" : "SFC"}}</b> • Ceiling: <b>${{p.upper_ft || ""}} ft</b><br/>` +
            `<span style="font-size:10px;color:#94a3b8;">${{p.note || ""}}</span>`
          );
        }}
      }}).addTo(airspaceGroup);
    }}

    const rs = DATA.radiosonde;
    L.circleMarker([rs.lat, rs.lon], {{
      radius: 6, color: "#111827", weight: 2, fillColor: "#facc15", fillOpacity: 1
    }}).bindPopup(`<b>★ ${{rs.name}} Observatory</b><br/>WMO ${{rs.wmo_id}} radiosonde + flux mast`).addTo(map);

    DATA.hotspots.forEach(h => {{
      const r = Math.min(22, 5 + Math.sqrt(h.flights) * 0.55);
      L.circleMarker([h.lat, h.lon], {{
        radius: r, color: "#f97316", weight: 1.5, fillColor: "#fb923c", fillOpacity: 0.35
      }}).bindPopup(
        `<b>IGC Hotspot: ${{h.top_site}}</b><table class="popup-table">
          <tr><td>Flights (2021–2026)</td><td>${{h.flights}}</td></tr>
          <tr><td>P90 Max Alt</td><td>${{h.p90_max_alt_m != null ? Math.round(h.p90_max_alt_m) + " m" : "n/a"}}</td></tr>
          <tr><td>Median P90 Climb</td><td>${{h.median_climb_p90_ms != null ? h.median_climb_p90_ms.toFixed(2) + " m/s" : "n/a"}}</td></tr>
        </table>`
      ).addTo(igcGroup);
    }});

    document.getElementById("init-sub").textContent =
      `MEPS Init ${{DATA.origin_utc}} • Bowen ${{DATA.bowen != null ? DATA.bowen.toFixed(2) : "n/a"}}`;

    const siteSel = document.getElementById("site-select");
    Object.values(DATA.site_series).forEach(ss => {{
      const opt = document.createElement("option");
      opt.value = ss.icao;
      opt.textContent = `${{ss.icao}} — ${{ss.name}} (${{ss.summary.flyable_window}})`;
      siteSel.appendChild(opt);
    }});
    siteSel.onchange = () => {{ if (siteSel.value) openMeteogram(siteSel.value); else closeMeteogram(); }};

    const layerBtnBox = document.getElementById("layer-buttons");
    const layerMap = {{}};
    DATA.layers.forEach(l => {{
      layerMap[l.key] = l;
      const btn = document.createElement("button");
      btn.className = "layer-btn" + (l.key === activeLayer ? " active" : "");
      btn.textContent = l.label;
      btn.onclick = () => {{
        activeLayer = l.key;
        document.querySelectorAll(".layer-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        render();
      }};
      layerBtnBox.appendChild(btn);
    }});

    function fmt(v, unit = "", dec = 1) {{
      return v == null ? "n/a" : `${{Number(v).toFixed(dec)}}${{unit}}`;
    }}

    function jumpFrame(idx) {{
      activeFrame = Math.max(0, Math.min(DATA.frames.length - 1, idx));
      document.getElementById("timeslider").value = activeFrame;
      render();
    }}

    function makeSvgChart(title, labels, seriesList, yMax, unit, statuses = null) {{
      const W = 420, H = 82, padL = 44, padR = 10, padT = 16, padB = 16;
      const pw = W - padL - padR, ph = H - padT - padB;
      const n = labels.length;
      const xAt = i => n > 1 ? padL + (i / (n - 1)) * pw : padL + pw / 2;
      const yAt = v => padT + ph - (Math.max(0, Math.min(yMax, v || 0)) / Math.max(1e-6, yMax)) * ph;

      let out = `<svg class="meteo-svg" viewBox="0 0 ${{W}} ${{H}}">`;
      out += `<text x="${{padL}}" y="11" fill="#e2e8f0" font-size="9.5" font-weight="600">${{title}}</text>`;
      out += `<text x="${{padL - 6}}" y="${{padT + 6}}" fill="#94a3b8" font-size="8.5" text-anchor="end">${{Math.round(yMax)}}</text>`;
      out += `<text x="${{padL - 6}}" y="${{padT + ph}}" fill="#94a3b8" font-size="8.5" text-anchor="end">0</text>`;
      out += `<line x1="${{padL}}" y1="${{padT}}" x2="${{W - padR}}" y2="${{padT}}" stroke="#334155" stroke-width="0.7"/>`;
      out += `<line x1="${{padL}}" y1="${{padT + ph}}" x2="${{W - padR}}" y2="${{padT + ph}}" stroke="#475569" stroke-width="0.8"/>`;

      if (statuses) {{
        const bw = n > 1 ? pw / (n - 1) : pw;
        statuses.forEach((st, i) => {{
          const col = st === "GO" ? "#16a34a" : (st === "MARGINAL" ? "#d97706" : "#dc2626");
          const x = Math.max(padL, xAt(i) - bw / 2);
          out += `<rect x="${{x}}" y="${{padT + ph + 1}}" width="${{Math.min(bw, W - padR - x)}}" height="3.5" fill="${{col}}" opacity="0.85"/>`;
        }});
      }}

      const cx = xAt(activeFrame);
      out += `<line x1="${{cx}}" y1="${{padT}}" x2="${{cx}}" y2="${{padT + ph}}" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="3,2"/>`;

      seriesList.forEach(s => {{
        const pts = s.data.map((v, i) => `${{xAt(i).toFixed(1)}},${{yAt(v).toFixed(1)}}`).join(" ");
        out += `<polyline fill="none" stroke="${{s.color}}" stroke-width="${{s.width || 2}}" ${{s.dash ? `stroke-dasharray="${{s.dash}}"` : ""}} points="${{pts}}"/>`;
        s.data.forEach((v, i) => {{
          out += `<circle cx="${{xAt(i).toFixed(1)}}" cy="${{yAt(v).toFixed(1)}}" r="2.4" fill="${{s.color}}"><title>${{labels[i]}}: ${{fmt(v, unit, s.dec ?? 1)}} (${{s.name}})</title></circle>`;
        }});
      }});

      labels.forEach((lbl, i) => {{
        const x = xAt(i);
        out += `<text x="${{x}}" y="${{H - 2}}" fill="${{i === activeFrame ? '#38bdf8' : '#94a3b8'}}" font-size="8" font-weight="${{i === activeFrame ? '700' : '400'}}" text-anchor="middle">${{lbl}}</text>`;
        const cw = n > 1 ? pw / n : pw;
        out += `<rect x="${{x - cw / 2}}" y="0" width="${{cw}}" height="${{H}}" fill="transparent" onclick="jumpFrame(${{i}})"/>`;
      }});
      out += `</svg>`;
      return out;
    }}

    function renderMeteogram() {{
      if (!activeSite) return;
      const ss = DATA.site_series[activeSite];
      if (!ss) return;
      const sum = ss.summary;
      document.getElementById("meteo-title").innerHTML =
        `${{ss.icao}} — ${{ss.name}} <span class="badge badge-${{sum.best_status}}">${{sum.best_status}}</span>`;
      document.getElementById("meteo-sub").textContent =
        `Window: ${{sum.flyable_window}} • Peak w*: ${{fmt(sum.peak_w_star_ms, " m/s", 2)}} • Peak zi: ${{fmt(sum.peak_zi_m, " m", 0)}} • Max Gust: ${{fmt(sum.max_gust_ms, " m/s", 1)}}`;

      const maxAlt = Math.max(500, Math.ceil(Math.max(...ss.zi_m.map(v => v || 0), ...ss.lcl_m.map(v => v || 0)) / 500) * 500);
      const maxWind = Math.max(8, Math.ceil(Math.max(...ss.wind_gust_ms.map(v => v || 0), ...ss.wind_speed_ms.map(v => v || 0)) / 2) * 2);
      const maxW = Math.max(1.5, Math.ceil(Math.max(...ss.w_star_ms.map(v => v || 0)) * 2) / 2);

      document.getElementById("meteo-charts").innerHTML =
        makeSvgChart("Thermal Top zi (orange) & LCL (cyan) [m AGL]", ss.times_local, [
          {{ name: "LCL", data: ss.lcl_m, color: "#38bdf8", width: 2, dec: 0 }},
          {{ name: "Top zi", data: ss.zi_m, color: "#fb923c", width: 2.2, dec: 0 }},
        ], maxAlt, " m") +
        makeSvgChart("10 m Wind (green), Gust (red), Xwind (amber) [m/s]", ss.times_local, [
          {{ name: "Wind", data: ss.wind_speed_ms, color: "#22c55e", width: 2 }},
          {{ name: "Gust", data: ss.wind_gust_ms, color: "#ef4444", width: 2, dash: "4,2" }},
          {{ name: "Xwind", data: ss.crosswind_ms, color: "#facc15", width: 1.5 }},
        ], maxWind, " m/s", ss.status) +
        makeSvgChart("Thermal w* (magenta, m/s) | Cloud Cover (gray %/30)", ss.times_local, [
          {{ name: "w*", data: ss.w_star_ms, color: "#e879f9", width: 2.2, dec: 2 }},
          {{ name: "TCC/30", data: ss.tcc_pct.map(v => v == null ? 0 : (v / 100) * maxW), color: "#94a3b8", width: 1.5, dash: "3,2", dec: 2 }},
        ], maxW, "");
    }}

    window.openMeteogram = function(icao) {{
      map.closePopup();
      activeSite = icao;
      siteSel.value = icao;
      document.getElementById("meteogram-drawer").classList.add("open");
      renderMeteogram();
    }};
    function closeMeteogram() {{
      activeSite = null;
      siteSel.value = "";
      document.getElementById("meteogram-drawer").classList.remove("open");
    }}
    document.getElementById("meteo-close").onclick = closeMeteogram;

    function renderLegend() {{
      const l = layerMap[activeLayer];
      document.getElementById("leg-title").textContent = `${{l.label}} (${{l.unit}})`;
      document.getElementById("leg-desc").textContent = l.desc;
      document.getElementById("leg-bar").style.background = l.gradient;
      document.getElementById("leg-min").textContent = `${{l.vmin}}`;
      document.getElementById("leg-mid").textContent = `${{((l.vmin + l.vmax) / 2).toFixed(1).replace(/\\.0$/, "")}}`;
      document.getElementById("leg-max").textContent = `${{l.vmax}}`;
    }}

    function render() {{
      const fr = DATA.frames[activeFrame];
      const url = fr.overlays[activeLayer];
      if (rasterOverlay) {{
        rasterOverlay.setUrl(url);
        rasterOverlay.setOpacity(opacity);
      }} else {{
        rasterOverlay = L.imageOverlay(url, DATA.bounds, {{ opacity: opacity, interactive: false }}).addTo(map);
      }}
      renderLegend();

      const isMobile = window.innerWidth <= 768;
      const leadTxt = fr.lead_h != null ? ` (T+${{fr.lead_h}}h)` : "";
      document.getElementById("timelabel").textContent =
        isMobile ? (fr.label_short || fr.local_hhmm) : `${{fr.label}}${{leadTxt}}`;
      let mlHtml = "";
      if (DATA.ml && DATA.ml.thermal_top_m) {{
        const tt = DATA.ml.thermal_top_m;
        const cl = DATA.ml.pg_climb_ms;
        const fly = DATA.ml.flyability_prob ? ` • Fly: <b>${{Math.round(DATA.ml.flyability_prob.p50 * 100)}}%</b>` : "";
        const ood = DATA.ml.regime && DATA.ml.regime !== "convective_day" ? " <span style='color:#f59e0b;'>(OOD winter/overcast)</span>" : "";
        mlHtml = `<hr style="border:0;border-top:1px solid #334155;margin:5px 0;"/>` +
          `<b>ML P10/P50/P90</b>${{fly}}${{ood}}<br/>` +
          `Top: <b>${{Math.round(tt.p10)}} / ${{Math.round(tt.p50)}} / ${{Math.round(tt.p90)}} m</b><br/>` +
          `Climb: <b>${{cl.p10.toFixed(1)}} / ${{cl.p50.toFixed(1)}} / ${{cl.p90.toFixed(1)}} m/s</b>`;
      }}
      let ensHtml = "";
      if (DATA.ensemble && DATA.ensemble.frames && DATA.ensemble.frames[activeFrame]) {{
        const ef = DATA.ensemble.frames[activeFrame];
        ensHtml = `<hr style="border:0;border-top:1px solid #334155;margin:5px 0;"/>` +
          `Confidence: <span class="badge badge-${{ef.confidence}}">${{ef.confidence}}</span> (${{DATA.ensemble.n_members}} mem)<br/>` +
          `LCL spr: <b>${{fmt(ef.lcl_spread_m, " m", 0)}}</b> • Wind: <b>${{fmt(ef.wind_spread_ms, " m/s", 1)}}</b> • σTCC: <b>${{fmt(ef.tcc_std_pct, "%", 0)}}</b>`;
      }}
      let biasHtml = "";
      if (DATA.surface_bias && DATA.surface_bias.n_obs > 0) {{
        const sb = DATA.surface_bias;
        biasHtml = `<br/><span style="color:#94a3b8;font-size:10px;">AWS corr (n=${{sb.n_obs}}): T ${{(-sb.t2m_bias_c).toFixed(2)}}°C, Gust ${{(-sb.gust_bias_ms).toFixed(2)}} m/s</span>`;
      }}
      let notamHtml = "";
      if (liveNotams && (liveNotams.total_notams_parsed || liveNotams.active_feature_count || liveNotams.permanent_efp_count)) {{
        notamHtml = `<br/><span style="color:#fbbf24;font-size:10px;">NOTAMs (ais.fi): <b>${{liveNotams.active_feature_count || 0}}</b> active • <b>${{liveNotams.permanent_efp_count || 0}}</b> H24 EFP</span>`;
      }}
      const rainTxt = DATA.rain_7d_mm != null ? ` • 7d Rain: <b>${{fmt(DATA.rain_7d_mm, " mm", 1)}}</b>` : "";
      const soilTxt = DATA.soil_bowen_mult && DATA.soil_bowen_mult !== 1.0 ? ` (B×${{DATA.soil_bowen_mult.toFixed(2)}})` : "";
      document.getElementById("stats-pill").innerHTML =
        `SW med: <b>${{fmt(fr.sw_med, " W/m²", 0)}}</b> • TCC med: <b>${{fmt(fr.tcc_med, "%", 0)}}</b><br/>` +
        `Max w*: <b>${{fmt(fr.w_max, " m/s", 2)}}</b> • Snow: <b>${{fmt(DATA.snow_cm, " cm", 1)}}</b>${{rainTxt}}${{soilTxt}}<br/>` +
        `IGC catalog: <b>${{DATA.hotspots.reduce((a, b) => a + b.flights, 0)}}</b> binned flights` + mlHtml + ensHtml + biasHtml + notamHtml;

      windGroup.clearLayers();
      fr.vectors.forEach(vec => {{
        const icon = L.divIcon({{
          className: "",
          iconSize: [18, 18],
          html: `<div class="wind-arrow" style="transform:rotate(${{vec.dir_to}}deg);" title="${{vec.spd}} m/s">↑</div>`
        }});
        L.marker([vec.lat, vec.lon], {{ icon, interactive: false }}).addTo(windGroup);
      }});

      siteGroup.clearLayers();
      fr.sites.forEach(s => {{
        const icon = L.divIcon({{
          className: "",
          iconSize: null,
          html: `<div class="site-pin ${{s.status}}">${{s.icao}} ${{fmt(s.wind_speed_ms, "", 1)}}</div>`
        }});
        const popup = `
          <div style="min-width:196px;">
            <b>${{s.icao}} — ${{s.name}}</b> <span class="badge badge-${{s.status}}">${{s.status}} (${{Math.round(s.score)}})</span>
            <table class="popup-table">
              <tr><td>10 m Wind</td><td>${{fmt(s.wind_speed_ms, " m/s")}} @ ${{fmt(s.wind_dir_deg, "°", 0)}}</td></tr>
              <tr><td>Gust / Factor</td><td>${{fmt(s.wind_gust_ms, " m/s")}} (+${{fmt(s.gust_factor_ms, "")}})</td></tr>
              <tr><td>Best Rwy</td><td>${{s.best_runway != null ? String(s.best_runway).padStart(3, "0") : "n/a"}} (H ${{fmt(s.headwind_ms)}}, X ${{fmt(s.crosswind_ms)}})</td></tr>
              <tr><td>2 m Temp</td><td>${{fmt(s.t2m_c, " °C")}}</td></tr>
              <tr><td>LCL / Top zi</td><td>${{fmt(s.lcl_m, " m", 0)}} / ${{fmt(s.zi_m, " m", 0)}}</td></tr>
              <tr><td>w* / PG Climb</td><td>${{fmt(s.w_star_ms, " m/s", 2)}} / ${{fmt(s.pg_climb_ms, " m/s", 2)}}</td></tr>
              <tr><td>TCC / SW</td><td>${{fmt(s.tcc_pct, "%", 0)}} / ${{fmt(s.sw_wm2, " W/m²", 0)}}</td></tr>
              <tr><td>CORINE B / H₂O</td><td>${{fmt(s.bowen, "", 2)}} / ${{fmt(s.water_pct, "%", 0)}}</td></tr>
              <tr><td>OD / Shower</td><td>${{s.od_label}} (${{fmt(s.od_risk_pct, "%", 0)}}) • ${{fmt(s.precip_mmh, " mm/h", 1)}}</td></tr>
              <tr><td>Sky Type</td><td>${{s.sky_label || "n/a"}}</td></tr>
              ${{s.ml_top_m != null ? `<tr><td>ML Top / Climb</td><td>${{fmt(s.ml_top_m, " m", 0)}} / ${{fmt(s.ml_climb_ms, " m/s", 2)}}</td></tr>` : ""}}
              ${{s.ml_flyability_pct != null ? `<tr><td>ML Flyability</td><td>${{fmt(s.ml_flyability_pct, "%", 0)}}</td></tr>` : ""}}
            </table>
            <button class="popup-btn" onclick="openMeteogram('${{s.icao}}')">📈 Daylight Meteogram</button>
          </div>`;
        L.marker([s.lat, s.lon], {{ icon }}).bindPopup(popup).addTo(siteGroup);
      }});
      renderMeteogram();
    }}

    const slider = document.getElementById("timeslider");
    slider.max = Math.max(0, DATA.frames.length - 1);
    slider.oninput = () => {{ activeFrame = Number(slider.value); render(); }};

    const opSlider = document.getElementById("opacity-slider");
    opSlider.oninput = () => {{
      opacity = Number(opSlider.value);
      document.getElementById("opacity-val").textContent = `${{Math.round(opacity * 100)}}%`;
      if (rasterOverlay) rasterOverlay.setOpacity(opacity);
    }};

    document.getElementById("chk-wind").onchange = e => e.target.checked ? map.addLayer(windGroup) : map.removeLayer(windGroup);
    document.getElementById("chk-sites").onchange = e => e.target.checked ? map.addLayer(siteGroup) : map.removeLayer(siteGroup);
    document.getElementById("chk-igc").onchange = e => e.target.checked ? map.addLayer(igcGroup) : map.removeLayer(igcGroup);
    document.getElementById("chk-sat-vis").onchange = e => e.target.checked ? map.addLayer(satVisLayer) : map.removeLayer(satVisLayer);
    document.getElementById("chk-sat-ir").onchange = e => e.target.checked ? map.addLayer(satIrLayer) : map.removeLayer(satIrLayer);
    document.getElementById("chk-radar").onchange = e => e.target.checked ? map.addLayer(radarLayer) : map.removeLayer(radarLayer);
    document.getElementById("chk-notam").onchange = e => e.target.checked ? map.addLayer(notamGroup) : map.removeLayer(notamGroup);
    document.getElementById("chk-airspace").onchange = e => e.target.checked ? map.addLayer(airspaceGroup) : map.removeLayer(airspaceGroup);

    map.on("click", e => {{
      const [[minLat, minLon], [maxLat, maxLon]] = DATA.bounds;
      const la = e.latlng.lat, lo = e.latlng.lng;
      if (la < minLat || la > maxLat || lo < minLon || lo > maxLon) return;
      const fr = DATA.frames[activeFrame];
      const pr = fr.probe;
      if (!pr || !pr.w || !pr.w.length) return;
      const ny = pr.w.length, nx = pr.w[0].length;
      const iy = Math.max(0, Math.min(ny - 1, Math.round(((la - minLat) / (maxLat - minLat)) * (ny - 1))));
      const ix = Math.max(0, Math.min(nx - 1, Math.round(((lo - minLon) / (maxLon - minLon)) * (nx - 1))));
      const skyCode = pr.sky && pr.sky[iy] ? pr.sky[iy][ix] : 0;
      const skyLbl = (DATA.sky_labels && DATA.sky_labels[String(skyCode)]) || "n/a";
      const bv = (DATA.bowen_probe && DATA.bowen_probe[iy]) ? DATA.bowen_probe[iy][ix] : null;
      const mtop = (pr.mtop && pr.mtop[iy]) ? pr.mtop[iy][ix] : null;
      const mcl = (pr.mcl && pr.mcl[iy]) ? pr.mcl[iy][ix] : null;
      const mfly = (pr.mfly && pr.mfly[iy]) ? pr.mfly[iy][ix] : null;
      L.popup()
        .setLatLng(e.latlng)
        .setContent(
          `<b>Point Probe</b> (${{la.toFixed(3)}}°N, ${{lo.toFixed(3)}}°E)<table class="popup-table">` +
          `<tr><td>Sky Type</td><td>${{skyLbl}}</td></tr>` +
          `<tr><td>w* / Top zi</td><td>${{fmt(pr.w[iy][ix], " m/s", 2)}} / ${{fmt(pr.zi[iy][ix], " m", 0)}}</td></tr>` +
          `<tr><td>LCL / TCC</td><td>${{fmt(pr.lcl[iy][ix], " m", 0)}} / ${{fmt(pr.tcc[iy][ix], "%", 0)}}</td></tr>` +
          `<tr><td>Wind / Gust</td><td>${{fmt(pr.spd[iy][ix], " m/s", 1)}} / ${{fmt(pr.gust[iy][ix], " m/s", 1)}}</td></tr>` +
          `<tr><td>OD / Bowen</td><td>${{fmt(pr.od[iy][ix], "%", 0)}} / ${{fmt(bv, "", 2)}}</td></tr>` +
          (mtop != null ? `<tr><td>ML Top / Climb</td><td>${{fmt(mtop, " m", 0)}} / ${{fmt(mcl, " m/s", 2)}}</td></tr>` : "") +
          (mfly != null ? `<tr><td>ML Flyability</td><td>${{fmt(mfly, "%", 0)}}</td></tr>` : "") +
          `</table>`
        )
        .openOn(map);
    }});

    let timer = null;
    const playBtn = document.getElementById("playbtn");
    playBtn.onclick = () => {{
      if (timer) {{
        clearInterval(timer); timer = null; playBtn.textContent = "▶ Play";
      }} else {{
        playBtn.textContent = "⏸ Pause";
        timer = setInterval(() => {{
          activeFrame = (activeFrame + 1) % DATA.frames.length;
          slider.value = activeFrame;
          render();
        }}, 1200);
      }}
    }};

    const modal = document.getElementById("modal");
    document.getElementById("btn-skewt").onclick = () => modal.classList.add("open");
    document.getElementById("modal-close").onclick = () => modal.classList.remove("open");
    modal.onclick = e => {{ if (e.target === modal) modal.classList.remove("open"); }};
    if (DATA.skewt_b64) document.getElementById("skewt-img").src = DATA.skewt_b64;
    if (DATA.aws && DATA.aws.station_count) {{
      document.getElementById("aws-stats").innerHTML =
        `<b>AWS Verification (${{DATA.aws.station_count}} stations @ ${{DATA.aws.obs_time_utc}}):</b> ` +
        `T2m ${{fmt(DATA.aws.t_bias, "°C", 2)}} (RMSE ${{fmt(DATA.aws.t_rmse, "", 2)}}) | ` +
        `Td2m ${{fmt(DATA.aws.td_bias, "°C", 2)}} | Wind ${{fmt(DATA.aws.wind_bias, " m/s", 2)}} | ` +
        `Gust ${{fmt(DATA.aws.gust_bias, " m/s", 2)}} | Snow ${{fmt(DATA.aws.snow_cm, " cm", 1)}}`;
    }}

    const notamModal = document.getElementById("notam-modal");
    document.getElementById("btn-notams").onclick = () => notamModal.classList.add("open");
    document.getElementById("notam-modal-close").onclick = () => notamModal.classList.remove("open");
    notamModal.onclick = e => {{ if (e.target === notamModal) notamModal.classList.remove("open"); }};

    function escHtml(v) {{
      return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }}
    const nActive = liveNotams.active_feature_count || 0;
    const nEfp = liveNotams.permanent_efp_count || 0;
    const nNotices = (liveNotams.notices || []).length;
    const nBtnTotal = nActive + nNotices;
    document.getElementById("notam-btn-cnt").textContent = String(nBtnTotal);
    document.getElementById("lbl-notam").textContent =
      nActive + nEfp > 0 ? `Live NOTAMs (${{nActive}} act, ${{nEfp}} EFP)` : "Live NOTAMs & Active D·R·P";
    document.getElementById("notam-meta").innerHTML =
      `Fetched: <b>${{escHtml(liveNotams.fetched_utc || "unavailable")}}</b> • Forecast date: <b>${{escHtml(liveNotams.forecast_date || "")}}</b> • ` +
      `Parsed <b>${{liveNotams.total_notams_parsed || 0}}</b> NOTAMs from ais.fi (` +
      `<b>${{nActive}}</b> active polygons, <b>${{nEfp}}</b> H24 EFP zones, <b>${{nNotices}}</b> regional notices).` +
      (liveNotams.error ? `<br/><span style="color:#f59e0b;">Note: ${{escHtml(liveNotams.error)}}</span>` : "") +
      `<br/><span style="color:#fbbf24;">Pre-flight disclaimer:</span> Supplemental briefing only — always verify official airspace, AUP/UUP &amp; NOTAMs at ` +
      `<a href="https://sky.fintraffic.fi/" target="_blank" rel="noopener">sky.fintraffic.fi</a> and ` +
      `<a href="https://www.ais.fi/ais/bulletins/" target="_blank" rel="noopener">ais.fi/ais/bulletins</a>.`;
    const nListEl = document.getElementById("notam-list");
    if ((liveNotams.notices || []).length > 0) {{
      nListEl.innerHTML = liveNotams.notices.map(n => {{
        const areaTag = (n.areas && n.areas.length) ? ` • <b>${{escHtml(n.areas.join(", "))}}</b>` : "";
        const limTag = (n.lower || n.upper) ? ` • Limits: <b>${{escHtml(n.lower || "SFC")}} – ${{escHtml(n.upper || "n/a")}}</b>` : "";
        const polyTag = n.has_polygon ? ` <span class="badge badge-MARGINAL">ON MAP</span>` : ` <span class="badge badge-LOW">TEXT ONLY</span>`;
        const schedTag = n.schedule ? `<br/><span style="color:#94a3b8;">Schedule: ${{escHtml(n.schedule)}}</span>` : "";
        return `<div class="notam-item${{n.has_polygon ? " poly" : ""}}">` +
          `<b>${{escHtml(n.notam_id)}}</b>${{polyTag}}${{areaTag}}${{limTag}}<br/>` +
          `<span style="color:#cbd5e1;">${{escHtml(n.from_raw || "")}} → ${{escHtml(n.to_raw || "")}}</span>${{schedTag}}<br/>` +
          `<span>${{escHtml(n.summary || "")}}</span>` +
          `</div>`;
      }}).join("");
    }} else {{
      nListEl.innerHTML = `<div class="notam-item">No active Southern Finland NOTAM notices matched this date — still check <a href="https://sky.fintraffic.fi/" target="_blank" rel="noopener">sky.fintraffic.fi</a> before flying.</div>`;
    }}

    const mobBtn = document.getElementById("mobile-menu-btn");
    mobBtn.onclick = () => {{
      const sb = document.getElementById("sidebar");
      sb.classList.toggle("mobile-open");
      mobBtn.textContent = sb.classList.contains("mobile-open") ? "✕ Close" : "☰ Layers";
    }};

    const PUSH_API_BASE = "{PUSH_API_BASE}";
    const PUSH_PRESETS = {{
      relaxed: {{ min_flyability: 50, min_wstar: 0.9 }},
      standard: {{ min_flyability: 65, min_wstar: 1.2 }},
      strong: {{ min_flyability: 75, min_wstar: 1.6 }},
    }};
    const pushModal = document.getElementById("push-modal");
    const pushBtn = document.getElementById("btn-push");
    const pushSiteSel = document.getElementById("push-site");
    const pushPresetSel = document.getElementById("push-preset");
    const pushEnableBtn = document.getElementById("push-enable-btn");
    const pushUnsubBtn = document.getElementById("push-unsub-btn");
    const pushStatusEl = document.getElementById("push-status");
    const pushIosTip = document.getElementById("push-ios-tip");

    Object.values(DATA.site_series).forEach(ss => {{
      const opt = document.createElement("option");
      opt.value = ss.icao;
      opt.textContent = `${{ss.icao}} — ${{ss.name}}`;
      pushSiteSel.appendChild(opt);
    }});

    try {{
      const savedSite = localStorage.getItem("push_site");
      const savedPreset = localStorage.getItem("push_preset");
      if (savedSite) pushSiteSel.value = savedSite;
      if (savedPreset && PUSH_PRESETS[savedPreset]) pushPresetSel.value = savedPreset;
    }} catch (_e) {{}}

    const isIos = /iPad|iPhone|iPod/.test(navigator.userAgent);
    const isStandalone = (window.matchMedia && window.matchMedia("(display-mode: standalone)").matches) || Boolean(window.navigator.standalone);
    if (isIos && !isStandalone) {{
      pushIosTip.style.display = "block";
    }}

    pushBtn.onclick = () => pushModal.classList.add("open");
    document.getElementById("push-modal-close").onclick = () => pushModal.classList.remove("open");
    pushModal.onclick = e => {{ if (e.target === pushModal) pushModal.classList.remove("open"); }};

    function urlBase64ToUint8Array(base64String) {{
      const padding = "=".repeat((4 - (base64String.length % 4)) % 4);
      const base64 = (base64String + padding).replace(/-/g, "+").replace(/_/g, "/");
      const rawData = window.atob(base64);
      const out = new Uint8Array(rawData.length);
      for (let i = 0; i < rawData.length; ++i) out[i] = rawData.charCodeAt(i);
      return out;
    }}

    let swRegPromise = null;
    function getSwReg() {{
      if (!("serviceWorker" in navigator) || !("PushManager" in window)) return Promise.resolve(null);
      if (!swRegPromise) {{
        swRegPromise = navigator.serviceWorker.register("/sw.js").catch(() => null);
      }}
      return swRegPromise;
    }}

    async function refreshPushUi() {{
      const reg = await getSwReg();
      if (!reg) {{
        pushStatusEl.textContent = isIos && !isStandalone
          ? "Add this site to your iPhone/iPad Home Screen first to enable push notifications."
          : "Browser push notifications are not supported on this device/browser.";
        pushEnableBtn.disabled = true;
        return;
      }}
      const sub = await reg.pushManager.getSubscription();
      if (sub) {{
        pushBtn.textContent = "🔔 Alerts Active";
        pushUnsubBtn.style.display = "block";
        pushStatusEl.textContent = "Subscribed — you will be alerted on matching flyable days.";
      }} else {{
        pushBtn.textContent = "🔔 Flyable Day Alerts";
        pushUnsubBtn.style.display = "none";
      }}
    }}
    refreshPushUi().catch(() => {{}});

    pushEnableBtn.onclick = async () => {{
      try {{
        pushStatusEl.textContent = "Requesting notification permission…";
        const reg = await getSwReg();
        if (!reg) {{
          pushStatusEl.textContent = "Push notifications require a supported browser (or Home Screen PWA on iOS).";
          return;
        }}
        const perm = await Notification.requestPermission();
        if (perm !== "granted") {{
          pushStatusEl.textContent = "Permission denied — enable notifications in your browser settings.";
          return;
        }}
        const existingSub = await reg.pushManager.getSubscription();
        let sub = existingSub;
        if (!sub) {{
          const keyResp = await fetch(`${{PUSH_API_BASE}}/vapid-public-key`);
          if (!keyResp.ok) throw new Error("Failed to load push server key");
          const keyData = await keyResp.json();
          sub = await reg.pushManager.subscribe({{
            userVisibleOnly: true,
            applicationServerKey: urlBase64ToUint8Array(keyData.publicKey),
          }});
        }}
        const site = pushSiteSel.value || "ANY";
        const presetKey = pushPresetSel.value || "standard";
        const preset = PUSH_PRESETS[presetKey] || PUSH_PRESETS.standard;
        const saveResp = await fetch(`${{PUSH_API_BASE}}/subscribe`, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            subscription: sub.toJSON(),
            site,
            min_flyability: preset.min_flyability,
            min_wstar: preset.min_wstar,
            send_welcome: !existingSub,
          }}),
        }});
        if (!saveResp.ok) throw new Error(`Server returned HTTP ${{saveResp.status}}`);
        try {{
          localStorage.setItem("push_site", site);
          localStorage.setItem("push_preset", presetKey);
        }} catch (_e) {{}}
        pushBtn.textContent = "🔔 Alerts Active";
        pushUnsubBtn.style.display = "block";
        pushStatusEl.textContent = existingSub
          ? `Preferences updated (${{site}}, w* ≥ ${{preset.min_wstar}} m/s, Fly ≥ ${{preset.min_flyability}}%).`
          : `Subscribed! Welcome push sent (${{site}}, w* ≥ ${{preset.min_wstar}} m/s, Fly ≥ ${{preset.min_flyability}}%).`;
      }} catch (err) {{
        pushStatusEl.textContent = `Could not enable alerts: ${{err.message || err}}`;
      }}
    }};

    pushUnsubBtn.onclick = async () => {{
      try {{
        const reg = await getSwReg();
        const sub = reg ? await reg.pushManager.getSubscription() : null;
        if (sub) {{
          await fetch(`${{PUSH_API_BASE}}/unsubscribe`, {{
            method: "POST",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify({{ endpoint: sub.endpoint }}),
          }}).catch(() => {{}});
          await sub.unsubscribe();
        }}
        pushBtn.textContent = "🔔 Flyable Day Alerts";
        pushUnsubBtn.style.display = "none";
        pushStatusEl.textContent = "Unsubscribed — you won't receive push alerts anymore.";
      }} catch (err) {{
        pushStatusEl.textContent = `Could not unsubscribe: ${{err.message || err}}`;
      }}
    }};

    window.addEventListener("resize", () => {{
      const fr = DATA.frames[activeFrame];
      if (!fr) return;
      const isMobile = window.innerWidth <= 768;
      const leadTxt = fr.lead_h != null ? ` (T+${{fr.lead_h}}h)` : "";
      document.getElementById("timelabel").textContent =
        isMobile ? (fr.label_short || fr.local_hhmm) : `${{fr.label}}${{leadTxt}}`;
    }});
    render();
    map.fitBounds(DATA.bounds, {{ padding: [20, 20] }});
  </script>
</body>
</html>
"""
    output_html.write_text(html, encoding="utf-8")
    write_forecast_summary_json(payload, output_html.with_name("summary.json"))
    return output_html
