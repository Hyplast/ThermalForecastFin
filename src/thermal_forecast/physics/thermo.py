"""Boundary-layer thermodynamics, soaring metrics, and winch-tow operational indices."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import metpy.calc as mpcalc
import numpy as np
from metpy.units import units


def classify_regime(
    ts_utc: dt.datetime | None,
    radiation_global_wm2: float | None = None,
) -> str:
    """Classify forecast regime using solar hour and shortwave forcing (or season fallback)."""
    if ts_utc is None:
        return "unknown"
    if not (7 <= ts_utc.hour <= 17):
        return "nocturnal"
    if radiation_global_wm2 is not None and np.isfinite(radiation_global_wm2):
        return "convective_day" if radiation_global_wm2 >= 100.0 else "overcast_or_winter_day"
    if 4 <= ts_utc.month <= 9 and 9 <= ts_utc.hour <= 16:
        return "convective_day"
    return "overcast_or_winter_day"


def _espy_lcl_agl_m(t_c: float, td_c: float) -> float:
    if not (np.isfinite(t_c) and np.isfinite(td_c)):
        return float("nan")
    return float(max(0.0, 125.0 * (t_c - td_c)))


def _height_agl_from_p(
    p_hpa: np.ndarray,
    z_m: np.ndarray | None,
    p_sfc_hpa: float,
    sfc_elev_m: float,
    p_target_hpa: float,
) -> float:
    if not np.isfinite(p_target_hpa):
        return float("nan")
    if z_m is not None and np.count_nonzero(np.isfinite(z_m)) >= 2:
        ok = np.isfinite(p_hpa) & np.isfinite(z_m)
        p_asc = p_hpa[ok][::-1]
        z_asc = z_m[ok][::-1]
        if len(p_asc) >= 2 and p_asc[0] <= p_target_hpa <= p_asc[-1]:
            return float(max(0.0, np.interp(p_target_hpa, p_asc, z_asc) - sfc_elev_m))
    if np.isfinite(p_sfc_hpa) and p_sfc_hpa > 0 and p_target_hpa > 0:
        return float(max(0.0, 44330.0 * (1.0 - (p_target_hpa / p_sfc_hpa) ** (1.0 / 5.255))))
    return float("nan")


def _compute_dry_zi_agl_m(
    p_hpa: np.ndarray,
    t_c: np.ndarray,
    z_agl_m: np.ndarray,
    theta_parcel_k: float,
    lcl_agl_m: float,
) -> float:
    """Find height AGL where dry adiabat of parcel crosses environmental temperature."""
    if not np.isfinite(theta_parcel_k):
        return float("nan")
    env_theta_k = (t_c + 273.15) * (1000.0 / p_hpa) ** 0.2854
    diff = theta_parcel_k - env_theta_k
    for i in range(1, len(diff)):
        if diff[i] <= 0:
            if diff[i - 1] > 0 and np.isfinite(z_agl_m[i]) and np.isfinite(z_agl_m[i - 1]):
                frac = diff[i - 1] / (diff[i - 1] - diff[i])
                zi = float(z_agl_m[i - 1] + frac * (z_agl_m[i] - z_agl_m[i - 1]))
            else:
                zi = float(max(0.0, z_agl_m[i - 1])) if np.isfinite(z_agl_m[i - 1]) else 0.0
            if np.isfinite(lcl_agl_m):
                return float(min(zi, lcl_agl_m))
            return zi
    if np.isfinite(lcl_agl_m):
        return float(lcl_agl_m)
    return float(z_agl_m[-1]) if len(z_agl_m) and np.isfinite(z_agl_m[-1]) else float("nan")


def compute_ccl_and_trigger_temp(prof: dict[str, Any]) -> dict[str, float]:
    """Compute Convective Condensation Level (CCL) and trigger temperature from lowest 50 hPa."""
    p_hpa = np.asarray(prof["p_hpa"], dtype=float)
    t_c = np.asarray(prof["t_c"], dtype=float)
    td_c = np.asarray(prof["td_c"], dtype=float)
    z_m = np.asarray(prof.get("z_m", np.full_like(p_hpa, np.nan)), dtype=float)

    nan_out = {"ccl_p_hpa": float("nan"), "ccl_m_agl": float("nan"), "trigger_temp_c": float("nan")}
    ok = np.isfinite(p_hpa) & np.isfinite(t_c) & np.isfinite(td_c)
    if np.count_nonzero(ok) < 3:
        return nan_out

    p, t, td, z = p_hpa[ok], t_c[ok], td_c[ok], z_m[ok]
    order = np.argsort(p)[::-1]
    p, t, td, z = p[order], t[order], td[order], z[order]

    sfc_elev_m = float(prof.get("sfc_elev_m", z[0] if np.isfinite(z[0]) else 0.0))
    ml_mask = p >= (p[0] - 50.0)
    if np.count_nonzero(ml_mask) < 1:
        return nan_out

    try:
        # Mean lowest-50-hPa dewpoint mixing ratio
        w_ml = float(
            np.nanmean(
                mpcalc.saturation_mixing_ratio(p[ml_mask] * units.hPa, td[ml_mask] * units.degC)
                .to("kg/kg")
                .magnitude
            )
        )
        ws_env = (
            mpcalc.saturation_mixing_ratio(p * units.hPa, t * units.degC)
            .to("kg/kg")
            .magnitude
        )
    except Exception:
        return nan_out

    diff = ws_env - w_ml
    # Skip saturated surface layers where diff <= 0 immediately at ground
    idx = np.where((diff[:-1] > 0) & (diff[1:] <= 0))[0]
    if idx.size == 0:
        return nan_out

    i = int(idx[0])
    frac = diff[i] / (diff[i] - diff[i + 1])
    ccl_p = float(p[i] + frac * (p[i + 1] - p[i]))
    ccl_t_c = float(t[i] + frac * (t[i + 1] - t[i]))
    ccl_m_agl = _height_agl_from_p(p, z, p[0], sfc_elev_m, ccl_p)
    trigger_temp_c = float((ccl_t_c + 273.15) * (p[0] / ccl_p) ** 0.2854 - 273.15)

    return {
        "ccl_p_hpa": ccl_p,
        "ccl_m_agl": ccl_m_agl,
        "trigger_temp_c": trigger_temp_c,
    }


def _interp_wind_at_agl(
    z_agl_m: np.ndarray, u_ms: np.ndarray, v_ms: np.ndarray, target_agl_m: float
) -> tuple[float, float]:
    ok = np.isfinite(z_agl_m) & np.isfinite(u_ms) & np.isfinite(v_ms)
    if np.count_nonzero(ok) < 2:
        return (float("nan"), float("nan"))
    z_ok, u_ok, v_ok = z_agl_m[ok], u_ms[ok], v_ms[ok]
    order = np.argsort(z_ok)
    z_ok, u_ok, v_ok = z_ok[order], u_ok[order], v_ok[order]
    if target_agl_m < z_ok[0] or target_agl_m > z_ok[-1]:
        return (float("nan"), float("nan"))
    return (float(np.interp(target_agl_m, z_ok, u_ok)), float(np.interp(target_agl_m, z_ok, v_ok)))


def _shortest_angle_deg(a_deg: float, b_deg: float) -> float:
    return float(abs((a_deg - b_deg + 180.0) % 360.0 - 180.0))


def _wind_dir_from_deg(u_ms: float, v_ms: float) -> float:
    return float((math.degrees(math.atan2(-u_ms, -v_ms)) + 360.0) % 360.0)


def compute_profile_diagnostics(prof: dict[str, Any]) -> dict[str, Any]:
    """Compute SB/ML LCL, CCL/T_trig, dry zi, CAPE/CIN, and 0-600 m winch-tow shear."""
    p_hpa = np.asarray(prof["p_hpa"], dtype=float)
    t_c = np.asarray(prof["t_c"], dtype=float)
    td_c = np.asarray(prof["td_c"], dtype=float)
    u_ms = np.asarray(prof["u_ms"], dtype=float)
    v_ms = np.asarray(prof["v_ms"], dtype=float)
    z_m = np.asarray(prof.get("z_m", np.full_like(p_hpa, np.nan)), dtype=float)

    ts_utc = prof.get("valid_time") or prof.get("nominal_time")
    sfc_meta = prof.get("surface") or {}
    rad_sw = sfc_meta.get("radiation_global_wm2")
    regime = classify_regime(ts_utc, radiation_global_wm2=rad_sw)

    ok = np.isfinite(p_hpa) & np.isfinite(t_c) & np.isfinite(td_c)
    if np.count_nonzero(ok) < 2:
        return {
            "regime": regime,
            "sfc_t_c": float("nan"),
            "sfc_td_c": float("nan"),
            "sfc_u_ms": float("nan"),
            "sfc_v_ms": float("nan"),
            "sblcl_p_hpa": float("nan"),
            "sblcl_m_agl": float("nan"),
            "mllcl_p_hpa": float("nan"),
            "mllcl_m_agl": float("nan"),
            "ccl_p_hpa": float("nan"),
            "ccl_m_agl": float("nan"),
            "trigger_temp_c": float("nan"),
            "zi_m_agl": float("nan"),
            "cape_jkg": float("nan"),
            "cin_jkg": float("nan"),
            "shear_600m_ms": float("nan"),
            "dir_shear_600m_deg": float("nan"),
        }

    p, t, td, u, v, z = p_hpa[ok], t_c[ok], td_c[ok], u_ms[ok], v_ms[ok], z_m[ok]
    order = np.argsort(p)[::-1]
    p, t, td, u, v, z = p[order], t[order], td[order], u[order], v[order], z[order]

    sfc_elev_m = float(prof.get("sfc_elev_m", z[0] if np.isfinite(z[0]) else 0.0))
    if np.count_nonzero(np.isfinite(z)) >= 2:
        z_agl = np.maximum(0.0, z - sfc_elev_m)
    else:
        z_agl = np.maximum(0.0, 44330.0 * (1.0 - (p / p[0]) ** (1.0 / 5.255)))

    sfc_t, sfc_td = float(t[0]), float(td[0])
    sfc_u, sfc_v = float(u[0]), float(v[0])

    try:
        sb_lcl_p, _ = mpcalc.lcl(p[0] * units.hPa, sfc_t * units.degC, sfc_td * units.degC)
        sblcl_p_hpa = float(sb_lcl_p.to("hPa").magnitude)
    except Exception:
        sblcl_p_hpa = float("nan")
    sblcl_m_agl = _height_agl_from_p(p, z, p[0], sfc_elev_m, sblcl_p_hpa)
    if not np.isfinite(sblcl_m_agl):
        sblcl_m_agl = _espy_lcl_agl_m(sfc_t, sfc_td)

    mllcl_p_hpa = sblcl_p_hpa
    mllcl_m_agl = sblcl_m_agl
    ml_theta_k = (sfc_t + 273.15) * (1000.0 / p[0]) ** 0.2854
    try:
        if (p[0] - p[-1]) > 55.0:
            mp, mt, mtd = mpcalc.mixed_parcel(
                p * units.hPa, t * units.degC, td * units.degC, depth=50 * units.hPa
            )
            ml_lcl_p, _ = mpcalc.lcl(mp, mt, mtd)
            mllcl_p_hpa = float(ml_lcl_p.to("hPa").magnitude)
            mllcl_m_agl = _height_agl_from_p(p, z, p[0], sfc_elev_m, mllcl_p_hpa)
            ml_theta_k = float(
                (mt.to("K").magnitude) * (1000.0 / mp.to("hPa").magnitude) ** 0.2854
            )
    except Exception:
        pass

    ccl_info = compute_ccl_and_trigger_temp(prof)
    zi_m_agl = _compute_dry_zi_agl_m(p, t, z_agl, ml_theta_k, mllcl_m_agl)

    cape_jkg = 0.0
    cin_jkg = 0.0
    try:
        if (p[0] - p[-1]) > 150.0:
            cape_q, cin_q = mpcalc.mixed_layer_cape_cin(
                p * units.hPa, t * units.degC, td * units.degC, depth=50 * units.hPa
            )
            c_val = float(cape_q.to("J/kg").magnitude)
            i_val = float(cin_q.to("J/kg").magnitude)
            cape_jkg = c_val if np.isfinite(c_val) else 0.0
            cin_jkg = i_val if np.isfinite(i_val) else 0.0
    except Exception:
        cape_jkg = 0.0
        cin_jkg = 0.0

    u0, v0 = _interp_wind_at_agl(z_agl, u, v, float(z_agl[0]))
    u600, v600 = _interp_wind_at_agl(z_agl, u, v, 600.0)
    if np.isfinite(u0) and np.isfinite(v0) and np.isfinite(u600) and np.isfinite(v600):
        shear_600m_ms = float(math.hypot(u600 - u0, v600 - v0))
        spd0 = math.hypot(u0, v0)
        spd600 = math.hypot(u600, v600)
        if spd0 >= 0.5 and spd600 >= 0.5:
            dir_shear_600m_deg = _shortest_angle_deg(
                _wind_dir_from_deg(u0, v0), _wind_dir_from_deg(u600, v600)
            )
        else:
            dir_shear_600m_deg = 0.0
    else:
        shear_600m_ms = float("nan")
        dir_shear_600m_deg = float("nan")

    return {
        "regime": regime,
        "sfc_t_c": sfc_t,
        "sfc_td_c": sfc_td,
        "sfc_u_ms": sfc_u,
        "sfc_v_ms": sfc_v,
        "sblcl_p_hpa": sblcl_p_hpa,
        "sblcl_m_agl": sblcl_m_agl,
        "mllcl_p_hpa": mllcl_p_hpa,
        "mllcl_m_agl": mllcl_m_agl,
        "ccl_p_hpa": ccl_info["ccl_p_hpa"],
        "ccl_m_agl": ccl_info["ccl_m_agl"],
        "trigger_temp_c": ccl_info["trigger_temp_c"],
        "zi_m_agl": zi_m_agl,
        "cape_jkg": cape_jkg,
        "cin_jkg": cin_jkg,
        "shear_600m_ms": shear_600m_ms,
        "dir_shear_600m_deg": dir_shear_600m_deg,
    }


def compute_winch_score(
    wind_speed_ms: float,
    gust_ms: float,
    crosswind_ms: float,
    shear_600m_ms: float,
) -> tuple[float, str]:
    """Return a 0-100 winch-tow suitability score and GO/MARGINAL/NO-GO status."""
    score = 100.0
    if np.isfinite(wind_speed_ms) and wind_speed_ms > 5.0:
        score -= (wind_speed_ms - 5.0) * 12.0
    if np.isfinite(crosswind_ms) and crosswind_ms > 2.5:
        score -= (crosswind_ms - 2.5) * 15.0
    if np.isfinite(gust_ms) and np.isfinite(wind_speed_ms):
        gust_factor = max(0.0, gust_ms - wind_speed_ms)
        if gust_factor > 3.0:
            score -= (gust_factor - 3.0) * 10.0
    if np.isfinite(shear_600m_ms) and shear_600m_ms > 6.0:
        score -= (shear_600m_ms - 6.0) * 6.0

    score = float(np.clip(score, 0.0, 100.0))
    if score >= 65.0 and (not np.isfinite(crosswind_ms) or crosswind_ms <= 4.5):
        status = "GO"
    elif score >= 35.0:
        status = "MARGINAL"
    else:
        status = "NO-GO"
    return score, status


def compute_soaring_metrics(
    diag: dict[str, Any],
    surface: dict[str, Any],
    bowen_ratio: float = 0.7,
    snow_cm: float | None = None,
    pg_sink_ms: float = 1.05,
) -> dict[str, Any]:
    """Compute Deardorff w*, cloud-shading factor, paraglider climb, B/S ratio, and winch score."""
    eff_bowen = 0.15 if (snow_cm is not None and np.isfinite(snow_cm) and snow_cm > 2.0) else float(bowen_ratio)

    sw_wm2 = float(surface.get("radiation_global_wm2", float("nan")))
    rn_wm2 = max(0.0, 0.72 * sw_wm2 - 35.0) if np.isfinite(sw_wm2) else 0.0
    g_wm2 = 0.1 * rn_wm2
    h_wm2 = (eff_bowen / (1.0 + eff_bowen)) * (rn_wm2 - g_wm2)

    rho = 1.225
    cp = 1004.0
    buoy_flux = h_wm2 / (rho * cp)
    zi_m = max(0.0, float(diag.get("zi_m_agl", 0.0))) if np.isfinite(diag.get("zi_m_agl", np.nan)) else 0.0

    if buoy_flux > 0.0 and zi_m > 0.0:
        w_star = float(((9.80665 / 288.0) * buoy_flux * zi_m) ** (1.0 / 3.0))
    else:
        w_star = 0.0

    lcc = float(surface.get("low_cloud_pct", 0.0)) if np.isfinite(surface.get("low_cloud_pct", np.nan)) else 0.0
    mcc = float(surface.get("mid_cloud_pct", 0.0)) if np.isfinite(surface.get("mid_cloud_pct", np.nan)) else 0.0
    hcc = float(surface.get("high_cloud_pct", 0.0)) if np.isfinite(surface.get("high_cloud_pct", np.nan)) else 0.0
    shading_factor = float(
        np.clip(1.0 - 0.55 * (lcc / 100.0) - 0.35 * (mcc / 100.0) - 0.15 * (hcc / 100.0), 0.2, 1.0)
    )

    pg_climb_raw = 0.45 * w_star - pg_sink_ms
    pg_climb_ms = max(0.0, pg_climb_raw)

    shear_600m = float(diag.get("shear_600m_ms", float("nan")))
    bs_ratio = float(w_star / max(0.5, shear_600m)) if np.isfinite(shear_600m) else float("nan")

    u10 = float(surface.get("u10_ms", float("nan")))
    v10 = float(surface.get("v10_ms", float("nan")))
    spd10 = math.hypot(u10, v10) if (np.isfinite(u10) and np.isfinite(v10)) else float("nan")
    gust = float(surface.get("wind_gust_ms", float("nan")))
    winch_score, winch_status = compute_winch_score(spd10, gust, float("nan"), shear_600m)

    return {
        "effective_bowen_ratio": eff_bowen,
        "rn_wm2": float(rn_wm2),
        "sensible_heat_wm2": float(h_wm2),
        "w_star_ms": w_star,
        "shading_factor": shading_factor,
        "pg_climb_raw_ms": float(pg_climb_raw),
        "pg_climb_ms": float(pg_climb_ms),
        "bs_ratio": bs_ratio,
        "winch_score_0_100": winch_score,
        "winch_status": winch_status,
    }


def winch_runway_components(u_ms: float, v_ms: float, runways_deg: list[int]) -> dict[str, Any]:
    """Compute wind speed/direction and best-runway headwind & crosswind components."""
    if not (np.isfinite(u_ms) and np.isfinite(v_ms)) or not runways_deg:
        return {
            "best_runway": None,
            "wind_speed_ms": float("nan"),
            "wind_dir_deg": float("nan"),
            "headwind_ms": float("nan"),
            "crosswind_ms": float("nan"),
        }

    spd = math.hypot(u_ms, v_ms)
    wdir = _wind_dir_from_deg(u_ms, v_ms)

    best: dict[str, Any] | None = None
    for rwy in runways_deg:
        angle_rad = math.radians(wdir - rwy)
        headwind = spd * math.cos(angle_rad)
        crosswind = abs(spd * math.sin(angle_rad))
        cand = {
            "best_runway": int(rwy),
            "wind_speed_ms": float(spd),
            "wind_dir_deg": float(wdir),
            "headwind_ms": float(headwind),
            "crosswind_ms": float(crosswind),
        }
        if best is None or (round(crosswind, 3), -headwind) < (
            round(best["crosswind_ms"], 3),
            -best["headwind_ms"],
        ):
            best = cand
    return best
