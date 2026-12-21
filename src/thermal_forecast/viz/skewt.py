"""Skew-T comparison plot for Jokioinen sounding vs. MEPS hybrid+surface profile."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from metpy.plots import SkewT
from metpy.units import units


def thin_by_pressure(p_hpa: np.ndarray, min_step_hpa: float = 35.0) -> np.ndarray:
    """Thin vertical levels so plotted wind barbs do not overlap."""
    keep: list[int] = []
    last_p = np.inf
    for i, p in enumerate(p_hpa):
        if np.isfinite(p) and (last_p - float(p)) >= min_step_hpa:
            keep.append(i)
            last_p = float(p)
    return np.asarray(keep, dtype=int)


def plot_skewt_comparison(
    obs: dict[str, Any],
    meps: dict[str, Any],
    obs_diag: dict[str, Any],
    meps_diag: dict[str, Any],
    output_png: Path,
    origin_time: dt.datetime | None = None,
    lead_hours: float | None = None,
    is_leakage: bool = False,
    top_hpa: float = 400.0,
) -> Path:
    """Render and save Skew-T comparison with thinned wind barbs on both Obs and MEPS."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(11.0, 9.2))
    skew = SkewT(fig, rotation=45, rect=(0.08, 0.10, 0.72, 0.77))

    skew.plot_dry_adiabats(t0=np.arange(220, 340, 10) * units.K, alpha=0.25, linewidths=0.8)
    skew.plot_moist_adiabats(t0=np.arange(240, 315, 5) * units.K, alpha=0.20, linewidths=0.8)
    skew.plot_mixing_lines(alpha=0.25, linewidths=0.8)

    skew.plot(obs["p_hpa"] * units.hPa, obs["t_c"] * units.degC, color="#d62728", lw=2.0, label="Obs T")
    obs_td_ok = np.isfinite(obs["td_c"])
    skew.plot(
        obs["p_hpa"][obs_td_ok] * units.hPa,
        obs["td_c"][obs_td_ok] * units.degC,
        color="#1f77b4",
        lw=2.0,
        label="Obs Td",
    )

    skew.plot(
        meps["p_hpa"] * units.hPa,
        meps["t_c"] * units.degC,
        color="#d62728",
        ls="--",
        lw=1.8,
        label="MEPS Hyb+Sfc T",
    )
    meps_td_ok = np.isfinite(meps["td_c"])
    skew.plot(
        meps["p_hpa"][meps_td_ok] * units.hPa,
        meps["td_c"][meps_td_ok] * units.degC,
        color="#1f77b4",
        ls="--",
        lw=1.8,
        label="MEPS Hyb+Sfc Td",
    )

    obs_w_ok = np.isfinite(obs["u_ms"]) & np.isfinite(obs["v_ms"]) & (obs["p_hpa"] >= top_hpa)
    if np.any(obs_w_ok):
        po, uo, vo = obs["p_hpa"][obs_w_ok], obs["u_ms"][obs_w_ok], obs["v_ms"][obs_w_ok]
        idx = thin_by_pressure(po, min_step_hpa=35.0)
        skew.plot_barbs(
            po[idx] * units.hPa,
            (uo[idx] * units("m/s")).to("knots"),
            (vo[idx] * units("m/s")).to("knots"),
            xloc=1.03,
            x_clip_radius=0.22,
            y_clip_radius=0.08,
            barbcolor="#222222",
            length=6,
        )

    meps_w_ok = np.isfinite(meps["u_ms"]) & np.isfinite(meps["v_ms"]) & (meps["p_hpa"] >= top_hpa)
    if np.any(meps_w_ok):
        pm, um, vm = meps["p_hpa"][meps_w_ok], meps["u_ms"][meps_w_ok], meps["v_ms"][meps_w_ok]
        idx = thin_by_pressure(pm, min_step_hpa=35.0)
        skew.plot_barbs(
            pm[idx] * units.hPa,
            (um[idx] * units("m/s")).to("knots"),
            (vm[idx] * units("m/s")).to("knots"),
            xloc=1.12,
            x_clip_radius=0.22,
            y_clip_radius=0.08,
            barbcolor="#d95f02",
            length=6,
        )

    t_sfc = obs_diag["sfc_t_c"] if np.isfinite(obs_diag["sfc_t_c"]) else 0.0
    skew.ax.set_ylim(1050, top_hpa)
    skew.ax.set_xlim(min(-40, np.floor(t_sfc - 28)), max(25, np.ceil(t_sfc + 16)))
    skew.ax.axvline(0, color="navy", linestyle=":", linewidth=1.0, alpha=0.6)

    init_str = origin_time.strftime("%Y-%m-%d %H:%MZ") if origin_time else "unknown"
    lead_str = f"T{lead_hours:+.1f}h" if lead_hours is not None else "n/a"
    leak_str = " [LEAKAGE]" if is_leakage else ""
    sfc = meps.get("surface", {})

    summary = (
        f"Init: {init_str} | Lead: {lead_str}{leak_str} | Regime: {meps_diag['regime']}\n"
        f"Bias (M-O) : ΔT={meps_diag['sfc_t_c'] - obs_diag['sfc_t_c']:+.1f}°C, "
        f"ΔTd={meps_diag['sfc_td_c'] - obs_diag['sfc_td_c']:+.1f}°C\n"
        f"ML-LCL AGL : Obs={obs_diag['mllcl_m_agl']:.0f} m, "
        f"MEPS={meps_diag['mllcl_m_agl']:.0f} m "
        f"(Δ={meps_diag['mllcl_m_agl'] - obs_diag['mllcl_m_agl']:+.0f} m)\n"
        f"0-600m Sh  : Obs={obs_diag['shear_600m_ms']:.1f} m/s ({obs_diag['dir_shear_600m_deg']:.0f}°), "
        f"MEPS={meps_diag['shear_600m_ms']:.1f} m/s ({meps_diag['dir_shear_600m_deg']:.0f}°)\n"
        f"Clouds/Rad : TCC={sfc.get('total_cloud_pct', np.nan):.0f}% "
        f"(L/M/H {sfc.get('low_cloud_pct', np.nan):.0f}/{sfc.get('mid_cloud_pct', np.nan):.0f}/{sfc.get('high_cloud_pct', np.nan):.0f}%) | "
        f"SW={sfc.get('radiation_global_wm2', np.nan):.0f} W/m²"
    )
    skew.ax.text(
        0.02,
        0.02,
        summary,
        transform=skew.ax.transAxes,
        fontsize=8.2,
        family="monospace",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9, "edgecolor": "#bbbbbb"},
    )

    skew.ax.set_xlabel("Temperature (°C)")
    skew.ax.set_ylabel("Pressure (hPa)")
    skew.ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.suptitle(
        f"Jokioinen Ilmala ({obs['id']}) — Launch {obs['launch_time'].strftime('%Y-%m-%d %H:%MZ')} "
        f"(nom {obs['nominal_time'].strftime('%H:%MZ')}) vs MEPS {meps['valid_time'].strftime('%H:%MZ')}\n"
        f"EPSG:3067 cell: x={meps['grid_meta']['grid_x']:.0f} m, y={meps['grid_meta']['grid_y']:.0f} m "
        f"({meps['grid_meta']['levels_above_sfc']} hybrid lvls above sfc)",
        fontsize=11.0,
        y=0.955,
    )
    fig.text(
        0.08,
        0.02,
        "Data: © Finnish Meteorological Institute (FMI Open Data), CC BY 4.0",
        fontsize=8,
        color="#555555",
    )
    plt.savefig(output_png, dpi=150)
    plt.close(fig)
    return output_png
