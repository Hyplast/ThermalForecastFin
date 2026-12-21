"""2D EPSG:3067 spatial summary maps for southern Finland soaring & convergence."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from thermal_forecast.config import Site, latlon_to_epsg3067
from thermal_forecast.ingest.meps import (
    _find_name,
    _select_nearest_time,
    _to_degc,
    open_netcdf,
)


def compute_convergence_1e4(
    u_ms: np.ndarray, v_ms: np.ndarray, x_m: np.ndarray, y_m: np.ndarray
) -> np.ndarray:
    """Compute horizontal wind convergence -(du/dx + dv/dy) in units of 1e-4 s^-1."""
    dx = float(np.median(np.diff(x_m)))
    dy = float(np.median(np.diff(y_m)))
    du_dx = np.gradient(u_ms, dx, axis=1)
    dv_dy = np.gradient(v_ms, dy, axis=0)
    return -(du_dx + dv_dy) * 1.0e4


def _overlay_sites(
    ax: plt.Axes,
    sites: dict[str, Site],
    radiosonde_lat: float,
    radiosonde_lon: float,
    x0_km: float,
    y0_km: float,
) -> None:
    rx, ry = latlon_to_epsg3067(radiosonde_lat, radiosonde_lon)
    ax.scatter(
        rx / 1000.0 - x0_km,
        ry / 1000.0 - y0_km,
        marker="*",
        s=120,
        color="#ffd700",
        edgecolors="#111111",
        linewidths=0.8,
        zorder=6,
    )
    ax.text(
        rx / 1000.0 - x0_km + 2.5,
        ry / 1000.0 - y0_km + 2.5,
        "Jokioinen",
        fontsize=6.8,
        fontweight="bold",
        color="#111111",
        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "alpha": 0.72, "edgecolor": "none"},
        zorder=7,
    )
    for icao, site in sites.items():
        sx, sy = latlon_to_epsg3067(site.lat, site.lon)
        px = sx / 1000.0 - x0_km
        py = sy / 1000.0 - y0_km
        ax.scatter(px, py, marker="^", s=34, color="#111111", edgecolors="white", linewidths=0.5, zorder=5)
        ax.text(
            px + 2.5,
            py - 1.5,
            icao,
            fontsize=6.5,
            color="#111111",
            bbox={"boxstyle": "round,pad=0.1", "facecolor": "white", "alpha": 0.65, "edgecolor": "none"},
            zorder=6,
        )


def plot_spatial_summary(
    surface_nc: Path,
    sites: dict[str, Site],
    radiosonde_lat: float,
    radiosonde_lon: float,
    target_time_utc: dt.datetime,
    output_png: Path,
    origin_time: dt.datetime | None = None,
) -> Path:
    """Render 3-panel 2D EPSG:3067 map: LCL+barbs, convergence, and gust+cloud cover."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    with open_netcdf(surface_nc) as ds:
        ds_t, valid_time = _select_nearest_time(ds, target_time_utc)
        x_m = np.asarray(ds_t["x"].values, dtype=float)
        y_m = np.asarray(ds_t["y"].values, dtype=float)

        t_name = _find_name(ds_t.data_vars, ("air_temperature", "temperature"), ("air_temperature",))
        td_name = _find_name(ds_t.data_vars, ("dew_point_temperature", "dewpoint"), ("dew_point_temperature",))
        u_name = _find_name(ds_t.data_vars, ("eastward_wind", "windums"), ("eastward_wind",))
        v_name = _find_name(ds_t.data_vars, ("northward_wind", "windvms"), ("northward_wind",))
        g_name = _find_name(ds_t.data_vars, ("wind_speed_of_gust", "windgust", "gust"))
        tcc_name = next((k for k in ds_t.data_vars if k.lower().startswith("cloud_area_fraction")), None)

        t_c = _to_degc(np.asarray(ds_t[t_name].values, dtype=float), str(ds_t[t_name].attrs.get("units", "")))
        td_c = _to_degc(np.asarray(ds_t[td_name].values, dtype=float), str(ds_t[td_name].attrs.get("units", "")))
        u_ms = np.asarray(ds_t[u_name].values, dtype=float)
        v_ms = np.asarray(ds_t[v_name].values, dtype=float)
        gust_ms = np.asarray(ds_t[g_name].values, dtype=float) if g_name else np.hypot(u_ms, v_ms)
        tcc = np.asarray(ds_t[tcc_name].values, dtype=float) if tcc_name else np.full_like(t_c, np.nan)
        if np.isfinite(tcc).any() and np.nanmax(tcc) <= 1.05:
            tcc = tcc * 100.0

    lcl_m = np.maximum(0.0, 125.0 * (t_c - td_c))
    conv = compute_convergence_1e4(u_ms, v_ms, x_m, y_m)

    # Express coordinates in km from southwest corner of EPSG:3067 crop
    x0_km = float(x_m.min() / 1000.0)
    y0_km = float(y_m.min() / 1000.0)
    x_km = x_m / 1000.0 - x0_km
    y_km = y_m / 1000.0 - y0_km
    xx, yy = np.meshgrid(x_km, y_km)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), sharex=True, sharey=True)

    # Panel 1: Surface LCL + 10 m wind barbs
    im0 = axes[0].pcolormesh(xx, yy, lcl_m, cmap="viridis", shading="auto", vmin=0, vmax=max(500.0, float(np.nanpercentile(lcl_m, 98))))
    step = max(1, len(x_km) // 11)
    barb_color = "#ffffff" if (np.isfinite(lcl_m).any() and float(np.nanmedian(lcl_m)) < 250.0) else "#222222"
    axes[0].barbs(
        xx[::step, ::step],
        yy[::step, ::step],
        u_ms[::step, ::step] * 1.94384,
        v_ms[::step, ::step] * 1.94384,
        length=5,
        color=barb_color,
        alpha=0.85,
    )
    cbar0 = fig.colorbar(im0, ax=axes[0], shrink=0.82, pad=0.03)
    cbar0.set_label("m AGL")
    axes[0].set_title("Surface LCL & 10 m Wind (kt)")

    # Panel 2: Low-level wind convergence
    vmax_c = max(0.5, float(np.nanpercentile(np.abs(conv), 98)))
    im1 = axes[1].pcolormesh(xx, yy, conv, cmap="RdBu_r", shading="auto", vmin=-vmax_c, vmax=vmax_c)
    cbar1 = fig.colorbar(im1, ax=axes[1], shrink=0.82, pad=0.03)
    cbar1.set_label("×10⁻⁴ s⁻¹")
    axes[1].set_title("10 m Convergence (+ = lift)")

    # Panel 3: Wind gust + cloud cover contours
    im2 = axes[2].pcolormesh(xx, yy, gust_ms, cmap="magma_r", shading="auto", vmin=0, vmax=max(10.0, float(np.nanmax(gust_ms))))
    if np.isfinite(tcc).any() and (np.nanmax(tcc) - np.nanmin(tcc)) > 5.0:
        cs = axes[2].contour(xx, yy, tcc, levels=[25, 50, 75, 95], colors="cyan", linewidths=1.0)
        axes[2].clabel(cs, fmt="%.0f%%", fontsize=7)
    cbar2 = fig.colorbar(im2, ax=axes[2], shrink=0.82, pad=0.03)
    cbar2.set_label("m/s")
    axes[2].set_title("10 m Gust & TCC Contours (%)")

    for ax in axes:
        _overlay_sites(ax, sites, radiosonde_lat, radiosonde_lon, x0_km, y0_km)
        ax.set_aspect("equal")
        ax.set_xlabel("km E (EPSG:3067)")
    axes[0].set_ylabel("km N (EPSG:3067)")

    init_str = origin_time.strftime("%Y-%m-%d %H:%MZ") if origin_time else "latest"
    lead_str = (
        f"T+{(valid_time - origin_time).total_seconds() / 3600.0:.1f}h" if origin_time else "n/a"
    )
    fig.suptitle(
        f"MEPS 2.5 km Southern Finland (200×200 km EPSG:3067) — Init {init_str} | Valid {valid_time.strftime('%Y-%m-%d %H:%MZ')} ({lead_str})",
        fontsize=12.0,
        y=0.98,
    )
    fig.text(
        0.015,
        0.01,
        "Data: © Finnish Meteorological Institute (FMI Open Data), CC BY 4.0",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.94])
    plt.savefig(output_png, dpi=150)
    plt.close(fig)
    return output_png
