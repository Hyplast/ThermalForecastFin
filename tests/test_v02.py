"""Offline unit tests for thermal-forecast v0.2 modules."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from thermal_forecast.config import load_config
from thermal_forecast.ingest.igc import parse_igc_header_and_stats
from thermal_forecast.physics.thermo import (
    classify_regime,
    compute_soaring_metrics,
    compute_winch_score,
)
from thermal_forecast.viz.maps import compute_convergence_1e4, plot_spatial_summary


def test_classify_regime_solar_aware() -> None:
    summer_noon = dt.datetime(2026, 6, 21, 12, 0, tzinfo=dt.timezone.utc)
    winter_noon = dt.datetime(2026, 12, 21, 12, 0, tzinfo=dt.timezone.utc)
    night = dt.datetime(2026, 6, 21, 0, 0, tzinfo=dt.timezone.utc)

    assert classify_regime(winter_noon, radiation_global_wm2=2.0) == "overcast_or_winter_day"
    assert classify_regime(winter_noon, radiation_global_wm2=None) == "overcast_or_winter_day"
    assert classify_regime(summer_noon, radiation_global_wm2=550.0) == "convective_day"
    assert classify_regime(summer_noon, radiation_global_wm2=40.0) == "overcast_or_winter_day"
    assert classify_regime(night, radiation_global_wm2=0.0) == "nocturnal"


def test_compute_soaring_metrics_summer_vs_winter_snow() -> None:
    summer = compute_soaring_metrics(
        {"zi_m_agl": 1800.0, "shear_600m_ms": 2.0},
        {
            "radiation_global_wm2": 650.0,
            "low_cloud_pct": 15.0,
            "mid_cloud_pct": 0.0,
            "high_cloud_pct": 10.0,
            "u10_ms": 2.0,
            "v10_ms": 1.0,
            "wind_gust_ms": 4.0,
        },
        snow_cm=0.0,
    )
    assert summer["w_star_ms"] > 1.5
    assert summer["effective_bowen_ratio"] == pytest.approx(0.7)
    assert summer["shading_factor"] > 0.8

    snow_overcast = compute_soaring_metrics(
        {"zi_m_agl": 100.0, "shear_600m_ms": 11.0},
        {
            "radiation_global_wm2": 2.0,
            "low_cloud_pct": 100.0,
            "mid_cloud_pct": 100.0,
            "high_cloud_pct": 100.0,
            "u10_ms": 4.0,
            "v10_ms": 2.0,
            "wind_gust_ms": 9.5,
        },
        snow_cm=15.0,
    )
    assert snow_overcast["w_star_ms"] == 0.0
    assert snow_overcast["effective_bowen_ratio"] == pytest.approx(0.15)
    assert snow_overcast["shading_factor"] == pytest.approx(0.2)

    s_go, st_go = compute_winch_score(3.0, 4.5, 1.0, 3.0)
    assert st_go == "GO" and s_go > 80
    s_no, st_no = compute_winch_score(9.5, 15.0, 6.0, 12.0)
    assert st_no == "NO-GO" and s_no < 35


def test_igc_climb_p90_calculation() -> None:
    lines = ["HOSITSite:EFJM", "HFDTE150625"]
    # Simulate 2 m/s steady climb for 120 s (every 10 s)
    for step in range(13):
        sec = 10 * 3600 + step * 10
        hh, mm, ss = sec // 3600, (sec % 3600) // 60, sec % 60
        alt = 150 + step * 20
        lines.append(f"B{hh:02d}{mm:02d}{ss:02d}6146734N02242984EA{alt:05d}{alt:05d}")
    rec = parse_igc_header_and_stats("\n".join(lines), filename="climb.igc")
    assert rec is not None
    assert rec["climb_p90_ms"] == pytest.approx(2.0, abs=0.05)
    assert rec["max_climb_ms"] == pytest.approx(2.0, abs=0.05)


def test_convergence_and_spatial_map_smoke(tmp_path: Path) -> None:
    x = np.linspace(210_000.0, 410_000.0, 21)
    y = np.linspace(6_660_000.0, 6_860_000.0, 21)
    xx, yy = np.meshgrid(x, y)
    # Converging flow toward center: du/dx < 0 -> positive convergence
    u = -1.0e-4 * (xx - 310_000.0)
    v = np.zeros_like(u)
    conv = compute_convergence_1e4(u, v, x, y)
    assert np.allclose(conv, 1.0, atol=1e-3)

    ds = xr.Dataset(
        {
            "air_temperature_4": (("time", "y", "x"), np.full((1, 21, 21), 293.15)),
            "dew_point_temperature_10": (("time", "y", "x"), np.full((1, 21, 21), 283.15)),
            "eastward_wind_23": (("time", "y", "x"), u[None, :, :]),
            "northward_wind_24": (("time", "y", "x"), v[None, :, :]),
            "wind_speed_of_gust_417": (("time", "y", "x"), np.full((1, 21, 21), 6.0)),
            "cloud_area_fraction_79": (("time", "y", "x"), np.linspace(0.0, 1.0, 21 * 21).reshape(1, 21, 21)),
        },
        coords={
            "time": [np.datetime64("2026-06-15T12:00:00")],
            "x": x,
            "y": y,
        },
    )
    nc = tmp_path / "sfc.nc"
    ds.to_netcdf(nc)
    png = tmp_path / "map.png"
    cfg = load_config()
    plot_spatial_summary(
        surface_nc=nc,
        sites=cfg.sites,
        radiosonde_lat=cfg.radiosonde.lat,
        radiosonde_lon=cfg.radiosonde.lon,
        target_time_utc=dt.datetime(2026, 6, 15, 12, 0, tzinfo=dt.timezone.utc),
        output_png=png,
        origin_time=dt.datetime(2026, 6, 15, 6, 0, tzinfo=dt.timezone.utc),
    )
    assert png.exists() and png.stat().st_size > 10_000
