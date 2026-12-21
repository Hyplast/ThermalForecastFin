"""Unit tests for SYKE CORINE 2024 Bowen ratio mapping and spatial heating contrast."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from thermal_forecast.ingest.corine import corine_code_to_bowen
from thermal_forecast.physics.grid2d import compute_2d_thermal_fields


def test_corine_code_to_bowen_classes() -> None:
    codes = np.array([5231, 5121, 4121, 3122, 3121, 3123, 2111, 1311, 0])
    b = corine_code_to_bowen(codes)
    assert b[0] == pytest.approx(0.02)  # sea
    assert b[1] == pytest.approx(0.05)  # lake
    assert b[2] == pytest.approx(0.25)  # peatbog
    assert b[3] == pytest.approx(0.45)  # coniferous peat
    assert b[4] == pytest.approx(0.85)  # coniferous mineral
    assert b[5] == pytest.approx(1.15)  # coniferous rocky/esker
    assert b[6] == pytest.approx(0.80)  # arable
    assert b[7] == pytest.approx(1.65)  # gravel/mineral extraction
    assert b[8] == pytest.approx(0.70)  # default


def test_spatial_bowen_drives_esker_vs_lake_wstar_contrast(tmp_path: Path) -> None:
    ny, nx, nz = 4, 4, 8
    x = np.linspace(210_000.0, 217_500.0, nx)
    y = np.linspace(6_700_000.0, 6_707_500.0, ny)
    xx, yy = np.meshgrid(x, y)
    lat = 60.5 + (yy - y.min()) / 111_000.0
    lon = 23.0 + (xx - x.min()) / 55_000.0

    z_agl = np.linspace(50.0, 2200.0, nz)
    p_hyb = 1000.0 * np.exp(-z_agl / 8400.0) * 100.0
    t_prof = 20.0 - 0.0095 * z_agl

    hyb_ds = xr.Dataset(
        {
            "air_pressure_at_sea_level_1": (("time", "hybrid", "y", "x"), np.broadcast_to(p_hyb[None, :, None, None], (1, nz, ny, nx)).copy(), {"units": "Pa"}),
            "air_temperature_4": (("time", "hybrid", "y", "x"), np.broadcast_to((t_prof + 273.15)[None, :, None, None], (1, nz, ny, nx)).copy(), {"units": "K"}),
            "geometrical_height_above_topography_3": (("time", "hybrid", "y", "x"), np.broadcast_to(z_agl[None, :, None, None], (1, nz, ny, nx)).copy(), {"units": "m"}),
        },
        coords={"time": [np.datetime64("2026-06-15T12:00:00")], "hybrid": np.arange(1, nz + 1), "y": y, "x": x, "lat": (("y", "x"), lat), "lon": (("y", "x"), lon)},
    )
    sfc_ds = xr.Dataset(
        {
            "air_pressure_at_sea_level_1": (("time", "y", "x"), np.full((1, ny, nx), 101325.0), {"units": "Pa", "standard_name": "air_pressure_at_sea_level"}),
            "geopotential_height_2": (("time", "y", "x"), np.full((1, ny, nx), 100.0), {"units": "gpm"}),
            "air_temperature_4": (("time", "y", "x"), np.full((1, ny, nx), 295.15), {"units": "K"}),
            "dew_point_temperature_10": (("time", "y", "x"), np.full((1, ny, nx), 281.15), {"units": "K"}),
            "eastward_wind_23": (("time", "y", "x"), np.full((1, ny, nx), 2.0)),
            "northward_wind_24": (("time", "y", "x"), np.full((1, ny, nx), 1.0)),
            "wind_speed_of_gust_417": (("time_h", "y", "x"), np.full((1, ny, nx), 4.0)),
            "cloud_area_fraction_79": (("time", "y", "x"), np.full((1, ny, nx), 0.15)),
            "surface_downwelling_shortwave_flux_in_air_317": (("time", "y", "x"), np.full((1, ny, nx), 750.0)),
        },
        coords={"time": [np.datetime64("2026-06-15T12:00:00")], "time_h": [np.datetime64("2026-06-15T12:00:00")], "y": y, "x": x, "lat": (("y", "x"), lat), "lon": (("y", "x"), lon)},
    )

    hyb_nc = tmp_path / "hyb.nc"
    sfc_nc = tmp_path / "sfc.nc"
    hyb_ds.to_netcdf(hyb_nc)
    sfc_ds.to_netcdf(sfc_nc)

    # Left half: lake (B=0.05, water=1.0). Right half: dry esker (B=1.15, water=0.0).
    bowen_2d = np.broadcast_to(np.where(np.arange(nx)[None, :] < 2, 0.05, 1.15), (ny, nx)).copy()
    water_2d = np.broadcast_to(np.where(np.arange(nx)[None, :] < 2, 1.0, 0.0), (ny, nx)).copy()
    fields = compute_2d_thermal_fields(hyb_nc, sfc_nc, snow_cm=0.0, bowen_2d=bowen_2d, water_frac_2d=water_2d)
    w_star = fields["steps"][0]["w_star_ms"]
    assert float(w_star[0, 0]) == 0.0
    assert float(w_star[0, 3]) > 1.8
