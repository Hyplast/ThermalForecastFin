"""Unit tests for 2D thermal field engine and interactive Leaflet map generator."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from thermal_forecast.config import load_config
from thermal_forecast.physics.grid2d import compute_2d_thermal_fields, render_layer_png_b64
from thermal_forecast.viz.thermal_map import build_thermal_map_html


def _make_synthetic_pair(tmp_path: Path) -> tuple[Path, Path]:
    ny, nx, nz = 15, 15, 10
    x = np.linspace(210_000.0, 410_000.0, nx)
    y = np.linspace(6_660_000.0, 6_860_000.0, ny)
    xx, yy = np.meshgrid(x, y)
    lat = 60.0 + (yy - y.min()) / (y.max() - y.min()) * 1.9
    lon = 21.5 + (xx - x.min()) / (x.max() - x.min()) * 3.9

    z_agl = np.linspace(50.0, 2750.0, nz)
    p_hyb = 1000.0 * np.exp(-z_agl / 8400.0) * 100.0  # Pa
    # Unstable lapse rate up to ~1500 m, then strong cap
    t_prof = np.where(z_agl <= 1500.0, 20.0 - 0.0098 * z_agl, 5.3 + 0.003 * (z_agl - 1500.0))

    hyb_ds = xr.Dataset(
        {
            "air_pressure_at_sea_level_1": (
                ("time", "hybrid", "y", "x"),
                np.broadcast_to(p_hyb[None, :, None, None], (2, nz, ny, nx)).copy(),
                {"units": "Pa", "standard_name": "air_pressure_at_sea_level"},
            ),
            "air_temperature_4": (
                ("time", "hybrid", "y", "x"),
                np.broadcast_to((t_prof + 273.15)[None, :, None, None], (2, nz, ny, nx)).copy(),
                {"units": "K", "standard_name": "air_temperature"},
            ),
            "geometrical_height_above_topography_3": (
                ("time", "hybrid", "y", "x"),
                np.broadcast_to(z_agl[None, :, None, None], (2, nz, ny, nx)).copy(),
                {"units": "m"},
            ),
        },
        coords={
            "time": [
                np.datetime64("2026-06-15T11:00:00"),
                np.datetime64("2026-06-15T12:00:00"),
            ],
            "hybrid": np.arange(1, nz + 1),
            "y": y,
            "x": x,
            "lat": (("y", "x"), lat),
            "lon": (("y", "x"), lon),
        },
    )

    sfc_ds = xr.Dataset(
        {
            "air_pressure_at_sea_level_1": (
                ("time", "y", "x"),
                np.full((2, ny, nx), 101325.0),
                {"units": "Pa", "standard_name": "air_pressure_at_sea_level"},
            ),
            "geopotential_height_2": (("time", "y", "x"), np.full((2, ny, nx), 100.0), {"units": "gpm"}),
            "air_temperature_4": (("time", "y", "x"), np.full((2, ny, nx), 295.15), {"units": "K"}),
            "dew_point_temperature_10": (("time", "y", "x"), np.full((2, ny, nx), 281.15), {"units": "K"}),
            "eastward_wind_23": (("time", "y", "x"), np.full((2, ny, nx), 3.0)),
            "northward_wind_24": (("time", "y", "x"), np.full((2, ny, nx), 2.0)),
            "wind_speed_of_gust_417": (("time_h", "y", "x"), np.full((2, ny, nx), 6.5)),
            "cloud_area_fraction_79": (("time", "y", "x"), np.full((2, ny, nx), 0.25)),
            "surface_downwelling_shortwave_flux_in_air_317": (("time", "y", "x"), np.full((2, ny, nx), 850.0)),
        },
        coords={
            "time": [
                np.datetime64("2026-06-15T11:00:00"),
                np.datetime64("2026-06-15T12:00:00"),
            ],
            "time_h": [
                np.datetime64("2026-06-15T11:00:00"),
                np.datetime64("2026-06-15T12:00:00"),
            ],
            "y": y,
            "x": x,
            "lat": (("y", "x"), lat),
            "lon": (("y", "x"), lon),
        },
    )

    hyb_nc = tmp_path / "hyb.nc"
    sfc_nc = tmp_path / "sfc.nc"
    hyb_ds.to_netcdf(hyb_nc)
    sfc_ds.to_netcdf(sfc_nc)
    return hyb_nc, sfc_nc


def test_compute_2d_thermal_fields_and_png(tmp_path: Path) -> None:
    hyb_nc, sfc_nc = _make_synthetic_pair(tmp_path)
    fields = compute_2d_thermal_fields(hyb_nc, sfc_nc, snow_cm=0.0)
    assert len(fields["valid_times"]) == 2
    assert fields["bounds"][0][0] == pytest.approx(60.0, abs=0.01)
    assert fields["bounds"][1][0] == pytest.approx(61.9, abs=0.01)

    step0 = fields["steps"][0]
    assert np.nanmedian(step0["lcl_m_agl"]) == pytest.approx(1750.0, abs=10.0)
    assert np.nanmedian(step0["zi_m_agl"]) > 1000.0
    assert np.nanmedian(step0["w_star_ms"]) > 1.5
    assert np.nanmedian(step0["pg_climb_ms"]) >= 0.0

    uri = render_layer_png_b64(step0["w_star_ms"], "plasma", 0.0, 3.5)
    assert uri.startswith("data:image/png;base64,")


def test_build_thermal_map_html_contains_valid_json_and_sites(tmp_path: Path) -> None:
    hyb_nc, sfc_nc = _make_synthetic_pair(tmp_path)
    fields = compute_2d_thermal_fields(hyb_nc, sfc_nc, snow_cm=0.0)
    cfg = load_config()
    out_html = tmp_path / "thermal_map.html"
    build_thermal_map_html(
        fields_2d=fields,
        sites=cfg.sites,
        radiosonde_cfg=cfg.radiosonde,
        output_html=out_html,
        origin_time=dt.datetime(2026, 6, 15, 6, 0, tzinfo=dt.timezone.utc),
    )
    text = out_html.read_text(encoding="utf-8")
    assert "leaflet@1.9.4" in text

    m = re.search(r"const DATA = (\{.*\});", text)
    assert m is not None
    data = json.loads(m.group(1))
    layer_keys = {l["key"] for l in data["layers"]}
    assert layer_keys == {"w_star", "zi", "lcl", "convergence", "gust", "tcc", "bowen", "od_risk", "cu_sky"}
    site_icaos = {s["icao"] for s in data["frames"][0]["sites"]}
    assert {"EFRY", "EFIK", "EFOP", "EFJM", "EFNU", "EFHV", "KARK", "EFTS"}.issubset(site_icaos)
