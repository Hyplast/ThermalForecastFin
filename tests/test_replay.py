"""Unit tests for historical convective-day replay helpers."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from thermal_forecast.replay import clear_sky_sw_wm2, idw_interpolate_2d


def test_clear_sky_sw_wm2() -> None:
    june_noon = dt.datetime(2023, 6, 16, 10, 30, tzinfo=dt.timezone.utc)
    dec_noon = dt.datetime(2026, 12, 21, 10, 30, tzinfo=dt.timezone.utc)
    midnight = dt.datetime(2026, 12, 21, 22, 0, tzinfo=dt.timezone.utc)

    assert clear_sky_sw_wm2(61.0, 23.5, june_noon) > 650.0
    assert 0.0 < clear_sky_sw_wm2(61.0, 23.5, dec_noon) < 120.0
    assert clear_sky_sw_wm2(61.0, 23.5, midnight) == 0.0


def test_idw_interpolate_2d() -> None:
    gx = np.array([0.0, 1000.0, 2000.0])
    gy = np.array([0.0, 1000.0])
    pts_x = np.array([0.0, 2000.0, 1000.0])
    pts_y = np.array([0.0, 0.0, 0.0])
    vals = np.array([10.0, 20.0, np.nan])  # NaN ignored cleanly

    grid = idw_interpolate_2d(pts_x, pts_y, vals, gx, gy)
    assert grid.shape == (2, 3)
    assert grid[0, 0] == pytest.approx(10.0, abs=1e-3)
    assert grid[0, 2] == pytest.approx(20.0, abs=1e-3)
    assert grid[0, 1] == pytest.approx(15.0, abs=1e-3)
