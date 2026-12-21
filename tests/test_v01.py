"""Offline unit tests for thermal-forecast v0.1 modules."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pytest

from thermal_forecast.config import (
    core_box_bounds_epsg3067,
    latlon_to_epsg3067,
    load_config,
)
from thermal_forecast.ingest.igc import parse_igc_header_and_stats
from thermal_forecast.ingest.meps import select_forecast_origin
from thermal_forecast.physics.thermo import compute_profile_diagnostics, winch_runway_components
from thermal_forecast.verification.bias_logger import append_bias_record


def test_config_and_epsg3067_bounds() -> None:
    cfg = load_config()
    jx, jy = latlon_to_epsg3067(cfg.radiosonde.lat, cfg.radiosonde.lon)
    assert 300_000 < jx < 320_000
    assert 6_740_000 < jy < 6_760_000

    xmin, ymin, xmax, ymax = core_box_bounds_epsg3067(cfg.core_box)
    # All configured airfields including Jamijarvi (EFJM) must be inside the shifted core box.
    for icao, site in cfg.sites.items():
        sx, sy = latlon_to_epsg3067(site.lat, site.lon)
        assert xmin <= sx <= xmax, f"{icao} easting {sx} outside [{xmin}, {xmax}]"
        assert ymin <= sy <= ymax, f"{icao} northing {sy} outside [{ymin}, {ymax}]"


def test_select_forecast_origin_anti_leakage() -> None:
    t0 = dt.datetime(2026, 6, 15, 0, 0, tzinfo=dt.timezone.utc)
    t3 = dt.datetime(2026, 6, 15, 3, 0, tzinfo=dt.timezone.utc)
    t9 = dt.datetime(2026, 6, 15, 9, 0, tzinfo=dt.timezone.utc)
    target = dt.datetime(2026, 6, 15, 11, 15, tzinfo=dt.timezone.utc)

    origin, is_leak = select_forecast_origin([t0, t3, t9], target, min_lead_hours=3)
    assert origin == t3
    assert is_leak is False

    # Only a too-recent run available -> flagged as leakage
    origin2, is_leak2 = select_forecast_origin([t9], target, min_lead_hours=3)
    assert origin2 == t9
    assert is_leak2 is True


def test_winch_runway_components() -> None:
    # Pure west wind (blowing from 270 deg, u=+5, v=0) on 09/27 runway
    res = winch_runway_components(5.0, 0.0, [90, 270, 150, 330])
    assert res["best_runway"] == 270
    assert res["wind_speed_ms"] == pytest.approx(5.0, abs=1e-3)
    assert res["wind_dir_deg"] == pytest.approx(270.0, abs=1e-3)
    assert res["headwind_ms"] == pytest.approx(5.0, abs=1e-3)
    assert res["crosswind_ms"] == pytest.approx(0.0, abs=1e-3)

    # Pure north wind (from 360 deg, u=0, v=-4) on 09/27 runway -> 4 m/s crosswind
    res_x = winch_runway_components(0.0, -4.0, [90, 270])
    assert res_x["crosswind_ms"] == pytest.approx(4.0, abs=1e-3)
    assert res_x["headwind_ms"] == pytest.approx(0.0, abs=1e-3)


def test_compute_profile_diagnostics_convective_and_stable() -> None:
    p = np.array([1010, 985, 960, 935, 900, 850, 800, 700, 600, 500], dtype=float)
    z = np.array([100, 320, 540, 760, 1080, 1550, 2050, 3100, 4300, 5700], dtype=float)
    t = np.array([22.0, 19.8, 17.6, 15.4, 12.2, 8.5, 5.0, -2.0, -10.0, -19.0], dtype=float)
    td = np.array([10.0, 9.6, 9.2, 8.8, 8.0, 5.0, 1.0, -8.0, -18.0, -30.0], dtype=float)
    u = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0], dtype=float)
    v = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0, 3.0, 3.0], dtype=float)

    diag = compute_profile_diagnostics(
        {
            "valid_time": dt.datetime(2026, 6, 15, 12, 0, tzinfo=dt.timezone.utc),
            "sfc_elev_m": 100.0,
            "p_hpa": p,
            "z_m": z,
            "t_c": t,
            "td_c": td,
            "u_ms": u,
            "v_ms": v,
        }
    )
    assert diag["regime"] == "convective_day"
    assert 1200 < diag["mllcl_m_agl"] < 1900
    assert diag["shear_600m_ms"] > 1.0
    assert math.isfinite(diag["dir_shear_600m_deg"])

    # Strong winter inversion profile must not raise
    t_inv = np.array([-8.0, -4.0, -2.0, -3.0, -5.0, -8.0, -11.0, -18.0, -26.0, -35.0])
    td_inv = t_inv - 2.0
    diag_w = compute_profile_diagnostics(
        {
            "valid_time": dt.datetime(2026, 12, 21, 0, 0, tzinfo=dt.timezone.utc),
            "sfc_elev_m": 100.0,
            "p_hpa": p,
            "z_m": z,
            "t_c": t_inv,
            "td_c": td_inv,
            "u_ms": u,
            "v_ms": v,
        }
    )
    assert diag_w["regime"] == "nocturnal"
    assert diag_w["cape_jkg"] == 0.0
    assert math.isfinite(diag_w["sblcl_m_agl"])


def test_parse_igc_header_and_stats() -> None:
    finnish_igc = "\n".join(
        [
            "AXCT1234",
            "HOSITSite:Rayskala",
            "HFDTEDATE:150625,01",
            "B1000006044682N02406468EA0012400130",
            "B1100006045100N02407000EA0162401635",
            "B1200006046000N02408000EA0015000155",
        ]
    )
    rec = parse_igc_header_and_stats(finnish_igc, filename="sample.igc")
    assert rec is not None
    assert rec["date"] == "2025-06-15"
    assert rec["site"] == "Rayskala"
    assert rec["takeoff_alt_m"] == 124
    assert rec["max_alt_m"] == 1624
    assert rec["max_gain_m"] == 1500
    assert rec["duration_min"] == 120.0
    assert 60.7 < rec["takeoff_lat"] < 60.8
    assert 24.1 < rec["takeoff_lon"] < 24.2

    schoeckl_igc = "\n".join(
        [
            "HOSITSite:Schöckl",
            "HFDTE011021",
            "B0900004711900N01528000EA0144001450",
            "B0930004712000N01529000EA0180001810",
        ]
    )
    rec_at = parse_igc_header_and_stats(schoeckl_igc)
    assert rec_at is not None
    assert 47.1 < rec_at["takeoff_lat"] < 47.3


def test_append_bias_record_deduplicates(tmp_path: Path) -> None:
    p = tmp_path / "bias.parquet"
    r1 = {
        "origin_time_utc": "2026-06-15T00:00:00Z",
        "valid_time_utc": "2026-06-15T12:00:00Z",
        "obs_nominal_utc": "2026-06-15T12:00:00Z",
        "bias_t_c": 0.5,
    }
    r2 = dict(r1, bias_t_c=0.8)
    r3 = dict(r1, obs_nominal_utc="2026-06-16T12:00:00Z", valid_time_utc="2026-06-16T12:00:00Z")

    append_bias_record(p, r1)
    append_bias_record(p, r2)
    df = append_bias_record(p, r3)

    assert len(df) == 2
    assert df.loc[df["obs_nominal_utc"] == "2026-06-15T12:00:00Z", "bias_t_c"].iloc[0] == pytest.approx(0.8)
