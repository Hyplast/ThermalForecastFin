"""Unit tests for MET Norway ensemble confidence and AWS surface residual bias correction."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thermal_forecast.config import load_config
from thermal_forecast.ingest.ensemble import classify_confidence
from thermal_forecast.ml.surface_bias import (
    apply_surface_bias_to_fields,
    fit_surface_bias_offsets,
)
from thermal_forecast.viz.thermal_map import build_thermal_map_html


def test_classify_confidence_thresholds() -> None:
    assert classify_confidence(150.0, 10.0, 1.2) == "HIGH"
    assert classify_confidence(400.0, 25.0, 2.5) == "MEDIUM"
    assert classify_confidence(700.0, 20.0, 1.5) == "LOW"
    assert classify_confidence(200.0, 40.0, 1.5) == "LOW"


def test_fit_and_apply_surface_bias_offsets(tmp_path: Path) -> None:
    pq = tmp_path / "aws_bias.parquet"
    rows = [
        {
            "valid_time_utc": "2026-12-21T12:00:00Z",
            "bias_t_c": -0.2,
            "bias_td_c": -0.4,
            "bias_wind_ms": 0.0,
            "bias_gust_ms": 2.0,
        }
        for _ in range(60)
    ]
    pd.DataFrame(rows).to_parquet(pq, index=False)

    offsets = fit_surface_bias_offsets(pq, shrinkage_n=20.0)
    assert offsets["n_obs"] == 60
    assert offsets["gust_bias_ms"] == pytest.approx(1.5, abs=0.01)  # 2.0 * 60/80
    assert offsets["t2m_bias_c"] == pytest.approx(-0.15, abs=0.01)

    fields_2d = {
        "steps": [
            {
                "t2m_c": np.full((3, 3), 10.0),
                "td2m_c": np.full((3, 3), 5.0),
                "wind_speed_ms": np.full((3, 3), 4.0),
                "wind_gust_ms": np.full((3, 3), 9.0),
                "lcl_m_agl": np.full((3, 3), 625.0),
            }
        ]
    }
    apply_surface_bias_to_fields(fields_2d, offsets)
    step0 = fields_2d["steps"][0]
    assert float(step0["wind_gust_ms"][0, 0]) == pytest.approx(7.5, abs=0.01)
    assert float(step0["t2m_c"][0, 0]) == pytest.approx(10.15, abs=0.01)
    assert float(step0["lcl_m_agl"][0, 0]) == pytest.approx(125.0 * (10.15 - 5.3), abs=0.5)


def test_thermal_map_embeds_ensemble_and_bias(tmp_path: Path) -> None:
    ny, nx = 5, 5
    x_m = np.linspace(210_000.0, 410_000.0, nx)
    y_m = np.linspace(6_660_000.0, 6_860_000.0, ny)
    xx, yy = np.meshgrid(x_m, y_m)
    lat = 60.0 + (yy - y_m.min()) / (y_m.max() - y_m.min()) * 1.9
    lon = 21.5 + (xx - x_m.min()) / (x_m.max() - x_m.min()) * 3.9
    vt = dt.datetime(2026, 6, 15, 12, 0, tzinfo=dt.timezone.utc)
    fields_2d = {
        "valid_times": [vt],
        "x_m": x_m,
        "y_m": y_m,
        "lat": lat,
        "lon": lon,
        "bounds": [[60.0, 21.5], [61.9, 25.4]],
        "y_ascending": True,
        "effective_bowen_ratio": 0.74,
        "snow_cm": 0.0,
        "surface_bias_applied": {"n_obs": 60, "t2m_bias_c": -0.15, "gust_bias_ms": 1.5},
        "steps": [
            {
                "t2m_c": np.full((ny, nx), 20.0),
                "td2m_c": np.full((ny, nx), 10.0),
                "u10_ms": np.full((ny, nx), 2.0),
                "v10_ms": np.full((ny, nx), 1.0),
                "wind_speed_ms": np.full((ny, nx), 2.2),
                "wind_gust_ms": np.full((ny, nx), 4.5),
                "tcc_pct": np.full((ny, nx), 20.0),
                "sw_wm2": np.full((ny, nx), 600.0),
                "lcl_m_agl": np.full((ny, nx), 1250.0),
                "zi_m_agl": np.full((ny, nx), 1500.0),
                "w_star_ms": np.full((ny, nx), 1.8),
                "pg_climb_ms": np.full((ny, nx), 0.2),
                "convergence_1e4": np.zeros((ny, nx)),
            }
        ],
    }
    ens = {
        "source_file": "meps_test.nc",
        "n_members": 30,
        "frames": [
            {
                "valid_utc": "2026-06-15T12:00:00Z",
                "confidence": "HIGH",
                "lcl_spread_m": 180.0,
                "wind_spread_ms": 1.4,
                "tcc_std_pct": 12.0,
            }
        ],
    }
    out_html = tmp_path / "map.html"
    cfg = load_config()
    build_thermal_map_html(
        fields_2d=fields_2d,
        sites=cfg.sites,
        radiosonde_cfg=cfg.radiosonde,
        output_html=out_html,
        ensemble_spread=ens,
    )
    text = out_html.read_text(encoding="utf-8")
    data = json.loads(re.search(r"const DATA = (\{.*\});", text).group(1))
    assert data["ensemble"]["n_members"] == 30
    assert data["ensemble"]["frames"][0]["confidence"] == "HIGH"
    assert data["surface_bias"]["gust_bias_ms"] == pytest.approx(1.5)
