"""Unit tests for v0.6 live AWS soil scaling, radar, airspace, click probe, and MEPS bias trainer."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thermal_forecast.config import REPO_ROOT, load_config
from thermal_forecast.ingest.aws import soil_bowen_multiplier
from thermal_forecast.ml.meps_bias_trainer import train_meps_leadtime_bias_model
from thermal_forecast.viz.thermal_map import build_thermal_map_html


def test_soil_bowen_multiplier() -> None:
    assert soil_bowen_multiplier(None) == pytest.approx(1.0)
    assert soil_bowen_multiplier(1.5) == pytest.approx(1.15)
    assert soil_bowen_multiplier(12.0) == pytest.approx(1.00)
    assert soil_bowen_multiplier(30.0) == pytest.approx(0.80)
    assert soil_bowen_multiplier(60.0) == pytest.approx(0.65)


def test_airspace_geojson_and_map_features(tmp_path: Path) -> None:
    asp_path = REPO_ROOT / "configs" / "airspace_finland.geojson"
    asp = json.loads(asp_path.read_text(encoding="utf-8"))
    assert asp["type"] == "FeatureCollection"
    types = {f["properties"]["type"] for f in asp["features"]}
    assert {"CTR", "TMA", "GLIDING"}.issubset(types)

    ny, nx = 5, 5
    fields_2d = {
        "valid_times": [dt.datetime(2026, 6, 15, 12, 0, tzinfo=dt.timezone.utc)],
        "x_m": np.linspace(210_000.0, 410_000.0, nx),
        "y_m": np.linspace(6_660_000.0, 6_860_000.0, ny),
        "lat": np.broadcast_to(np.linspace(60.0, 61.9, ny)[:, None], (ny, nx)).copy(),
        "lon": np.broadcast_to(np.linspace(21.5, 25.4, nx)[None, :], (ny, nx)).copy(),
        "bounds": [[60.0, 21.5], [61.9, 25.4]],
        "y_ascending": True,
        "effective_bowen_ratio": 0.85,
        "snow_cm": 0.0,
        "rain_7d_mm": 3.0,
        "soil_bowen_mult": 1.15,
        "steps": [
            {
                "t2m_c": np.full((ny, nx), 21.0),
                "td2m_c": np.full((ny, nx), 9.0),
                "u10_ms": np.full((ny, nx), 2.0),
                "v10_ms": np.full((ny, nx), 1.0),
                "wind_speed_ms": np.full((ny, nx), 2.2),
                "wind_gust_ms": np.full((ny, nx), 4.5),
                "tcc_pct": np.full((ny, nx), 25.0),
                "sw_wm2": np.full((ny, nx), 650.0),
                "lcl_m_agl": np.full((ny, nx), 1500.0),
                "zi_m_agl": np.full((ny, nx), 1500.0),
                "w_star_ms": np.full((ny, nx), 2.1),
                "pg_climb_ms": np.full((ny, nx), 0.3),
                "convergence_1e4": np.zeros((ny, nx)),
                "cu_sky_code": np.full((ny, nx), 2, dtype=np.int8),
            }
        ],
    }
    out_html = tmp_path / "map.html"
    build_thermal_map_html(
        fields_2d=fields_2d,
        sites=load_config().sites,
        radiosonde_cfg=load_config().radiosonde,
        output_html=out_html,
        airspace_geojson=asp_path,
    )
    html = out_html.read_text(encoding="utf-8")
    assert "suomi_rr_eureffin" in html
    assert "chk-radar" in html
    assert "chk-airspace" in html
    data = json.loads(re.search(r"const DATA = (\{.*\});", html).group(1))
    assert len(data["airspace"]["features"]) >= 6
    assert len(data["frames"][0]["probe"]["w"]) == 5


def test_train_meps_leadtime_bias_model(tmp_path: Path) -> None:
    pq = tmp_path / "jok.parquet"
    model_out = tmp_path / "models" / "meps_bias.joblib"

    # Too few rows -> clean collecting_data status
    pd.DataFrame([{"is_leakage": False, "bias_t_c": 0.2}] * 5).to_parquet(pq, index=False)
    res_wait = train_meps_leadtime_bias_model(pq, model_out, min_days=20)
    assert res_wait["status"] == "collecting_data"
    assert res_wait["n_non_leaky"] == 5

    # Enough synthetic non-leaky rows -> trains cleanly
    rng = np.random.default_rng(1)
    rows = []
    for i in range(30):
        lead = float(rng.choice([6, 12, 18, 24]))
        rows.append(
            {
                "valid_time_utc": f"2027-06-{i + 1:02d}T12:00:00Z",
                "is_leakage": False,
                "lead_time_h": lead,
                "meps_sfc_t_c": float(15 + rng.normal(0, 4)),
                "meps_sfc_td_c": float(8 + rng.normal(0, 3)),
                "meps_total_cloud_pct": float(rng.uniform(0, 100)),
                "meps_sfc_wind_ms": float(rng.uniform(1, 8)),
                "meps_radiation_global_wm2": float(rng.uniform(100, 700)),
                "bias_t_c": float(0.1 * lead / 12.0 + rng.normal(0, 0.2)),
                "bias_td_c": float(-0.3 + rng.normal(0, 0.2)),
                "bias_mllcl_m": float(50.0 + rng.normal(0, 40.0)),
            }
        )
    pd.DataFrame(rows).to_parquet(pq, index=False)
    res_ok = train_meps_leadtime_bias_model(pq, model_out, min_days=20)
    assert res_ok["status"] == "trained"
    assert model_out.exists()
    assert "bias_t_c" in res_ok["metrics"]
