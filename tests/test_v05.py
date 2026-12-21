"""Unit tests for v0.5 OD/shower risk, mobile UI, and flyability classifier."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thermal_forecast.config import load_config
from thermal_forecast.ml.dataset import FEATURE_COLS
from thermal_forecast.ml.quantile_model import predict_quantiles_batch, train_quantile_models
from thermal_forecast.physics.grid2d import (
    attach_ml_2d_fields,
    compute_cumulus_regime_2d,
    compute_od_risk_2d,
    render_layer_png_b64,
)
from thermal_forecast.viz.thermal_map import build_thermal_map_html


def test_compute_od_risk_2d() -> None:
    dry = compute_od_risk_2d(np.array([20.0]), np.array([0.0]), np.array([2000.0]))
    storm = compute_od_risk_2d(np.array([900.0]), np.array([2.0]), np.array([900.0]))
    assert float(dry[0]) < 5.0
    assert float(storm[0]) >= 95.0


def test_flyability_classifier_loyo_and_2d_attach(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    rows = []
    for yr in (2023, 2024, 2025):
        for i in range(16):
            flyable = 1 if i < 8 else 0
            row = {c: float(rng.normal(0, 0.5)) for c in FEATURE_COLS}
            row["cloud_pct"] = 20.0 if flyable else 95.0
            row["wind_gust_ms"] = 5.0 if flyable else 13.0
            row["dewpoint_depression_c"] = 10.0 if flyable else 1.5
            row["mllcl_m_agl"] = 1400.0 if flyable else 200.0
            row["year"] = yr
            row["date"] = f"{yr}-06-{i + 1:02d}"
            row["flights"] = 12 if flyable else 0
            row["is_flyable"] = flyable
            row["igc_p90_max_alt_m"] = (1500.0 + rng.normal(0, 80)) if flyable else np.nan
            row["igc_median_climb_p90_ms"] = (2.6 + rng.normal(0, 0.2)) if flyable else np.nan
            rows.append(row)

    ds_pq = tmp_path / "ds.parquet"
    pd.DataFrame(rows).to_parquet(ds_pq, index=False)
    model_path = tmp_path / "models" / "m.joblib"
    summary = train_quantile_models(ds_pq, model_path)
    assert "flyability" in summary["metrics"]
    assert summary["metrics"]["flyability"]["roc_auc"] > 0.85

    batch_df = pd.DataFrame([{c: r[c] for c in FEATURE_COLS} for r in rows[:4]])
    preds = predict_quantiles_batch(model_path, batch_df)
    assert preds is not None and "flyability_prob" in preds
    assert preds["flyability_prob"]["p50"].shape == (4,)

    ny, nx = 4, 4
    fields_2d = {
        "valid_times": [dt.datetime(2025, 6, 15, 12, 0, tzinfo=dt.timezone.utc)],
        "x_m": np.linspace(210_000.0, 410_000.0, nx),
        "y_m": np.linspace(6_660_000.0, 6_860_000.0, ny),
        "lat": np.broadcast_to(np.linspace(60.0, 61.9, ny)[:, None], (ny, nx)).copy(),
        "lon": np.broadcast_to(np.linspace(21.5, 25.4, nx)[None, :], (ny, nx)).copy(),
        "bounds": [[60.0, 21.5], [61.9, 25.4]],
        "y_ascending": True,
        "snow_cm": 0.0,
        "steps": [
            {
                "t2m_c": np.full((ny, nx), 20.0),
                "td2m_c": np.full((ny, nx), 10.0),
                "u10_ms": np.full((ny, nx), 2.0),
                "v10_ms": np.full((ny, nx), 1.0),
                "wind_speed_ms": np.full((ny, nx), 2.2),
                "wind_gust_ms": np.full((ny, nx), 5.0),
                "tcc_pct": np.full((ny, nx), 20.0),
                "sw_wm2": np.full((ny, nx), 600.0),
                "lcl_m_agl": np.full((ny, nx), 1250.0),
                "zi_m_agl": np.full((ny, nx), 1400.0),
                "w_star_ms": np.full((ny, nx), 1.8),
                "pg_climb_ms": np.full((ny, nx), 0.2),
                "convergence_1e4": np.zeros((ny, nx)),
                "water_frac_2d": np.zeros((ny, nx)),
                "elev_m": np.full((ny, nx), 100.0),
            }
        ],
    }
    attach_ml_2d_fields(fields_2d, model_path)
    assert fields_2d["has_ml_flyability"] is True

    out_html = tmp_path / "map.html"
    build_thermal_map_html(fields_2d, load_config().sites, load_config().radiosonde, out_html)
    html = out_html.read_text(encoding="utf-8")
    assert "@media (max-width: 768px)" in html
    assert "mobile-menu-btn" in html
    data = json.loads(re.search(r"const DATA = (\{.*\});", html).group(1))
    keys = {l["key"] for l in data["layers"]}
    assert "od_risk" in keys
    assert "ml_flyability" in keys


def test_chunked_dataset_backfill_checkpointing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import thermal_forecast.ml.dataset as ds_mod

    igc_rows = []
    for yr in (2022, 2023):
        for day in range(1, 5):
            for f in range(6):
                igc_rows.append(
                    {
                        "filename": f"{yr}_{day}_{f}.igc",
                        "date": f"{yr}-06-{day:02d}",
                        "max_alt_m": 1500.0,
                        "climb_p90_ms": 2.5,
                    }
                )
    igc_pq = tmp_path / "igc.parquet"
    pd.DataFrame(igc_rows).to_parquet(igc_pq, index=False)

    monkeypatch.setattr(ds_mod, "_wait_for_fmi_quota", lambda min_remaining=200: None)
    monkeypatch.setattr(
        ds_mod,
        "fetch_historical_day_features",
        lambda d: {**{c: 1.0 for c in FEATURE_COLS}, "date": d, "sounding_nominal_utc": f"{d}T12:00:00Z"},
    )
    out_pq = tmp_path / "hist.parquet"
    df = ds_mod.build_historical_soaring_dataset(
        igc_pq, out_pq, min_flights_per_day=5, max_days=10, non_flying_days=0, batch_limit=0, chunk_size=3, workers=1
    )
    assert out_pq.exists()
    assert len(df) == 8
    assert set(df["is_flyable"].unique()) == {1}


def test_compute_cumulus_regime_2d_and_render() -> None:
    w_star = np.array([0.1, 1.5, 2.0, 1.5, 2.5])
    zi_raw = np.array([200.0, 1200.0, 1800.0, 1800.0, 2200.0])
    lcl = np.array([1000.0, 1800.0, 1600.0, 1600.0, 1500.0])
    lcc = np.array([10.0, 5.0, 35.0, 85.0, 60.0])
    mcc = np.array([0.0, 0.0, 10.0, 30.0, 20.0])
    tcc = np.array([20.0, 5.0, 40.0, 90.0, 70.0])
    od = np.array([0.0, 0.0, 10.0, 10.0, 60.0])
    dd850 = np.array([5.0, 8.0, 6.0, 1.0, 3.0])

    codes = compute_cumulus_regime_2d(w_star, zi_raw, lcl, lcc, mcc, tcc, od, dd850)
    assert codes.tolist() == [0, 1, 2, 3, 4]

    uri = render_layer_png_b64(codes.reshape(1, 5), "cu_sky_discrete", 0.0, 4.0)
    assert uri.startswith("data:image/png;base64,")
