"""Unit tests for v0.3/v0.4 ML features, CQR LightGBM LOYO, and 2D batch map inference."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from thermal_forecast.ml.dataset import FEATURE_COLS, extract_ml_features
from thermal_forecast.ml.quantile_model import (
    predict_quantiles,
    predict_quantiles_batch,
    train_quantile_models,
)
from thermal_forecast.physics.grid2d import attach_ml_2d_fields
from thermal_forecast.physics.thermo import compute_profile_diagnostics


def test_extract_ml_features_complete() -> None:
    p = np.array([1010, 980, 950, 900, 850, 800, 700, 600, 500], dtype=float)
    z = np.array([104, 360, 620, 1080, 1550, 2050, 3100, 4300, 5700], dtype=float)
    t = np.array([22.0, 19.5, 17.0, 12.6, 8.2, 4.5, -2.5, -10.0, -19.0], dtype=float)
    td = np.array([10.0, 9.5, 9.0, 7.5, 4.5, 0.5, -8.5, -18.0, -30.0], dtype=float)
    u = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0, 11.0, 14.0], dtype=float)
    v = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0, 3.0], dtype=float)
    prof = {"p_hpa": p, "z_m": z, "t_c": t, "td_c": td, "u_ms": u, "v_ms": v, "sfc_elev_m": 104.0}
    ts = dt.datetime(2025, 6, 15, 12, 0, tzinfo=dt.timezone.utc)
    diag = compute_profile_diagnostics({**prof, "valid_time": ts})
    feats = extract_ml_features(prof, diag, ts, aws_extra={"cloud_pct": 25.0, "wind_gust_ms": 6.0, "snow_depth_cm": 0.0})

    assert set(FEATURE_COLS).issubset(feats.keys())
    assert np.isfinite(feats["lapse_0_1500m_ckm"])
    assert np.isfinite(feats["lapse_1500_3000m_ckm"])
    assert np.isfinite(feats["dd_850hpa_c"])
    assert np.isfinite(feats["dd_700hpa_c"])


def test_train_cqr_batch_and_2d_attach(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rows = []
    for yr in (2023, 2024, 2025):
        for i in range(25):
            lcl = rng.uniform(700, 2200)
            dd = lcl / 125.0
            row = {c: float(rng.normal(0, 1)) for c in FEATURE_COLS}
            row["mllcl_m_agl"] = lcl
            row["sblcl_m_agl"] = lcl * 0.95
            row["ccl_m_agl"] = lcl * 1.05
            row["dewpoint_depression_c"] = dd
            row["sfc_t_c"] = 18.0 + rng.normal(0, 4)
            row["sfc_td_c"] = row["sfc_t_c"] - dd
            row["lapse_0_1500m_ckm"] = rng.uniform(6.0, 9.5)
            row["year"] = yr
            row["date"] = f"{yr}-06-{i + 1:02d}"
            row["igc_p90_max_alt_m"] = lcl + 104.0 - 150.0 + 40.0 * row["lapse_0_1500m_ckm"] + rng.normal(0, 100)
            row["igc_median_climb_p90_ms"] = max(0.5, 1.5 + 0.25 * row["lapse_0_1500m_ckm"] + rng.normal(0, 0.3))
            rows.append(row)

    ds_pq = tmp_path / "ds.parquet"
    pd.DataFrame(rows).to_parquet(ds_pq, index=False)

    model_path = tmp_path / "models" / "q.joblib"
    summary = train_quantile_models(ds_pq, model_path)
    assert model_path.exists()
    assert model_path.with_name("thermal_quantile_metrics.json").exists()
    assert summary["years"] == [2023, 2024, 2025]
    tm = summary["metrics"]["thermal_top_m"]
    assert "physics_baseline_mae" in tm
    assert "conformal_q" in tm
    assert "conformal_coverage_80pct" in tm

    sample_feats = {c: rows[0][c] for c in FEATURE_COLS}
    preds = predict_quantiles(model_path, sample_feats)
    assert preds is not None
    for k in ("thermal_top_m", "pg_climb_ms"):
        assert preds[k]["p10"] <= preds[k]["p50"] <= preds[k]["p90"]
        assert preds[k]["p10"] >= 0.0

    batch_df = pd.DataFrame([{c: r[c] for c in FEATURE_COLS} for r in rows[:10]])
    bpreds = predict_quantiles_batch(model_path, batch_df)
    assert bpreds is not None
    assert bpreds["thermal_top_m"]["p50"].shape == (10,)
    assert np.all(bpreds["thermal_top_m"]["p10"] <= bpreds["thermal_top_m"]["p50"])
    assert np.all(bpreds["thermal_top_m"]["p50"] <= bpreds["thermal_top_m"]["p90"])

    ny, nx = 5, 5
    fields_2d = {
        "valid_times": [dt.datetime(2025, 6, 15, 12, 0, tzinfo=dt.timezone.utc)],
        "snow_cm": 0.0,
        "steps": [
            {
                "t2m_c": np.full((ny, nx), 20.0),
                "td2m_c": np.full((ny, nx), 10.0),
                "lcl_m_agl": np.full((ny, nx), 1250.0),
                "zi_m_agl": np.full((ny, nx), 1200.0),
                "wind_speed_ms": np.full((ny, nx), 3.0),
                "wind_gust_ms": np.full((ny, nx), 5.5),
                "tcc_pct": np.full((ny, nx), 20.0),
                "water_frac_2d": np.zeros((ny, nx)),
                "elev_m": np.full((ny, nx), 100.0),
            }
        ],
    }
    attach_ml_2d_fields(fields_2d, model_path)
    assert fields_2d["has_ml_2d"] is True
    assert fields_2d["steps"][0]["ml_thermal_top_m"].shape == (ny, nx)
    assert fields_2d["steps"][0]["ml_pg_climb_ms"].shape == (ny, nx)
