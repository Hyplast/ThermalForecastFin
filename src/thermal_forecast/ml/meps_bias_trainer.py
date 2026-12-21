"""Train a MEPS lead-time residual bias model to close the radiosonde->MEPS train/serve gap."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

BIAS_FEATURES: list[str] = [
    "lead_time_h",
    "meps_sfc_t_c",
    "meps_sfc_td_c",
    "meps_total_cloud_pct",
    "meps_sfc_wind_ms",
    "meps_radiation_global_wm2",
]
BIAS_TARGETS: list[str] = ["bias_t_c", "bias_td_c", "bias_mllcl_m"]


def train_meps_leadtime_bias_model(
    jokioinen_bias_pq: Path,
    out_path: Path,
    min_days: int = 20,
) -> dict[str, Any]:
    """Train LightGBM MEPS residual models from non-leaky Jokioinen sounding logs.

    Returns status='collecting_data' cleanly until at least min_days non-leaky rows exist.
    """
    if not jokioinen_bias_pq.exists():
        return {"status": "collecting_data", "n_non_leaky": 0, "min_days_required": min_days}

    df = pd.read_parquet(jokioinen_bias_pq)
    if df.empty or "is_leakage" not in df.columns:
        return {"status": "collecting_data", "n_non_leaky": 0, "min_days_required": min_days}

    clean = df[df["is_leakage"] == False].copy()  # noqa: E712
    n = len(clean)
    if n < min_days:
        return {"status": "collecting_data", "n_non_leaky": int(n), "min_days_required": min_days}

    if "valid_time_utc" in clean.columns:
        clean = clean.sort_values("valid_time_utc").reset_index(drop=True)

    feat_cols = [c for c in BIAS_FEATURES if c in clean.columns]
    models: dict[str, LGBMRegressor] = {}
    metrics: dict[str, dict[str, float]] = {}

    split = max(1, int(len(clean) * 0.75))
    for target in BIAS_TARGETS:
        if target not in clean.columns:
            continue
        sub = clean.dropna(subset=[target]).reset_index(drop=True)
        if len(sub) < min_days:
            continue
        X = sub[feat_cols].astype(float)
        y = sub[target].astype(float).to_numpy()
        s_idx = max(1, min(len(sub) - 1, split))

        m_cv = LGBMRegressor(
            n_estimators=60,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=8,
            min_child_samples=5,
            random_state=42,
            verbose=-1,
        )
        m_cv.fit(X.iloc[:s_idx], y[:s_idx])
        pred = m_cv.predict(X.iloc[s_idx:])
        err = pred - y[s_idx:]
        base_mae = float(np.mean(np.abs(y[s_idx:])))
        mae = float(np.mean(np.abs(err)))
        rmse = float(math.sqrt(float(np.mean(err**2))))
        metrics[target] = {
            "n_samples": int(len(sub)),
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "raw_bias_mae": round(base_mae, 3),
            "mae_gain": round(base_mae - mae, 3),
        }

        m_full = LGBMRegressor(
            n_estimators=60,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=8,
            min_child_samples=5,
            random_state=42,
            verbose=-1,
        )
        m_full.fit(X, y)
        models[target] = m_full

    bundle = {
        "models": models,
        "feature_cols": feat_cols,
        "metrics": metrics,
        "n_non_leaky": int(n),
        "trained_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    out_path.with_name("meps_bias_metrics.json").write_text(
        json.dumps({"trained_at_utc": bundle["trained_at_utc"], "n_non_leaky": int(n), "metrics": metrics}, indent=2),
        encoding="utf-8",
    )
    return {"status": "trained", "n_non_leaky": int(n), "metrics": metrics, "model_path": str(out_path)}
