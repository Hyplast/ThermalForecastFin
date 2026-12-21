"""Empirical-Bayes surface residual bias correction learned from aws_bias_log.parquet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def fit_surface_bias_offsets(
    aws_bias_parquet: Path,
    shrinkage_n: float = 20.0,
) -> dict[str, Any]:
    """Estimate shrunken MEPS-minus-AWS residual offsets from accumulated verification logs."""
    zero = {
        "n_obs": 0,
        "n_valid_times": 0,
        "t2m_bias_c": 0.0,
        "td2m_bias_c": 0.0,
        "wind_bias_ms": 0.0,
        "gust_bias_ms": 0.0,
    }
    if not aws_bias_parquet.exists():
        return zero

    df = pd.read_parquet(aws_bias_parquet)
    if df.empty:
        return zero

    def _shrunk(col: str, clip: float) -> float:
        if col not in df.columns:
            return 0.0
        s = df[col].dropna().astype(float)
        n = len(s)
        if n == 0:
            return 0.0
        raw = float(s.median())
        corr = raw * (n / (n + shrinkage_n))
        return float(np.clip(corr, -clip, clip))

    n_valid = int(df["valid_time_utc"].nunique()) if "valid_time_utc" in df.columns else 0
    return {
        "n_obs": int(len(df)),
        "n_valid_times": n_valid,
        "t2m_bias_c": round(_shrunk("bias_t_c", 3.0), 3),
        "td2m_bias_c": round(_shrunk("bias_td_c", 3.0), 3),
        "wind_bias_ms": round(_shrunk("bias_wind_ms", 3.0), 3),
        "gust_bias_ms": round(_shrunk("bias_gust_ms", 3.0), 3),
    }


def apply_surface_bias_to_fields(
    fields_2d: dict[str, Any],
    offsets: dict[str, Any],
) -> dict[str, Any]:
    """Subtract shrunken MEPS-AWS biases from 2D surface grids and recompute LCL."""
    t_b = float(offsets.get("t2m_bias_c", 0.0))
    td_b = float(offsets.get("td2m_bias_c", 0.0))
    g_b = float(offsets.get("gust_bias_ms", 0.0))

    if t_b == 0.0 and td_b == 0.0 and g_b == 0.0:
        fields_2d["surface_bias_applied"] = offsets
        return fields_2d

    for f in fields_2d.get("steps", []):
        if t_b != 0.0:
            f["t2m_c"] = f["t2m_c"] - t_b
        if td_b != 0.0:
            f["td2m_c"] = f["td2m_c"] - td_b
        if t_b != 0.0 or td_b != 0.0:
            f["lcl_m_agl"] = np.maximum(0.0, 125.0 * (f["t2m_c"] - f["td2m_c"]))
        if g_b != 0.0 and "wind_gust_ms" in f:
            f["wind_gust_ms"] = np.maximum(f["wind_speed_ms"], f["wind_gust_ms"] - g_b)

    fields_2d["surface_bias_applied"] = offsets
    return fields_2d
