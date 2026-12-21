"""Parquet bias logger for lead-time-tracked Obs vs. MEPS verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

DEDUP_KEYS = ["origin_time_utc", "valid_time_utc", "obs_nominal_utc"]


def append_bias_record(parquet_path: Path, record: dict[str, Any]) -> pd.DataFrame:
    """Append a verification record to Parquet, deduplicating on origin/valid/nominal keys."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([record])

    if parquet_path.exists():
        existing_df = pd.read_parquet(parquet_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    present_keys = [k for k in DEDUP_KEYS if k in combined.columns]
    if present_keys:
        combined = combined.drop_duplicates(subset=present_keys, keep="last").reset_index(drop=True)

    combined.to_parquet(parquet_path, index=False)
    return combined
