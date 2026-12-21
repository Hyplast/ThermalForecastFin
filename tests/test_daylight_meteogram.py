"""Unit tests for v0.4 daylight forecast date logic, site summaries, and meteograms."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np

from thermal_forecast.config import load_config
from thermal_forecast.ingest.meps import select_daylight_forecast_date
from thermal_forecast.viz.thermal_map import build_thermal_map_html, summarize_site_daylight


def test_select_daylight_forecast_date() -> None:
    morning = dt.datetime(2026, 6, 15, 7, 30, tzinfo=dt.timezone.utc)
    afternoon = dt.datetime(2026, 6, 15, 15, 0, tzinfo=dt.timezone.utc)

    assert select_daylight_forecast_date(now_utc=morning) == dt.date(2026, 6, 15)
    assert select_daylight_forecast_date(now_utc=afternoon) == dt.date(2026, 6, 16)
    assert select_daylight_forecast_date(now_utc=afternoon, explicit_date="2026-06-20") == dt.date(2026, 6, 20)


def test_summarize_site_daylight_windows() -> None:
    labels = ["09:00", "11:00", "13:00", "15:00", "17:00"]
    frames = [
        {"w_star_ms": 0.1, "zi_m": 200, "lcl_m": 600, "wind_speed_ms": 2.0, "wind_gust_ms": 3.5, "score": 90, "status": "GO"},
        {"w_star_ms": 1.2, "zi_m": 1200, "lcl_m": 1300, "wind_speed_ms": 3.0, "wind_gust_ms": 5.0, "score": 88, "status": "GO"},
        {"w_star_ms": 2.1, "zi_m": 1800, "lcl_m": 1900, "wind_speed_ms": 3.5, "wind_gust_ms": 6.0, "score": 85, "status": "GO"},
        {"w_star_ms": 1.4, "zi_m": 1500, "lcl_m": 1700, "wind_speed_ms": 4.0, "wind_gust_ms": 7.0, "score": 78, "status": "GO"},
        {"w_star_ms": 0.2, "zi_m": 400, "lcl_m": 1200, "wind_speed_ms": 8.0, "wind_gust_ms": 14.0, "score": 20, "status": "NO-GO"},
    ]
    s = summarize_site_daylight(frames, labels)
    assert s["flyable_window"] == "11:00–15:00"
    assert s["peak_w_star_ms"] == 2.1
    assert s["best_status"] == "GO"

    winch_only = [dict(f, w_star_ms=0.0) for f in frames]
    assert summarize_site_daylight(winch_only, labels)["flyable_window"] == "Winch only (no thermals)"

    nogo = [dict(f, status="NO-GO") for f in frames]
    assert summarize_site_daylight(nogo, labels)["flyable_window"] == "No window"


def test_build_thermal_map_html_includes_site_series_and_meteogram(tmp_path: Path) -> None:
    ny, nx = 11, 11
    x_m = np.linspace(210_000.0, 410_000.0, nx)
    y_m = np.linspace(6_660_000.0, 6_860_000.0, ny)
    xx, yy = np.meshgrid(x_m, y_m)
    lat = 60.0 + (yy - y_m.min()) / (y_m.max() - y_m.min()) * 1.9
    lon = 21.5 + (xx - x_m.min()) / (x_m.max() - x_m.min()) * 3.9

    valid_times = [
        dt.datetime(2026, 6, 15, h, 0, tzinfo=dt.timezone.utc)
        for h in range(6, 19, 2)
    ]
    steps = []
    for h in range(6, 19, 2):
        w = max(0.0, 2.2 - abs(h - 12) * 0.45)
        steps.append(
            {
                "t2m_c": np.full((ny, nx), 20.0),
                "td2m_c": np.full((ny, nx), 10.0),
                "u10_ms": np.full((ny, nx), 3.0),
                "v10_ms": np.full((ny, nx), 1.5),
                "wind_speed_ms": np.full((ny, nx), 3.35),
                "wind_gust_ms": np.full((ny, nx), 5.5),
                "tcc_pct": np.full((ny, nx), 25.0),
                "sw_wm2": np.full((ny, nx), 600.0),
                "lcl_m_agl": np.full((ny, nx), 1250.0),
                "zi_m_agl": np.full((ny, nx), 600.0 + w * 500.0),
                "w_star_ms": np.full((ny, nx), w),
                "pg_climb_ms": np.full((ny, nx), max(0.0, 0.45 * w - 1.05)),
                "convergence_1e4": np.zeros((ny, nx)),
            }
        )

    fields_2d = {
        "valid_times": valid_times,
        "x_m": x_m,
        "y_m": y_m,
        "lat": lat,
        "lon": lon,
        "bounds": [[60.0, 21.5], [61.9, 25.4]],
        "y_ascending": True,
        "effective_bowen_ratio": 0.7,
        "snow_cm": 0.0,
        "steps": steps,
    }
    cfg = load_config()
    out_html = tmp_path / "map.html"
    build_thermal_map_html(
        fields_2d=fields_2d,
        sites=cfg.sites,
        radiosonde_cfg=cfg.radiosonde,
        output_html=out_html,
        origin_time=dt.datetime(2026, 6, 15, 3, 0, tzinfo=dt.timezone.utc),
    )
    text = out_html.read_text(encoding="utf-8")
    assert "meteogram-drawer" in text
    assert "openMeteogram" in text
    m = re.search(r"const DATA = (\{.*\});", text)
    assert m is not None
    data = json.loads(m.group(1))
    assert len(data["frames"]) == 7
    assert "EFRY" in data["site_series"]
    assert len(data["site_series"]["EFRY"]["times_local"]) == 7
    assert data["site_series"]["EFRY"]["summary"]["flyable_window"] != "No window"
