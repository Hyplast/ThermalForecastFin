"""Streaming parser, climb-rate extractor, and spatial cataloger for IGC flight logs."""

from __future__ import annotations

import datetime as dt
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from thermal_forecast.config import DomainBox, core_box_bounds_epsg3067, latlon_to_epsg3067

_DATE_RE = re.compile(r"^HFDTE(?:DATE:)?(\d{2})(\d{2})(\d{2})")


def _parse_lat(field: str, hemi: str) -> float | None:
    if len(field) != 7 or not field.isdigit():
        return None
    val = int(field[:2]) + (int(field[2:]) / 1000.0) / 60.0
    return -val if hemi == "S" else val


def _parse_lon(field: str, hemi: str) -> float | None:
    if len(field) != 8 or not field.isdigit():
        return None
    val = int(field[:3]) + (int(field[3:]) / 1000.0) / 60.0
    return -val if hemi == "W" else val


def _compute_climb_stats(samples: list[tuple[int, int]]) -> tuple[float, float]:
    """Compute P90 and max positive 30 s vertical climb rate (m/s) from (sec, alt_m) samples."""
    if len(samples) < 2:
        return (float("nan"), float("nan"))
    rates: list[float] = []
    j = 0
    for i in range(1, len(samples)):
        t_cur, z_cur = samples[i]
        while j < i and (t_cur - samples[j][0]) > 60:
            j += 1
        if j < i:
            dt_s = t_cur - samples[j][0]
            if 20 <= dt_s <= 60:
                dz = z_cur - samples[j][1]
                rate = dz / dt_s
                if 0.0 < rate <= 12.0:
                    rates.append(rate)
    if not rates:
        return (float("nan"), float("nan"))
    arr = np.asarray(rates, dtype=float)
    return (float(np.percentile(arr, 90)), float(np.max(arr)))


def parse_igc_header_and_stats(
    text: str,
    filename: str = "",
    bbox_3067: tuple[float, float, float, float] | None = None,
) -> dict[str, Any] | None:
    """Parse date, site, takeoff position, altitude gain, duration, and 30 s climb stats.

    If bbox_3067=(xmin, ymin, xmax, ymax) is given, flights taking off outside the box
    are rejected immediately on the first valid B record for fast archive indexing.
    """
    flight_date: dt.date | None = None
    site_name = ""
    start_lat: float | None = None
    start_lon: float | None = None
    epsg_x: float | None = None
    epsg_y: float | None = None
    first_sec: int | None = None
    last_sec: int | None = None
    day_offset = 0
    takeoff_alt: int | None = None
    max_alt: int | None = None
    samples: list[tuple[int, int]] = []
    last_sample_sec = -999

    for raw_line in text.splitlines():
        if not raw_line:
            continue
        c0 = raw_line[0]
        if c0 == "H":
            line = raw_line.strip()
            if flight_date is None and line.startswith("HFDTE"):
                m = _DATE_RE.match(line)
                if m:
                    day, month, yy = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    year = 2000 + yy if yy < 80 else 1900 + yy
                    try:
                        flight_date = dt.date(year, month, day)
                    except ValueError:
                        pass
            elif not site_name and line.startswith("HOSIT"):
                site_name = line.split(":", 1)[-1].strip() if ":" in line else line[5:].strip()
        elif c0 == "B" and len(raw_line) >= 35:
            hhmmss = raw_line[1:7]
            if not hhmmss.isdigit():
                continue
            raw_sec = int(hhmmss[:2]) * 3600 + int(hhmmss[2:4]) * 60 + int(hhmmss[4:6])
            try:
                baro_alt = int(raw_line[25:30])
                gps_alt = int(raw_line[30:35])
            except ValueError:
                continue
            alt = baro_alt if baro_alt > 0 else gps_alt

            if start_lat is None:
                lat = _parse_lat(raw_line[7:14], raw_line[14])
                lon = _parse_lon(raw_line[15:23], raw_line[23])
                if lat is None or lon is None:
                    continue
                if bbox_3067 is not None:
                    tx, ty = latlon_to_epsg3067(lat, lon)
                    xmin, ymin, xmax, ymax = bbox_3067
                    if not (xmin <= tx <= xmax and ymin <= ty <= ymax):
                        return None
                    epsg_x, epsg_y = tx, ty
                start_lat = lat
                start_lon = lon
                first_sec = raw_sec
                last_sec = raw_sec
                takeoff_alt = alt
                max_alt = alt
                samples.append((raw_sec, alt))
                last_sample_sec = raw_sec
            else:
                sec = raw_sec + day_offset
                if last_sec is not None and sec < last_sec - 43200:
                    day_offset += 86400
                    sec += 86400
                last_sec = sec
                if max_alt is None or alt > max_alt:
                    max_alt = alt
                if (sec - last_sample_sec) >= 10:
                    samples.append((sec, alt))
                    last_sample_sec = sec

    if start_lat is None or start_lon is None:
        return None

    duration_min = None
    start_utc = None
    if first_sec is not None and last_sec is not None:
        duration_min = round((last_sec - first_sec) / 60.0, 1)
    if flight_date is not None and first_sec is not None:
        start_utc = dt.datetime.combine(flight_date, dt.time(0, 0), tzinfo=dt.timezone.utc) + dt.timedelta(
            seconds=first_sec
        )

    climb_p90_ms, max_climb_ms = _compute_climb_stats(samples)
    max_gain_m = (max_alt - takeoff_alt) if (max_alt is not None and takeoff_alt is not None) else None

    out: dict[str, Any] = {
        "filename": filename,
        "date": flight_date.isoformat() if flight_date else None,
        "start_utc": start_utc.isoformat() if start_utc else None,
        "site": site_name,
        "takeoff_lat": start_lat,
        "takeoff_lon": start_lon,
        "takeoff_alt_m": takeoff_alt,
        "max_alt_m": max_alt,
        "max_gain_m": max_gain_m,
        "duration_min": duration_min,
        "climb_p90_ms": round(climb_p90_ms, 2) if np.isfinite(climb_p90_ms) else float("nan"),
        "max_climb_ms": round(max_climb_ms, 2) if np.isfinite(max_climb_ms) else float("nan"),
    }
    if epsg_x is not None and epsg_y is not None:
        out["epsg3067_x"] = round(epsg_x, 1)
        out["epsg3067_y"] = round(epsg_y, 1)
    return out


def scan_igc_zips(
    zip_paths: list[Path],
    box: DomainBox,
    max_files_per_zip: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Stream IGC entries from zip archives and retain flights taking off inside box.

    Returns (dataframe, total_files_scanned).
    """
    bbox_3067 = core_box_bounds_epsg3067(box)
    rows: list[dict[str, Any]] = []
    scanned = 0

    for zpath in zip_paths:
        if not zpath.exists():
            continue
        with zipfile.ZipFile(zpath, "r") as zf:
            igc_names = [n for n in zf.namelist() if n.lower().endswith(".igc")]
            if max_files_per_zip is not None:
                igc_names = igc_names[:max_files_per_zip]
            for name in igc_names:
                scanned += 1
                try:
                    raw = zf.read(name).decode("utf-8", errors="replace")
                except Exception:
                    continue
                rec = parse_igc_header_and_stats(raw, filename=name, bbox_3067=bbox_3067)
                if rec is None:
                    continue
                rec["archive"] = zpath.name
                rows.append(rec)

    return pd.DataFrame(rows), scanned


def build_igc_catalog(
    zip_paths: list[Path],
    box: DomainBox,
    out_parquet: Path,
    max_files_per_zip: int | None = None,
) -> dict[str, Any]:
    """Index all IGC zips into a Parquet catalog and return summary stats."""
    df, scanned = scan_igc_zips(zip_paths, box, max_files_per_zip=max_files_per_zip)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)

    summary: dict[str, Any] = {
        "total_scanned": scanned,
        "in_box_count": int(len(df)),
        "out_parquet": str(out_parquet),
    }
    if not df.empty:
        valid_dates = df["date"].dropna()
        if not valid_dates.empty:
            summary["date_min"] = str(valid_dates.min())
            summary["date_max"] = str(valid_dates.max())
        summary["top_sites"] = (
            df["site"].replace("", "(unnamed)").value_counts().head(8).to_dict()
        )
        summary["median_max_alt_m"] = float(df["max_alt_m"].dropna().median())
        summary["p90_max_alt_m"] = float(df["max_alt_m"].dropna().quantile(0.9))
        climbs = df["climb_p90_ms"].dropna()
        if not climbs.empty:
            summary["median_climb_p90_ms"] = float(climbs.median())
            summary["p90_climb_p90_ms"] = float(climbs.quantile(0.9))
    return summary
