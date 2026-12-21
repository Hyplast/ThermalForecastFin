"""SYKE CORINE Land Cover 2024 (EPSG:3067) ingestion and boreal Bowen ratio mapping."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from thermal_forecast.config import DomainBox, core_box_bounds_epsg3067

SYKE_WCS_URL = "https://paikkatiedot.ymparisto.fi/geoserver/inspire_lc/wcs"
CORINE_2024_COVERAGE = "inspire_lc__LC.LandCoverRaster.2024"

_EXACT_BOWEN: dict[int, float] = {
    1311: 1.65,  # Gravel / mineral extraction
    3111: 0.55,  # Broad-leaved forest on mineral soil
    3112: 0.35,  # Broad-leaved forest on peatland
    3113: 0.85,  # Broad-leaved forest on rocky soil
    3121: 0.85,  # Coniferous forest on mineral soil
    3122: 0.45,  # Coniferous forest on peatland
    3123: 1.15,  # Coniferous forest on rocky/esker soil
    3131: 0.70,  # Mixed forest on mineral soil
    3132: 0.40,  # Mixed forest on peatland
    3133: 0.95,  # Mixed forest on rocky soil
    3241: 1.00,  # Transitional woodland / clear-cut on mineral soil
    3242: 0.45,  # Transitional woodland on peatland
    3243: 1.15,  # Transitional woodland on rocky soil
    3246: 1.15,  # Sparse dry vegetation / esker
    4121: 0.25,  # Open peatbog
    4122: 0.55,  # Peat extraction site
    2111: 0.80,  # Arable land / fields
}

_PEAT_FOREST_CODES = (3112, 3122, 3132, 3242)
_DRY_ROCK_CLEARCUT_CODES = (3123, 3133, 3241, 3243, 3246)


def corine_code_to_bowen(codes: np.ndarray) -> np.ndarray:
    """Map 4-digit Finnish SYKE CORINE 2024 codes to summer boreal Bowen ratios (H/LE)."""
    c = np.asarray(codes, dtype=np.int32)
    b = np.full(c.shape, 0.70, dtype=np.float32)

    # Broad group defaults first
    b[(c >= 1000) & (c < 2000)] = 1.50
    b[(c >= 2000) & (c < 3000)] = 0.65
    b[(c >= 3200) & (c < 3300)] = 0.85
    b[(c >= 3300) & (c < 3400)] = 1.45
    b[(c >= 4000) & (c < 5000)] = 0.25
    b[(c >= 4110) & (c < 4120)] = 0.20
    b[(c >= 5110) & (c < 5130)] = 0.05
    b[(c >= 5230) & (c < 5240)] = 0.02

    # Specific Finnish class overrides
    for code, val in _EXACT_BOWEN.items():
        b[c == code] = val
    return b


def fetch_or_load_corine_bowen(
    box: DomainBox,
    static_dir: Path,
    sub_factor: int = 5,
    force: bool = False,
    timeout: int = 60,
) -> dict[str, np.ndarray]:
    """Download/cache SYKE CORINE 2024 in EPSG:3067 and aggregate onto the 2.5 km MEPS grid.

    Arrays are returned south-to-north (y ascending) matching FMI MEPS NetCDFs.
    """
    nx = int(round(box.width_km / 2.5)) + 1
    ny = int(round(box.height_km / 2.5)) + 1
    static_dir.mkdir(parents=True, exist_ok=True)
    cache_path = static_dir / f"corine2024_bowen_{int(box.width_km)}km_{ny}x{nx}.npz"

    if cache_path.exists() and not force:
        with np.load(cache_path) as data:
            return {k: data[k] for k in data.files}

    xmin, ymin, xmax, ymax = core_box_bounds_epsg3067(box)
    req_w = nx * sub_factor
    req_h = ny * sub_factor
    url = (
        f"{SYKE_WCS_URL}?service=WCS&version=2.0.1&request=GetCoverage"
        f"&coverageId={CORINE_2024_COVERAGE}"
        f"&subset=E({xmin:.0f},{xmax:.0f})&subset=N({ymin:.0f},{ymax:.0f})"
        f"&scalesize=i({req_w}),j({req_h})&format=image/tiff"
    )
    resp = requests.get(url, timeout=timeout)
    ctype = resp.headers.get("content-type", "").lower()
    if resp.status_code != 200 or "tiff" not in ctype or not resp.content:
        raise RuntimeError(f"SYKE CORINE WCS failed (HTTP {resp.status_code}, ct={ctype}): {resp.text[:250]}")

    raw_codes = np.asarray(Image.open(io.BytesIO(resp.content)), dtype=np.int32)
    if raw_codes.shape != (req_h, req_w):
        raise ValueError(f"Unexpected CORINE GeoTIFF shape {raw_codes.shape}, expected {(req_h, req_w)}")

    # GeoTIFF row 0 is north -> flip vertically to match ascending y_m (south-to-north).
    codes_sn = raw_codes[::-1, :]
    blocks = codes_sn.reshape(ny, sub_factor, nx, sub_factor)

    bowen_sub = corine_code_to_bowen(blocks)
    water_sub = ((blocks >= 5000) & (blocks < 6000)).astype(np.float32)
    peat_sub = (((blocks >= 4000) & (blocks < 5000)) | np.isin(blocks, _PEAT_FOREST_CODES)).astype(np.float32)
    dry_sub = (
        ((blocks >= 1000) & (blocks < 2000))
        | ((blocks >= 3300) & (blocks < 3400))
        | np.isin(blocks, _DRY_ROCK_CLEARCUT_CODES)
    ).astype(np.float32)

    out = {
        "bowen_2d": np.mean(bowen_sub, axis=(1, 3)).astype(np.float32),
        "water_frac_2d": np.mean(water_sub, axis=(1, 3)).astype(np.float32),
        "peat_frac_2d": np.mean(peat_sub, axis=(1, 3)).astype(np.float32),
        "dry_trigger_frac_2d": np.mean(dry_sub, axis=(1, 3)).astype(np.float32),
    }
    np.savez_compressed(cache_path, **out)
    return out
