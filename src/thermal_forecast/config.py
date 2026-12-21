"""Configuration loading and EPSG:3067 coordinate helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pyproj import Transformer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "sites.yaml"


@dataclass(frozen=True)
class DomainBox:
    center_lat: float
    center_lon: float
    width_km: float
    height_km: float


@dataclass(frozen=True)
class Site:
    icao: str
    name: str
    lat: float
    lon: float
    elev_m: float
    runways_deg: list[int]


@dataclass(frozen=True)
class RadiosondeConfig:
    name: str
    wmo_id: str
    fmisid: int
    lat: float
    lon: float
    elev_m: float


@dataclass(frozen=True)
class ProjectConfig:
    crs: str
    core_box: DomainBox
    upwind_box: DomainBox
    radiosonde: RadiosondeConfig
    sites: dict[str, Site]


@lru_cache(maxsize=1)
def _transformer_to_3067() -> Transformer:
    return Transformer.from_crs("EPSG:4326", "EPSG:3067", always_xy=True)


def latlon_to_epsg3067(lat: float, lon: float) -> tuple[float, float]:
    """Convert WGS-84 (lat, lon) degrees to ETRS-TM35FIN (x, y) meters."""
    x, y = _transformer_to_3067().transform(lon, lat)
    return float(x), float(y)


def core_box_bounds_epsg3067(box: DomainBox) -> tuple[float, float, float, float]:
    """Return (xmin, ymin, xmax, ymax) in EPSG:3067 meters for a centered DomainBox."""
    cx, cy = latlon_to_epsg3067(box.center_lat, box.center_lon)
    half_w = (box.width_km * 1000.0) / 2.0
    half_h = (box.height_km * 1000.0) / 2.0
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def _parse_box(raw: dict[str, Any]) -> DomainBox:
    return DomainBox(
        center_lat=float(raw["center_lat"]),
        center_lon=float(raw["center_lon"]),
        width_km=float(raw["width_km"]),
        height_km=float(raw["height_km"]),
    )


def load_config(config_path: Path | None = None) -> ProjectConfig:
    """Load project domain, radiosonde, and airfield config from YAML."""
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    domain_raw = raw["domain"]
    rs_raw = raw["radiosonde"]
    sites_raw = raw["sites"]

    sites = {
        icao: Site(
            icao=icao,
            name=str(s["name"]),
            lat=float(s["lat"]),
            lon=float(s["lon"]),
            elev_m=float(s["elev_m"]),
            runways_deg=[int(r) for r in s["runways_deg"]],
        )
        for icao, s in sites_raw.items()
    }

    return ProjectConfig(
        crs=str(domain_raw["crs"]),
        core_box=_parse_box(domain_raw["core_box"]),
        upwind_box=_parse_box(domain_raw["upwind_box"]),
        radiosonde=RadiosondeConfig(
            name=str(rs_raw["name"]),
            wmo_id=str(rs_raw["wmo_id"]),
            fmisid=int(rs_raw["fmisid"]),
            lat=float(rs_raw["lat"]),
            lon=float(rs_raw["lon"]),
            elev_m=float(rs_raw["elev_m"]),
        ),
        sites=sites,
    )
