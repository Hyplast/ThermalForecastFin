"""Live Finnish airspace & NOTAM ingestion from Fintraffic ANS (ais.fi)."""

from __future__ import annotations

import datetime as dt
import html as html_lib
import json
import math
import re
from pathlib import Path
from typing import Any

import requests

USER_AGENT = "ThermalForecast/0.7 (https://ennuste.dronehinaus.eu)"

BULLETIN_URLS: dict[str, str] = {
    "wrng": "https://www.ais.fi/bulletins/wrng.htm",
    "wrng2": "https://www.ais.fi/bulletins/wrng2.htm",
    "envfra": "https://www.ais.fi/bulletins/envfra.htm",
    "envfrm": "https://www.ais.fi/bulletins/envfrm.htm",
}
ENR51_URL = "https://www.ais.fi/eaip/currently_effective/eAIP/EF-ENR%205.1-en-GB.html"

# (min_lat, min_lon, max_lat, max_lon) covering Southern Finland with margin
DEFAULT_BBOX: tuple[float, float, float, float] = (59.5, 20.5, 62.6, 26.5)

REGIONAL_AIRFIELDS: tuple[str, ...] = (
    "EFRY",
    "EFJM",
    "EFOP",
    "EFIK",
    "EFNU",
    "EFHV",
    "EFTS",
    "EFHK",
    "EFTP",
    "EFTU",
)
_REGIONAL_PLACE_KEYWORDS: tuple[str, ...] = (
    "RAYSKALA",
    "RÄYSKÄLÄ",
    "JAMIJARVI",
    "JÄMIJÄRVI",
    "ORIPAA",
    "ORIPÄÄ",
    "KIIKALA",
    "NUMMELA",
    "HYVINKAA",
    "HYVINKÄÄ",
    "KARKOLA",
    "KÄRKÖLÄ",
    "TEISKO",
    "TAMPERE",
    "HELSINKI",
    "TURKU",
    "BATVIK",
    "BÅTVIK",
    "SYNDALEN",
    "POHJANKANGAS",
    "LOHTAJA",
    "NIINISALO",
    "PAROLA",
    "HATTULA",
    "HAMEENLINNA",
    "HÄMEENLINNA",
    "FORSSA",
    "JOKIOINEN",
    "PORKKALA",
    "UPINNIEMI",
    "LOVIISA",
    "OLKILUOTO",
    "KILPILAHTI",
    "LUONNONMAA",
    "MEILAHTI",
    "MUNKKINIEMI",
    "KRUUNUNHAKA",
)

_NOTAM_START_RE = re.compile(
    r"<td[^>]*>\s*<p[^>]*>\s*<span[^>]*>\+</span>\s*</p>\s*</td>", re.I
)
_NOTAM_ID_RE = re.compile(r"\(([A-Z]\d{4}/\d{2})\)")
_AREA_CODE_RE = re.compile(r"\b(EF[DRP]\d+[A-Z0-9]*)\b")
_DMS_PAIR_RE = re.compile(r"(\d{6}(?:\.\d+)?[NS])\s+(\d{7}(?:\.\d+)?[EW])")
_RADIUS_RE = re.compile(
    r"RADIUS\s+(\d+(?:\.\d+)?)\s*(KM|NM|M)\b", re.I
)
_ENR51_HEADER_RE = re.compile(
    r"\b(EF[PRD]\d+[A-Z]?)\s+([A-ZÅÄÖ0-9][A-ZÅÄÖ0-9 \-/'(),.]{1,48}?)(?=<)",
)
_ACTIVATION_RE = re.compile(
    r"\b(ACT|ACTIVE|ACTIVATED|TEMPO\s+(?:DANGER|RESTRICTED)|FIRING|BLASTING|UAV|BVLOS|MILOPS|VERTICAL LIMITS)\b",
    re.I,
)
_NOISE_RE = re.compile(
    r"\b(SNOWTAM|OCA\(H\)|RNP\s+RWY|TRIGGER\s+NOTAM|RWYCC|BRAKING\s+ACTION|DEER\s+WI|WIP\s+ON\s+TWY|APRON)\b",
    re.I,
)
_AERODROME_HEADER_RE = re.compile(r"\bEF[A-Z]{2}\s+-\s+[A-ZÅÄÖ]")


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw)
    txt = html_lib.unescape(txt).replace("\xa0", " ")
    return re.sub(r"\s+", " ", txt).strip()


def _radius_to_km(value: float, unit: str) -> float:
    u = unit.upper()
    if u == "NM":
        return value * 1.852
    if u == "M":
        return value / 1000.0
    return value


def parse_dms_coord(lat_str: str, lon_str: str) -> tuple[float, float]:
    """Convert DDMMSS[N/S] and DDDMMSS[E/W] (with optional fractional seconds) to decimal degrees."""
    lat_s = lat_str.strip().upper()
    lon_s = lon_str.strip().upper()
    lat_hemi = lat_s[-1]
    lon_hemi = lon_s[-1]
    lat_num = lat_s[:-1]
    lon_num = lon_s[:-1]

    lat_deg = int(lat_num[0:2])
    lat_min = int(lat_num[2:4])
    lat_sec = float(lat_num[4:])
    lon_deg = int(lon_num[0:3])
    lon_min = int(lon_num[3:5])
    lon_sec = float(lon_num[5:])

    lat = lat_deg + lat_min / 60.0 + lat_sec / 3600.0
    lon = lon_deg + lon_min / 60.0 + lon_sec / 3600.0
    if lat_hemi == "S":
        lat = -lat
    if lon_hemi == "W":
        lon = -lon
    return lat, lon


def circle_to_polygon(
    lat: float, lon: float, radius_km: float, n_points: int = 32
) -> list[list[float]]:
    """Return a closed GeoJSON [lon, lat] polygon ring approximating a circle."""
    dlat = radius_km / 111.32
    cos_lat = max(0.05, math.cos(math.radians(lat)))
    dlon = radius_km / (111.32 * cos_lat)
    ring: list[list[float]] = []
    for i in range(n_points):
        ang = 2.0 * math.pi * i / n_points
        p_lat = lat + dlat * math.sin(ang)
        p_lon = lon + dlon * math.cos(ang)
        ring.append([round(p_lon, 5), round(p_lat, 5)])
    ring.append(ring[0])
    return ring


def _ring_intersects_bbox(
    ring: list[list[float]], bbox: tuple[float, float, float, float]
) -> bool:
    min_lat, min_lon, max_lat, max_lon = bbox
    lons = [p[0] for p in ring]
    lats = [p[1] for p in ring]
    if not lons or not lats:
        return False
    return not (
        max(lats) < min_lat
        or min(lats) > max_lat
        or max(lons) < min_lon
        or min(lons) > max_lon
    )


def _extract_circle_from_text(text: str) -> list[list[float]] | None:
    rad_m = _RADIUS_RE.search(text)
    if not rad_m:
        return None
    coord_m = _DMS_PAIR_RE.search(text)
    if not coord_m:
        return None
    radius_km = _radius_to_km(float(rad_m.group(1)), rad_m.group(2))
    if not (0.05 <= radius_km <= 250.0):
        return None
    lat, lon = parse_dms_coord(coord_m.group(1), coord_m.group(2))
    return circle_to_polygon(lat, lon, radius_km)


def _extract_polygon_from_text(text: str) -> list[list[float]] | None:
    pairs = _DMS_PAIR_RE.findall(text)
    if len(pairs) < 3:
        return None
    ring: list[list[float]] = []
    for la_s, lo_s in pairs:
        lat, lon = parse_dms_coord(la_s, lo_s)
        if 58.0 <= lat <= 71.0 and 18.0 <= lon <= 33.0:
            ring.append([round(lon, 5), round(lat, 5)])
    if len(ring) < 3:
        return None
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    return ring


def parse_enr51_html(html_text: str) -> dict[str, dict[str, Any]]:
    """Parse Finnish eAIP ENR 5.1 HTML into area definitions keyed by code."""
    areas: dict[str, dict[str, Any]] = {}
    matches = list(_ENR51_HEADER_RE.finditer(html_text))
    for i, m in enumerate(matches):
        code = m.group(1).strip().upper()
        name = re.sub(r"\s+", " ", html_lib.unescape(m.group(2))).strip(" -.,")
        # Slice until the next area header (capped so footer text doesn't leak in)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(html_text)
        chunk_html = html_text[m.start() : min(end, m.start() + 6500)]
        plain = _strip_html(chunk_html)

        # Require a geometry description near the header (skips prose mentions)
        head_plain = plain[:1800]
        if not re.search(r"\b(Area bounded|Circle|centre|center|radius|joining points)\b", head_plain, re.I):
            continue

        # Parse geometry — prefer explicit circle when a single center + radius is given
        ring: list[list[float]] | None = None
        if re.search(r"\bcircle\b|\bradius\b", head_plain, re.I):
            ring = _extract_circle_from_text(head_plain)
        if ring is None:
            ring = _extract_polygon_from_text(head_plain)
        if ring is None:
            ring = _extract_circle_from_text(head_plain)
        if ring is None:
            continue

        area_type = code[:3]  # EFP, EFR, EFD
        has_h24 = bool(re.search(r"\bH24\b", plain[:3000]))
        notam_only = bool(re.search(r"\b(?:NOTAM|AUP/UUP)\b", plain[:3000]))
        permanent_h24 = area_type == "EFP" or (has_h24 and not notam_only)

        # Best-effort vertical limit snippet
        limits_m = re.search(
            r"\b((?:FL\s*\d+|SFC|GND|\d{3,5}\s*(?:FT|M)\s*(?:AMSL|MSL|AGL))(?:\s*(?:-|to|/)\s*(?:FL\s*\d+|SFC|GND|UNL|\d{3,5}\s*(?:FT|M)\s*(?:AMSL|MSL|AGL))))",
            plain,
            re.I,
        )
        limits = limits_m.group(1).strip() if limits_m else ""

        # Keep first clean record (or replace if existing lacked limits)
        if code not in areas or (not areas[code].get("limits") and limits):
            areas[code] = {
                "code": code,
                "name": name,
                "type": area_type,
                "ring": ring,
                "permanent_h24": permanent_h24,
                "limits": limits,
            }
    return areas


def parse_notam_time(raw: str) -> dt.datetime | None:
    """Parse Fintraffic NOTAM UTC timestamp like '22DEC26 0600'. Returns None for PERM."""
    s = re.sub(r"\bEST\b", "", raw.strip().upper()).strip()
    if not s or "PERM" in s:
        return None
    m = re.search(r"(\d{2}[A-Z]{3}\d{2})\s+(\d{4})", s)
    if not m:
        return None
    try:
        return dt.datetime.strptime(f"{m.group(1)} {m.group(2)}", "%d%b%y %H%M").replace(
            tzinfo=dt.timezone.utc
        )
    except ValueError:
        return None


def parse_notam_bulletin_html(
    html_text: str, source_name: str = ""
) -> list[dict[str, Any]]:
    """Parse a Fintraffic ANS NOTAM HTML bulletin into structured records."""
    parts = _NOTAM_START_RE.split(html_text)
    if len(parts) <= 1:
        return []

    records: list[dict[str, Any]] = []
    for raw_block in parts[1:]:
        plain = _strip_html(raw_block)
        plain = re.sub(r"\s+END OF PIB.*$", "", plain, flags=re.I).strip()
        # Trim trailing next-aerodrome section header leaked past the table cell
        id_m = _NOTAM_ID_RE.search(plain)
        if not id_m:
            continue
        notam_id = id_m.group(1)

        # Keep text through the NOTAM ID plus optional SCHEDULE tail (stop before next aerodrome heading)
        after_id = plain[id_m.end() :]
        sched_m = re.match(r"^\s*SCHEDULE:\s*(.+?)(?=\s+EF[A-Z]{2}\s+-|$)", after_id, re.I)
        schedule = sched_m.group(1).strip() if sched_m else ""
        if len(schedule) > 140:
            schedule = schedule[:140].rstrip()
        body = plain[: id_m.end()].strip()

        from_m = re.search(r"FROM:\s*([0-9A-Z ]+?)\s*(?:TO:)", body, re.I)
        to_m = re.search(r"TO:\s*([0-9A-Z ]+?)\s*(?:\([A-Z]\d{4}/\d{2}\)|$)", body, re.I)
        from_raw = from_m.group(1).strip() if from_m else ""
        to_raw = re.sub(r"[^0-9A-Z ]+", " ", to_m.group(1)).strip() if to_m else ""
        from_utc = parse_notam_time(from_raw)
        to_utc = parse_notam_time(to_raw)

        lower_m = re.search(r"LOWER:\s*(.+?)(?=\s+UPPER:|\s+FROM:|$)", body, re.I)
        upper_m = re.search(r"UPPER:\s*(.+?)(?=\s+FROM:|$)", body, re.I)
        lower = lower_m.group(1).strip() if lower_m else ""
        upper = upper_m.group(1).strip() if upper_m else ""

        # Summary text before LOWER/FROM
        summary = re.split(r"\s+(?:LOWER:|FROM:)", body, maxsplit=1)[0].strip()
        summary = re.sub(r"\s+EF[A-Z]{2}\s+-.*$", "", summary).strip()

        # Skip pure SNOWTAM / instrument approach noise
        if _NOISE_RE.search(summary) and not _AREA_CODE_RE.search(summary):
            continue

        area_codes = sorted(set(_AREA_CODE_RE.findall(summary)))
        is_activation = bool(_ACTIVATION_RE.search(summary))

        inline_ring: list[list[float]] | None = None
        if is_activation:
            if re.search(r"\bRADIUS\b", summary, re.I):
                inline_ring = _extract_circle_from_text(summary)
            if inline_ring is None and len(_DMS_PAIR_RE.findall(summary)) >= 3:
                inline_ring = _extract_polygon_from_text(summary)

        mentioned_fields = sorted(
            {code for code in REGIONAL_AIRFIELDS if re.search(rf"\b{code}\b", summary)}
        )

        records.append(
            {
                "notam_id": notam_id,
                "source": source_name,
                "summary": summary[:420],
                "area_codes": area_codes,
                "inline_ring": inline_ring,
                "lower": lower,
                "upper": upper,
                "from_raw": from_raw,
                "to_raw": to_raw,
                "from_utc": from_utc.isoformat().replace("+00:00", "Z") if from_utc else None,
                "to_utc": to_utc.isoformat().replace("+00:00", "Z") if to_utc else None,
                "schedule": schedule,
                "is_activation": is_activation,
                "mentioned_fields": mentioned_fields,
            }
        )
    return records


def _overlaps_date(rec: dict[str, Any], forecast_date: dt.date) -> bool:
    day_start = dt.datetime.combine(forecast_date, dt.time(0, 0), tzinfo=dt.timezone.utc)
    day_end = dt.datetime.combine(forecast_date, dt.time(23, 59, 59), tzinfo=dt.timezone.utc)
    from_iso = rec.get("from_utc")
    to_iso = rec.get("to_utc")
    if from_iso:
        from_dt = dt.datetime.fromisoformat(from_iso.replace("Z", "+00:00"))
        if from_dt > day_end:
            return False
    if to_iso:
        to_dt = dt.datetime.fromisoformat(to_iso.replace("Z", "+00:00"))
        if to_dt < day_start:
            return False
    return True


def _load_or_fetch_enr51(
    cache_dir: Path | None, timeout: int
) -> dict[str, dict[str, Any]]:
    cache_file = (cache_dir / "eaip_enr51_areas.json") if cache_dir else None
    if cache_file and cache_file.exists():
        age_s = dt.datetime.now(dt.timezone.utc).timestamp() - cache_file.stat().st_mtime
        if age_s < 86_400:
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and len(data) >= 20:
                    return data
            except (OSError, json.JSONDecodeError):
                pass

    try:
        resp = requests.get(ENR51_URL, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        parsed = parse_enr51_html(resp.content.decode("utf-8", errors="replace"))
        if cache_file and len(parsed) >= 20:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(parsed), encoding="utf-8")
        if parsed:
            return parsed
    except Exception:
        if cache_file and cache_file.exists():
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        raise
    return {}


def fetch_live_finland_notams(
    forecast_date: dt.date,
    cache_dir: Path | None = None,
    bbox: tuple[float, float, float, float] = DEFAULT_BBOX,
    timeout: int = 20,
) -> dict[str, Any]:
    """Fetch live Fintraffic ANS (ais.fi) NOTAMs + eAIP ENR 5.1 shapes for Southern Finland."""
    now_utc = dt.datetime.now(dt.timezone.utc)
    empty_base: dict[str, Any] = {
        "fetched_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_date": forecast_date.isoformat(),
        "source": "Fintraffic ANS (ais.fi)",
        "total_notams_parsed": 0,
        "active_feature_count": 0,
        "permanent_efp_count": 0,
        "notice_count": 0,
        "geojson": {"type": "FeatureCollection", "features": []},
        "notices": [],
    }
    try:
        enr_areas = _load_or_fetch_enr51(cache_dir, timeout=timeout)
    except Exception as exc:
        empty_base["error"] = f"ENR 5.1 unavailable: {exc}"
        enr_areas = {}

    sources = ["wrng", "envfra", "envfrm"]
    if forecast_date > now_utc.date():
        sources.append("wrng2")

    by_id: dict[str, dict[str, Any]] = {}
    fetch_errors: list[str] = []
    for key in sources:
        url = BULLETIN_URLS[key]
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            resp.raise_for_status()
            for rec in parse_notam_bulletin_html(
                resp.content.decode("utf-8", errors="replace"), source_name=key
            ):
                if rec["notam_id"] not in by_id:
                    by_id[rec["notam_id"]] = rec
        except Exception as exc:
            fetch_errors.append(f"{key}: {exc}")

    if not by_id and fetch_errors:
        empty_base["error"] = "; ".join(fetch_errors)
        return empty_base

    features: list[dict[str, Any]] = []
    notices: list[dict[str, Any]] = []
    active_area_codes: set[str] = set()
    active_feature_count = 0

    for rec in by_id.values():
        if not _overlaps_date(rec, forecast_date):
            continue

        matched_south = False
        # 1) Match referenced ENR 5.1 codes against polygons in bbox
        for code in rec["area_codes"]:
            area = enr_areas.get(code)
            if not area:
                continue
            if not _ring_intersects_bbox(area["ring"], bbox):
                continue
            matched_south = True
            if rec["is_activation"]:
                active_area_codes.add(code)
                ftype = f"ACTIVE_{area['type']}"
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "code": code,
                            "name": f"{code} {area['name']}".strip(),
                            "type": ftype,
                            "status": "ACTIVE",
                            "notam_id": rec["notam_id"],
                            "lower": rec["lower"] or "SFC",
                            "upper": rec["upper"] or area.get("limits", ""),
                            "from_raw": rec["from_raw"],
                            "to_raw": rec["to_raw"],
                            "schedule": rec["schedule"],
                            "summary": rec["summary"],
                        },
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [area["ring"]],
                        },
                    }
                )
                active_feature_count += 1

        # 2) Inline circle/polygon in NOTAM text
        inline_ring = rec.get("inline_ring")
        if inline_ring and _ring_intersects_bbox(inline_ring, bbox):
            matched_south = True
            label = rec["area_codes"][0] if rec["area_codes"] else rec["notam_id"]
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "code": label,
                        "name": f"NOTAM {rec['notam_id']} ({label})",
                        "type": "NOTAM_TEMP",
                        "status": "ACTIVE",
                        "notam_id": rec["notam_id"],
                        "lower": rec["lower"] or "SFC",
                        "upper": rec["upper"],
                        "from_raw": rec["from_raw"],
                        "to_raw": rec["to_raw"],
                        "schedule": rec["schedule"],
                        "summary": rec["summary"],
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [inline_ring],
                    },
                }
            )
            active_feature_count += 1

        # 3) Text notice for regional Southern Finland activations / airfield warnings
        upper_sum = rec["summary"].upper()
        mentions_kw = any(kw in upper_sum for kw in _REGIONAL_PLACE_KEYWORDS)
        if matched_south or (rec["is_activation"] and (mentions_kw or rec["mentioned_fields"])):
            notices.append(
                {
                    "notam_id": rec["notam_id"],
                    "source": rec["source"],
                    "areas": rec["area_codes"],
                    "fields": rec["mentioned_fields"],
                    "lower": rec["lower"],
                    "upper": rec["upper"],
                    "from_raw": rec["from_raw"],
                    "to_raw": rec["to_raw"],
                    "schedule": rec["schedule"],
                    "summary": rec["summary"],
                    "has_polygon": matched_south,
                }
            )

    # 4) Permanent H24 Prohibited (EFP*) zones inside bbox
    permanent_efp_count = 0
    for code, area in sorted(enr_areas.items()):
        if area["type"] != "EFP" or code in active_area_codes:
            continue
        if not area.get("permanent_h24"):
            continue
        if not _ring_intersects_bbox(area["ring"], bbox):
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "code": code,
                    "name": f"{code} {area['name']}".strip(),
                    "type": "EFP_H24",
                    "status": "H24",
                    "notam_id": "AIP ENR 5.1",
                    "lower": "SFC",
                    "upper": area.get("limits", "H24"),
                    "from_raw": "PERM",
                    "to_raw": "H24",
                    "schedule": "Permanent H24 Prohibited Area",
                    "summary": f"Permanent prohibited area {code} {area['name']} (AIP ENR 5.1).",
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [area["ring"]],
                },
            }
        )
        permanent_efp_count += 1

    notices.sort(key=lambda n: (not n["has_polygon"], n["notam_id"]))

    result: dict[str, Any] = {
        "fetched_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_date": forecast_date.isoformat(),
        "source": "Fintraffic ANS (ais.fi)",
        "total_notams_parsed": len(by_id),
        "active_feature_count": active_feature_count,
        "permanent_efp_count": permanent_efp_count,
        "notice_count": len(notices),
        "geojson": {"type": "FeatureCollection", "features": features},
        "notices": notices[:40],
    }
    if fetch_errors:
        result["error"] = "; ".join(fetch_errors)
    return result
