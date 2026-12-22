"""Unit tests for v0.7 live EUMETSAT satellite nowcasting and Fintraffic ais.fi NOTAM/airspace layer."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from thermal_forecast.config import REPO_ROOT, load_config
from thermal_forecast.ingest.airspace import (
    circle_to_polygon,
    parse_dms_coord,
    parse_enr51_html,
    parse_notam_bulletin_html,
    parse_notam_time,
)
from thermal_forecast.viz.thermal_map import build_thermal_map_html


def test_parse_dms_coord() -> None:
    lat, lon = parse_dms_coord("600559N", "0242010E")
    assert lat == pytest.approx(60.0 + 5 / 60 + 59 / 3600, abs=1e-5)
    assert lon == pytest.approx(24.0 + 20 / 60 + 10 / 3600, abs=1e-5)


def test_circle_to_polygon() -> None:
    ring = circle_to_polygon(60.8, 23.5, radius_km=3.0, n_points=32)
    assert len(ring) == 33
    assert ring[0] == ring[-1]
    lats = [p[1] for p in ring[:-1]]
    lons = [p[0] for p in ring[:-1]]
    assert (max(lats) - min(lats)) / 2.0 * 111.32 == pytest.approx(3.0, abs=0.05)
    assert (max(lons) - min(lons)) / 2.0 * 111.32 * math.cos(math.radians(60.8)) == pytest.approx(3.0, abs=0.05)


def test_parse_enr51_html() -> None:
    fixture = """
    <html><body>
      <table>
        <tr><td>
          <span><strong><span>EFD170A BÅTVIK</span></strong></span><br/>
          <span>Area bounded by lines joining points
            600559N&nbsp;0242010E - 600603N&nbsp;0242242E - 600447N&nbsp;0242248E - 600444N&nbsp;0242016E to point of origin.
          </span>
          <td>SFC - 1100 FT AMSL</td>
          <td>MILOPS NOTAM</td>
        </td></tr>
        <tr><td>
          <span><strong><span>EFP35 MEILAHTI</span></strong></span><br/>
          <span>Circle, radius 1.5 km centred on 601125N 0245420E.</span>
          <td>SFC - 1000 FT AMSL</td>
          <td>H24</td>
        </td></tr>
      </table>
    </body></html>
    """
    areas = parse_enr51_html(fixture)
    assert "EFD170A" in areas
    assert areas["EFD170A"]["type"] == "EFD"
    assert areas["EFD170A"]["permanent_h24"] is False
    assert areas["EFD170A"]["ring"][0] == areas["EFD170A"]["ring"][-1]
    assert len(areas["EFD170A"]["ring"]) >= 4

    assert "EFP35" in areas
    assert areas["EFP35"]["type"] == "EFP"
    assert areas["EFP35"]["permanent_h24"] is True
    assert len(areas["EFP35"]["ring"]) == 33


def test_parse_notam_time() -> None:
    t = parse_notam_time("22DEC26 0600")
    assert t == dt.datetime(2026, 12, 22, 6, 0, tzinfo=dt.timezone.utc)
    assert parse_notam_time("PERM") is None


def test_parse_notam_bulletin_html() -> None:
    fixture = """
    <html><body><table>
      <tr>
        <td><p><span>+</span></p></td>
        <td>EFD170A, EFD170B BATVIK ACT. CTC TEL +358 50 123 4567 LOWER: SFC UPPER: 1100FT AMSL FROM: 22DEC26 0600 – TO: 23DEC26 1400 (A6922/26) SCHEDULE: 0600-1400</td>
      </tr>
      <tr>
        <td><p><span>+</span></p></td>
        <td>OCCASIONAL UAV ACTIVITY BEYOND VISUAL LINE OF SIGHT (BVLOS). PSN 612710N 0235112E, RADIUS 3 KM. LOWER: SFC UPPER: 850FT AMSL FROM: 23OCT26 0800 – TO: 18OCT29 2100 (A6060/26)</td>
      </tr>
      <tr>
        <td><p><span>+</span></p></td>
        <td>TEMPO DANGER AREA EFD523R4 KELLUU TAMPERE ACT. REF AIP SUP 042/2026 LOWER: SFC UPPER: 1200FT AMSL FROM: 21DEC26 0600 – TO: 23DEC26 1600 (A6925/26) SCHEDULE: 0600-1600</td>
      </tr>
      <tr>
        <td><p><span>+</span></p></td>
        <td>SNOWTAM EFTU 12221108 08 5/5/5 WET/WET/WET FROM: 22DEC26 1108 – TO: 22DEC26 2359 (B9999/26)</td>
      </tr>
      <tr>
        <td><p><span>+</span></p></td>
        <td>OBST LGT U/S OF FLW OBST: WIND TURBINE PSN 615213.0N 0224614.0E PSN 615220.0N 0224620.0E PSN 615230.0N 0224630.0E FROM: 22DEC26 0000 – TO: 31DEC26 2359 (A6793/26)</td>
      </tr>
    </table></body></html>
    """
    recs = parse_notam_bulletin_html(fixture, source_name="wrng")
    by_id = {r["notam_id"]: r for r in recs}

    assert "A6922/26" in by_id
    assert by_id["A6922/26"]["area_codes"] == ["EFD170A", "EFD170B"]
    assert by_id["A6922/26"]["is_activation"] is True
    assert by_id["A6922/26"]["upper"] == "1100FT AMSL"
    assert by_id["A6922/26"]["schedule"] == "0600-1400"

    assert "A6060/26" in by_id
    assert by_id["A6060/26"]["inline_ring"] is not None
    assert len(by_id["A6060/26"]["inline_ring"]) == 33

    assert "A6925/26" in by_id
    assert by_id["A6925/26"]["area_codes"] == ["EFD523R4"]
    assert by_id["A6925/26"]["is_activation"] is True

    # Non-activation wind-turbine light outage should not create an inline polygon
    assert by_id["A6793/26"]["is_activation"] is False
    assert by_id["A6793/26"]["inline_ring"] is None

    # SNOWTAM noise excluded
    assert "B9999/26" not in by_id


def test_map_embeds_satellite_and_live_notams(tmp_path: Path) -> None:
    ny, nx = 5, 5
    fields_2d = {
        "valid_times": [dt.datetime(2026, 6, 15, 12, 0, tzinfo=dt.timezone.utc)],
        "x_m": np.linspace(210_000.0, 410_000.0, nx),
        "y_m": np.linspace(6_660_000.0, 6_860_000.0, ny),
        "lat": np.broadcast_to(np.linspace(60.0, 61.9, ny)[:, None], (ny, nx)).copy(),
        "lon": np.broadcast_to(np.linspace(21.5, 25.4, nx)[None, :], (ny, nx)).copy(),
        "bounds": [[60.0, 21.5], [61.9, 25.4]],
        "y_ascending": True,
        "effective_bowen_ratio": 0.85,
        "snow_cm": 0.0,
        "steps": [
            {
                "t2m_c": np.full((ny, nx), 21.0),
                "td2m_c": np.full((ny, nx), 9.0),
                "u10_ms": np.full((ny, nx), 2.0),
                "v10_ms": np.full((ny, nx), 1.0),
                "wind_speed_ms": np.full((ny, nx), 2.2),
                "wind_gust_ms": np.full((ny, nx), 4.5),
                "tcc_pct": np.full((ny, nx), 25.0),
                "sw_wm2": np.full((ny, nx), 650.0),
                "lcl_m_agl": np.full((ny, nx), 1500.0),
                "zi_m_agl": np.full((ny, nx), 1500.0),
                "w_star_ms": np.full((ny, nx), 2.1),
                "pg_climb_ms": np.full((ny, nx), 0.3),
                "convergence_1e4": np.zeros((ny, nx)),
                "cu_sky_code": np.full((ny, nx), 2, dtype=np.int8),
            }
        ],
    }
    live_notams = {
        "fetched_utc": "2026-12-22T13:30:00Z",
        "forecast_date": "2026-12-22",
        "source": "Fintraffic ANS (ais.fi)",
        "total_notams_parsed": 88,
        "active_feature_count": 1,
        "permanent_efp_count": 1,
        "notice_count": 1,
        "geojson": {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "code": "EFD170A",
                        "name": "EFD170A BÅTVIK",
                        "type": "ACTIVE_EFD",
                        "status": "ACTIVE",
                        "notam_id": "A6922/26",
                        "lower": "SFC",
                        "upper": "1100FT AMSL",
                        "from_raw": "22DEC26 0600",
                        "to_raw": "23DEC26 1400",
                        "schedule": "0600-1400",
                        "summary": "EFD170A BATVIK ACT.",
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[24.33, 60.08], [24.38, 60.08], [24.38, 60.11], [24.33, 60.11], [24.33, 60.08]]],
                    },
                }
            ],
        },
        "notices": [
            {
                "notam_id": "A6922/26",
                "source": "wrng",
                "areas": ["EFD170A"],
                "fields": [],
                "lower": "SFC",
                "upper": "1100FT AMSL",
                "from_raw": "22DEC26 0600",
                "to_raw": "23DEC26 1400",
                "schedule": "0600-1400",
                "summary": "EFD170A BATVIK ACT.",
                "has_polygon": True,
            }
        ],
    }

    out_html = tmp_path / "map_v07.html"
    build_thermal_map_html(
        fields_2d=fields_2d,
        sites=load_config().sites,
        radiosonde_cfg=load_config().radiosonde,
        output_html=out_html,
        airspace_geojson=REPO_ROOT / "configs" / "airspace_finland.geojson",
        live_notams=live_notams,
    )
    html = out_html.read_text(encoding="utf-8")
    for token in (
        "view.eumetsat.int",
        "mtg_fd:rgb_geocolour",
        "msg_fes:ir108",
        "chk-sat-vis",
        "chk-sat-ir",
        "chk-notam",
        "btn-notams",
        "EUMETSAT",
        "ais.fi",
    ):
        assert token in html, f"missing {token}"
    data = json.loads(re.search(r"const DATA = (\{.*\});", html).group(1))
    assert len(data["live_notams"]["geojson"]["features"]) == 1
    assert data["live_notams"]["active_feature_count"] == 1
