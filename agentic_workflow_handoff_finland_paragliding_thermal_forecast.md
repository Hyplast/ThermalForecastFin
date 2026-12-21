# Project Handoff: Finland Paragliding Thermal Forecast (Jokioinen Sandbox)

> **Purpose:** Self-contained context and engineering specification for continuing this project in an agentic coding workflow. Feed this file directly as system/context memory.
> **Date:** December 21, 2026
> **Primary Target:** High-accuracy local paragliding & winch-tow thermal forecast focused on a **100 km radius (200 × 200 km box)** centered on **Jokioinen Ilmala Observatory (WMO 02963, FMISID 101104)**.
> **Strategic Thesis:** Do **not** run full-country 1 km NWP from scratch. Post-process free operational Nordic models (FMI MEPS 2.5 km, MET Norway MECaS 1 km, ICON-EU, ECMWF) using boreal surface physics, Skew-T parcel thermodynamics, and local ML bias correction trained against Jokioinen's twice-daily radiosondes.

---

## 1. Strategic & Economic Context (Why This Architecture)

### Why Full-Finland 1 km WRF Is Out of Scope
Halving horizontal grid spacing ($\Delta x$) triggers **cubic scaling** ($\Delta x^{-3}$) and bends toward quartic ($\Delta x^{-4}$) if vertical levels also double:
- **4× more columns** ($2^2$) to cover the same area.
- **2× more time steps** due to the CFL stability limit ($\Delta t \approx 4\text{–}6 \times \Delta x\text{ s}$).
- **Acoustic substeps** (4–6 per slow step), **RRTMG radiative transfer**, **double-moment microphysics**, **memory-bandwidth limits**, and **MPI halo exchanges** push real-world runtime up **~8–9× per halving**.

| Approach | Scope & Grid | Compute Load | Estimated Annual Cost |
| :--- | :--- | :--- | :--- |
| **Full-Finland 1 km WRF** | 700 × 1,250 km, 60 lvls (~52.5M cells), 2×36 h/day, 214 days | ~2,193 core-hrs/run (~939k core-hrs/season) | €14,000–€40,000/yr (raw compute) |
| **Full-Finland 2 km WRF** | 700 × 1,250 km, 60 lvls (~13.1M cells) | ~233 core-hrs/run (~100k core-hrs/season) | €1,500–€4,200/yr (raw compute) |
| **Lean Open NWP + ML** | Post-process FMI/MET Norway/ECMWF on cropped grids | Fraction of 1 node | ~€1,350–€3,000/yr (cloud) or **€0** (local PC) |

### Why Commercial Services Leave Gaps in Finland
- **Single-model dependence & Alpine bias:** SkySight (single WRF-based model) and XC Therm focus high-res nests on the Alps/UK and use sailplane-oriented climb floors (~0.9 m/s) rather than paraglider/winch-tow gates (0–600 m release frequency).
- **Finland-specific blind spots:** Free aggregators (e.g., ParaRidge) show multi-model windgrams but do not model boreal **Bowen ratio ($H/LE$)** differences across drained peatlands, wet bogs, snowmelt edges, and gravel eskers, nor do they apply Jokioinen-calibrated ML residual bias correction.

---

## 2. Target Hardware & Local Constraints

- **Host Machine:** Windows desktop with **AMD Radeon RX 9070 (16 GB VRAM)** and **32 GB system RAM**.
- **Best Workloads Locally:**
  - **Python / NumPy / Xarray / MetPy** soaring physics & multi-model blending (< 2 s on 200 × 200 km).
  - **LightGBM / XGBoost** tabular ML bias correction on cropped summer daylight subsets of FMI's 2020–2026 MEPS Zarr archive (fits comfortably in 32 GB RAM; trains in minutes).
  - **Optional RDNA4 GPU acceleration:** PyTorch + ROCm 7.2+ (`gfx1201`) for compact CNN/U-Net spatial downscaling (Ubuntu 24.04 dual-boot/native preferred over Windows/WSL2 for heavy training).
- **Workloads to Avoid Locally:**
  - Full-Finland 1 km WRF (RAM/bandwidth wall).
  - Global AI weather emulators like Aurora/GraphCast (~25 km grids are too coarse for Gulf of Finland sea breezes and peatland thermal jumps).
- **Operational Caveat:** Local PC is ideal for R&D, personal flying, and ML training. If serving daily automated briefs to club pilots, deploy the lightweight inference script to an always-on VPS (e.g., Hetzner).

---

## 3. Geographic Scope: 100 km Around Jokioinen Observatory

- **Center:** Jokioinen Ilmala Observatory — `60.814°N, 23.50°E` (WMO `02963`, FMISID `101104`).
- **Core High-Res Box:** **200 × 200 km** (40,000 km², **~22× smaller** than full Finland).
- **Upwind Context Box (recommended for advection/sea breezes):** **400 × 400 km** southern Finland crop for NWP grids so 10 m/s winds (108 km in 3 h) don't go blind at the edges.

### Airfields & Reference Sites (Straight-line from Jokioinen)
- **Inside 100 km:**
  - **Räyskälä (EFRY):** ~33 km ESE
  - **Kiikala (EFIK):** ~40 km S
  - **Oripää (EFOP):** ~42 km WNW
  - **Hämeenlinna:** ~60–66 km E
  - **Turku:** ~68 km SW
  - **Nummela (EFNU):** ~70 km SE
  - **Hyvinkää (EFHV):** ~79 km ESE
  - **Tampere:** ~90 km N
- **Edge / slightly outside (consider nudging box north 20–30 km to include):**
  - **Helsinki:** ~100–110 km SE
  - **Jämijärvi / Jämi (EFJM):** ~115 km N (`61.78°N, 22.72°E`)

### Footprint Reduction (vs. Full Finland)
| Metric | Full Finland | 200 × 200 km Jokioinen Box |
| :--- | :--- | :--- |
| **MEPS 2.5 km columns** | ~140,000 | **~6,400** (80 × 80) |
| **MEPS crop (~45 lvls, 6 vars, 67 steps)** | ~5.4 GB/run | **~245 MB/run** |
| **ECMWF 0.1° (~9 km) crop** | ~118 MB/run | **~5.5 MB/run** |
| **1 km WRF 3D cells (60 lvls)** | 52.5M cells | **2.4M cells** (~42 core-hrs for 18 h daylight) |

### Ground Truth Available at Jokioinen
- **Twice-daily radiosondes:** `00:00 UTC` and `12:00 UTC` (direct convective boundary layer $T$, $T_d$, wind verification).
- **Surface/cloud instrumentation:** Vaisala CL51 ceilometer cloud-base profiling, solar radiation, and FMI eddy-covariance flux mast (`60°53.93'N, 23°30.86'E`, 104 m a.s.l.) for tuning Bowen ratio ($H/LE$) and Deardorff $w^*$.

---

## 4. Data Sources & Endpoints (CC BY 4.0)

1. **FMI Open Data WFS (`https://opendata.fmi.fi/wfs`)**
   - Soundings: `fmi::observations::weather::sounding::multipointcoverage` with `place=Jokioinen`.
   - Grid discovery: `fmi::forecast::harmonie::pressure::grid` (Note: `fmi::forecast::harmonie::surface::grid` is **surface-only**).
2. **FMI Binary Download Service (`https://opendata.fmi.fi/download`)**
   - NetCDF server-side crop avoids `eccodes` C binaries on Windows.
   - Producer: `harmonie_scandinavia_pressure` (pressure levels) or `harmonie_scandinavia_hybrid` (65 model levels for finer boundary-layer resolution).
   - **Critical Syntax Rule:** `gridcenter=lon,lat,width_km,height_km` (**longitude MUST come first**).
   - Live parameter lookup: `https://opendata.fmi.fi/info?what=qengine&param=Pressure`
3. **Planned Additional Layers**
   - **MET Norway MECaS 1 km:** Near-surface calibrated ensemble (surface only, no upper air).
   - **ICON-EU (~6.5 km) & ECMWF Open Data (0.1°):** Multi-model divergence check.
   - **SYKE CORINE 2024 (20 m) + NLS 2 m/10 m DEM:** Static land-cover & terrain maps for Bowen ratio adjustment.
   - **FMI 2020–2026 MEPS Zarr archive:** Training set for LightGBM/XGBoost residual bias correction.

> **Licensing Requirement:** All outputs must credit `© Finnish Meteorological Institute (FMI Open Data), CC BY 4.0` and must **not** display the official FMI logo.

---

## 5. Starter Python Script (`jokioinen_skewt_compare.py`)

### Dependencies
```bash
pip install fmiopendata metpy matplotlib numpy requests xarray netCDF4
```

### Code
```python
"""
Starter comparison script:
  1. Fetch latest 00Z or 12Z Jokioinen Ilmala sounding via FMI Open Data WFS.
  2. Discover latest MEPS pressure-level run via WFS and download a
     server-side cropped 200x200 km NetCDF cube around Jokioinen.
  3. Extract the nearest grid column to Jokioinen and plot a Skew-T comparison
     (T, Td, side-by-side wind barbs, and surface-based LCL bias summary).

Data license: Finnish Meteorological Institute Open Data, CC BY 4.0.
"""

from __future__ import annotations

import datetime as dt
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import metpy.calc as mpcalc
import numpy as np
import requests
import xarray as xr
from fmiopendata.wfs import download_stored_query
from metpy.plots import SkewT
from metpy.units import units

# --- Configuration ---
JOKIOINEN_NAME = "Jokioinen"
JOKIOINEN_LAT = 60.814
JOKIOINEN_LON = 23.50
DOMAIN_KM = 200  # 200 x 200 km box (~100 km radius)

WFS_URL = "https://opendata.fmi.fi/wfs"
DOWNLOAD_URL = "https://opendata.fmi.fi/download"
MEPS_WFS_QUERY = "fmi::forecast::harmonie::pressure::grid"
MEPS_PRODUCER = "harmonie_scandinavia_pressure"
MEPS_LEVELS: str | None = None

OUT_NC = Path("meps_jokioinen_200km.nc")
OUT_PNG = Path("jokioinen_skewt_comparison.png")

# Set to 550 or 600 to zoom into the Finnish convective boundary layer (0-4 km)
PLOT_TOP_HPA = 300


def to_utc(ts: dt.datetime) -> dt.datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def iso_z(ts: dt.datetime) -> str:
    return to_utc(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_latest_jokioinen_sounding(lookback_hours: int = 36) -> dict[str, Any]:
    end_dt = dt.datetime.now(dt.timezone.utc)
    start_dt = end_dt - dt.timedelta(hours=lookback_hours)

    print(f"Fetching {JOKIOINEN_NAME} soundings ({iso_z(start_dt)} -> {iso_z(end_dt)})...")
    snd_resp = download_stored_query(
        "fmi::observations::weather::sounding::multipointcoverage",
        args=[
            f"place={JOKIOINEN_NAME}",
            f"starttime={iso_z(start_dt)}",
            f"endtime={iso_z(end_dt)}",
        ],
    )

    if not snd_resp.soundings:
        raise RuntimeError("No Jokioinen soundings returned. Try increasing lookback_hours.")

    synoptic = [
        s for s in snd_resp.soundings
        if s.nominal_time is not None and to_utc(s.nominal_time).hour in (0, 12)
    ]
    candidates = synoptic if synoptic else snd_resp.soundings
    chosen = max(candidates, key=lambda s: to_utc(s.nominal_time))
    nominal = to_utc(chosen.nominal_time)

    p = np.asarray(chosen.pressures, dtype=float)
    t = np.asarray(chosen.temperatures, dtype=float)
    td = np.asarray(chosen.dew_points, dtype=float)
    ws = np.asarray(chosen.wind_speeds, dtype=float)
    wd = np.asarray(chosen.wind_directions, dtype=float)

    valid = np.isfinite(p) & np.isfinite(t)
    p, t, td, ws, wd = p[valid], t[valid], td[valid], ws[valid], wd[valid]
    order = np.argsort(p)[::-1]
    p, t, td, ws, wd = p[order], t[order], td[order], ws[order], wd[order]

    u = np.full_like(p, np.nan)
    v = np.full_like(p, np.nan)
    w_ok = np.isfinite(ws) & np.isfinite(wd)
    if np.any(w_ok):
        u_q, v_q = mpcalc.wind_components(ws[w_ok] * units("m/s"), wd[w_ok] * units.degrees)
        u[w_ok] = u_q.to("m/s").magnitude
        v[w_ok] = v_q.to("m/s").magnitude

    print(
        f"Selected sounding: {chosen.name} (id={chosen.id}) "
        f"nominal={iso_z(nominal)}, {len(p)} levels ({p[0]:.0f} -> {p[-1]:.0f} hPa)"
    )
    return {
        "name": chosen.name or JOKIOINEN_NAME,
        "id": chosen.id,
        "nominal_time": nominal,
        "p_hpa": p,
        "t_c": t,
        "td_c": td,
        "u_ms": u,
        "v_ms": v,
    }


def check_meps_wfs_metadata() -> list[str]:
    try:
        resp = requests.get(
            WFS_URL,
            params={
                "service": "WFS",
                "version": "2.0.0",
                "request": "getFeature",
                "storedquery_id": MEPS_WFS_QUERY,
            },
            timeout=20,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        urls = [
            el.text.strip()
            for el in root.iter()
            if el.tag.endswith("result") and el.text and "download" in el.text
        ]
        return urls
    except Exception as exc:
        print(f"WFS metadata check skipped ({exc}); proceeding directly to /download.")
        return []


def _build_download_url(query_items: dict[str, str]) -> str:
    qs = "&".join(f"{k}={v}" for k, v in query_items.items())
    return f"{DOWNLOAD_URL}?{qs}"


def _download_netcdf(url: str, out_path: Path) -> bool:
    print(f"Requesting MEPS crop:\n  {url}")
    resp = requests.get(url, timeout=90)
    if resp.status_code != 200 or not resp.content:
        print(f"  -> HTTP {resp.status_code}: {resp.text[:300]}")
        return False
    head = resp.content[:64].lstrip().lower()
    if head.startswith((b"<?xml", b"<html", b"<ows:", b"<exception")):
        print(f"  -> Server returned XML/HTML instead of NetCDF: {resp.text[:300]}")
        return False
    out_path.write_bytes(resp.content)
    print(f"Saved {len(resp.content) / (1024 * 1024):.2f} MB -> {out_path}")
    return True


def fetch_meps_200km_grid(target_time_utc: dt.datetime, out_path: Path = OUT_NC) -> Path:
    t_start = target_time_utc - dt.timedelta(minutes=90)
    t_end = target_time_utc + dt.timedelta(minutes=90)

    param_sets = [
        "Temperature,DewPoint,Humidity,WindUMS,WindVMS",
        "Temperature,Humidity,WindUMS,WindVMS",
    ]
    time_modes = [
        {"starttime": iso_z(t_start), "endtime": iso_z(t_end), "timestep": "60"},
        {"timesteps": "1"},
    ]

    for time_args in time_modes:
        for param_str in param_sets:
            q: dict[str, str] = {
                "producer": MEPS_PRODUCER,
                "param": param_str,
                "format": "netcdf",
                "projection": "EPSG:4326",
                "gridcenter": f"{JOKIOINEN_LON},{JOKIOINEN_LAT},{DOMAIN_KM},{DOMAIN_KM}",
            }
            if MEPS_LEVELS:
                q["levels"] = MEPS_LEVELS
            q.update(time_args)
            if _download_netcdf(_build_download_url(q), out_path):
                return out_path

    raise RuntimeError(
        f"Failed to download MEPS NetCDF for producer '{MEPS_PRODUCER}'."
    )


def _find_name(mapping: Any, candidates: tuple[str, ...], std_names: tuple[str, ...] = ()) -> str | None:
    keys = list(mapping.keys())
    lower_map = {k.lower(): k for k in keys}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    if std_names:
        for k in keys:
            sn = str(mapping[k].attrs.get("standard_name", "")).lower()
            if sn in std_names:
                return k
    for c in candidates:
        for k in keys:
            if c.lower() in k.lower():
                return k
    return None


def _to_degc(values: np.ndarray, unit_str: str) -> np.ndarray:
    u = unit_str.lower()
    if u in ("k", "kelvin") or (u == "" and np.nanmedian(values) > 150.0):
        return values - 273.15
    return values


def _to_hpa(values: np.ndarray, unit_str: str) -> np.ndarray:
    u = unit_str.lower()
    if u in ("pa", "pascal") or (u == "" and np.nanmax(values) > 2000.0):
        return values / 100.0
    return values


def extract_meps_column(
    nc_path: Path,
    target_time_utc: dt.datetime,
    lat: float = JOKIOINEN_LAT,
    lon: float = JOKIOINEN_LON,
) -> dict[str, Any]:
    with xr.open_dataset(nc_path, engine="netcdf4") as ds:
        print(f"NetCDF dims: {dict(ds.sizes)}")
        print(f"NetCDF vars: {list(ds.data_vars)}")

        t_coord = _find_name(ds.coords, ("time", "valid_time")) or _find_name(ds.variables, ("time",))
        p_coord = _find_name(ds.coords, ("pressure", "isobaric", "level", "plev"), ("air_pressure",)) or _find_name(
            ds.variables, ("pressure", "level"), ("air_pressure",)
        )
        lat_name = _find_name(ds.coords, ("lat", "latitude"), ("latitude",)) or _find_name(
            ds.variables, ("lat", "latitude"), ("latitude",)
        )
        lon_name = _find_name(ds.coords, ("lon", "longitude"), ("longitude",)) or _find_name(
            ds.variables, ("lon", "longitude"), ("longitude",)
        )

        if not all([t_coord, p_coord, lat_name, lon_name]):
            raise KeyError(
                f"Could not detect required coords (time={t_coord}, p={p_coord}, lat={lat_name}, lon={lon_name})."
            )

        t_vals = np.atleast_1d(ds[t_coord].values)
        target_np = np.datetime64(target_time_utc.replace(tzinfo=None), "s")
        t_idx = int(np.argmin(np.abs(t_vals.astype("datetime64[s]") - target_np)))
        valid_time = dt.datetime.fromisoformat(str(t_vals[t_idx].astype("datetime64[s]"))).replace(
            tzinfo=dt.timezone.utc
        )
        ds_t = ds.isel({t_coord: t_idx}) if ds[t_coord].ndim > 0 else ds

        lat_arr = ds_t[lat_name].values
        lon_arr = ds_t[lon_name].values
        if lat_arr.ndim == 1 and lon_arr.ndim == 1:
            iy = int(np.argmin(np.abs(lat_arr - lat)))
            ix = int(np.argmin(np.abs(lon_arr - lon)))
            y_dim = ds_t[lat_name].dims[0]
            x_dim = ds_t[lon_name].dims[0]
            grid_lat, grid_lon = float(lat_arr[iy]), float(lon_arr[ix])
            col = ds_t.isel({y_dim: iy, x_dim: ix})
        else:
            dist2 = (lat_arr - lat) ** 2 + ((lon_arr - lon) * np.cos(np.deg2rad(lat))) ** 2
            iy, ix = np.unravel_index(int(np.argmin(dist2)), dist2.shape)
            y_dim, x_dim = ds_t[lat_name].dims
            grid_lat, grid_lon = float(lat_arr[iy, ix]), float(lon_arr[iy, ix])
            col = ds_t.isel({y_dim: iy, x_dim: ix})

        temp_var = _find_name(ds.data_vars, ("temperature", "air_temperature", "t"), ("air_temperature",))
        dewp_var = _find_name(ds.data_vars, ("dewpoint", "dew_point", "dew_point_temperature", "td"), ("dew_point_temperature",))
        rh_var = _find_name(ds.data_vars, ("humidity", "relative_humidity", "rh", "r"), ("relative_humidity",))
        u_var = _find_name(ds.data_vars, ("windums", "eastward_wind", "u_wind", "u"), ("eastward_wind",))
        v_var = _find_name(ds.data_vars, ("windvms", "northward_wind", "v_wind", "v"), ("northward_wind",))

        if not temp_var:
            raise KeyError(f"Temperature variable not found. data_vars={list(ds.data_vars)}")

        p_hpa = _to_hpa(np.asarray(col[p_coord].values, dtype=float), str(ds[p_coord].attrs.get("units", "")))
        t_c = _to_degc(np.asarray(col[temp_var].values, dtype=float), str(ds[temp_var].attrs.get("units", "")))

        if dewp_var:
            td_c = _to_degc(np.asarray(col[dewp_var].values, dtype=float), str(ds[dewp_var].attrs.get("units", "")))
        elif rh_var:
            rh_raw = np.asarray(col[rh_var].values, dtype=float)
            rh_unit = str(ds[rh_var].attrs.get("units", "")).lower()
            if rh_unit in ("1", "fraction", "ratio") or (rh_unit == "" and np.nanmax(rh_raw) <= 1.5):
                rh_q = np.clip(rh_raw, 1e-4, 1.0) * units.dimensionless
            else:
                rh_q = np.clip(rh_raw, 0.01, 100.0) * units.percent
            td_c = mpcalc.dewpoint_from_relative_humidity(t_c * units.degC, rh_q).to("degC").magnitude
        else:
            td_c = np.full_like(t_c, np.nan)

        u_ms = np.asarray(col[u_var].values, dtype=float) if u_var else np.full_like(t_c, np.nan)
        v_ms = np.asarray(col[v_var].values, dtype=float) if v_var else np.full_like(t_c, np.nan)

    valid = np.isfinite(p_hpa) & np.isfinite(t_c)
    p_hpa, t_c, td_c, u_ms, v_ms = p_hpa[valid], t_c[valid], td_c[valid], u_ms[valid], v_ms[valid]
    order = np.argsort(p_hpa)[::-1]
    p_hpa, t_c, td_c, u_ms, v_ms = p_hpa[order], t_c[order], td_c[order], u_ms[order], v_ms[order]

    return {
        "valid_time": valid_time,
        "lat": grid_lat,
        "lon": grid_lon,
        "p_hpa": p_hpa,
        "t_c": t_c,
        "td_c": td_c,
        "u_ms": u_ms,
        "v_ms": v_ms,
    }


def thin_by_pressure(p_hpa: np.ndarray, min_step_hpa: float = 35.0) -> np.ndarray:
    keep: list[int] = []
    last_p = np.inf
    for i, p in enumerate(p_hpa):
        if last_p - p >= min_step_hpa:
            keep.append(i)
            last_p = float(p)
    return np.asarray(keep, dtype=int)


def surface_lcl(prof: dict[str, Any]) -> tuple[float, float, float, float]:
    ok = np.isfinite(prof["p_hpa"]) & np.isfinite(prof["t_c"]) & np.isfinite(prof["td_c"])
    if not np.any(ok):
        return (np.nan, np.nan, np.nan, np.nan)
    i = int(np.where(ok)[0][0])
    lcl_p, _ = mpcalc.lcl(prof["p_hpa"][i] * units.hPa, prof["t_c"][i] * units.degC, prof["td_c"][i] * units.degC)
    espy_m = max(0.0, 125.0 * (prof["t_c"][i] - prof["td_c"][i]))
    return (float(prof["t_c"][i]), float(prof["td_c"][i]), float(lcl_p.to("hPa").magnitude), espy_m)


def plot_skewt_comparison(obs: dict[str, Any], meps: dict[str, Any], output_png: Path = OUT_PNG) -> None:
    fig = plt.figure(figsize=(10.5, 9.0))
    skew = SkewT(fig, rotation=45, rect=(0.08, 0.10, 0.72, 0.78))

    skew.plot_dry_adiabats(t0=np.arange(220, 340, 10) * units.K, alpha=0.25, linewidths=0.8)
    skew.plot_moist_adiabats(t0=np.arange(240, 315, 5) * units.K, alpha=0.20, linewidths=0.8)
    skew.plot_mixing_lines(alpha=0.25, linewidths=0.8)

    skew.plot(obs["p_hpa"] * units.hPa, obs["t_c"] * units.degC, color="#d62728", lw=2.0, label="Obs T")
    obs_td_ok = np.isfinite(obs["td_c"])
    skew.plot(obs["p_hpa"][obs_td_ok] * units.hPa, obs["td_c"][obs_td_ok] * units.degC, color="#1f77b4", lw=2.0, label="Obs Td")

    skew.plot(meps["p_hpa"] * units.hPa, meps["t_c"] * units.degC, color="#d62728", ls="--", marker="o", ms=3.5, lw=1.8, label="MEPS T")
    meps_td_ok = np.isfinite(meps["td_c"])
    skew.plot(meps["p_hpa"][meps_td_ok] * units.hPa, meps["td_c"][meps_td_ok] * units.degC, color="#1f77b4", ls="--", marker="o", ms=3.5, lw=1.8, label="MEPS Td")

    obs_w_ok = np.isfinite(obs["u_ms"]) & np.isfinite(obs["v_ms"]) & (obs["p_hpa"] >= PLOT_TOP_HPA)
    if np.any(obs_w_ok):
        po, uo, vo = obs["p_hpa"][obs_w_ok], obs["u_ms"][obs_w_ok], obs["v_ms"][obs_w_ok]
        idx = thin_by_pressure(po, min_step_hpa=35.0)
        skew.plot_barbs(po[idx] * units.hPa, (uo[idx] * units("m/s")).to("knots"), (vo[idx] * units("m/s")).to("knots"),
                        xloc=1.03, x_clip_radius=0.22, y_clip_radius=0.08, barbcolor="#222222", length=6)

    meps_w_ok = np.isfinite(meps["u_ms"]) & np.isfinite(meps["v_ms"]) & (meps["p_hpa"] >= PLOT_TOP_HPA)
    if np.any(meps_w_ok):
        pm, um, vm = meps["p_hpa"][meps_w_ok], meps["u_ms"][meps_w_ok], meps["v_ms"][meps_w_ok]
        skew.plot_barbs(pm * units.hPa, (um * units("m/s")).to("knots"), (vm * units("m/s")).to("knots"),
                        xloc=1.12, x_clip_radius=0.22, y_clip_radius=0.08, barbcolor="#d95f02", length=6)

    t_sfc = obs["t_c"][0] if len(obs["t_c"]) else 0.0
    skew.ax.set_ylim(1050, PLOT_TOP_HPA)
    skew.ax.set_xlim(min(-40, np.floor(t_sfc - 30)), max(25, np.ceil(t_sfc + 15)))
    skew.ax.axvline(0, color="navy", linestyle=":", linewidth=1.0, alpha=0.6)

    obs_t0, obs_td0, obs_lcl_p, obs_espy = surface_lcl(obs)
    meps_t0, meps_td0, meps_lcl_p, meps_espy = surface_lcl(meps)
    summary = (
        f"Sfc Obs  : T={obs_t0:.1f}°C, Td={obs_td0:.1f}°C | LCL={obs_lcl_p:.0f} hPa (~{obs_espy:.0f} m AGL)\n"
        f"Sfc MEPS : T={meps_t0:.1f}°C, Td={meps_td0:.1f}°C | LCL={meps_lcl_p:.0f} hPa (~{meps_espy:.0f} m AGL)\n"
        f"Bias(M-O): ΔT={meps_t0 - obs_t0:+.1f}°C, ΔTd={meps_td0 - obs_td0:+.1f}°C, ΔLCL={meps_espy - obs_espy:+.0f} m"
    )
    skew.ax.text(0.02, 0.02, summary, transform=skew.ax.transAxes, fontsize=8.5, family="monospace",
                 va="bottom", bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.88, "edgecolor": "#bbbbbb"})

    skew.ax.set_xlabel("Temperature (°C)")
    skew.ax.set_ylabel("Pressure (hPa)")
    skew.ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.suptitle(
        f"Jokioinen Ilmala ({obs['id']}) — Obs {obs['nominal_time'].strftime('%Y-%m-%d %H:%MZ')} "
        f"vs. MEPS {meps['valid_time'].strftime('%Y-%m-%d %H:%MZ')}\n"
        f"Nearest 200x200 km MEPS cell: {meps['lat']:.3f}°N, {meps['lon']:.3f}°E",
        fontsize=11.5, y=0.955,
    )
    fig.text(0.08, 0.02, "Data: © Finnish Meteorological Institute (FMI Open Data), CC BY 4.0", fontsize=8, color="#555555")
    plt.savefig(output_png, dpi=150)
    print(f"Saved Skew-T comparison -> {output_png}")


def main() -> None:
    obs = fetch_latest_jokioinen_sounding(lookback_hours=36)
    check_meps_wfs_metadata()
    nc_path = fetch_meps_200km_grid(obs["nominal_time"], OUT_NC)
    meps = extract_meps_column(nc_path, obs["nominal_time"])
    plot_skewt_comparison(obs, meps, OUT_PNG)


if __name__ == "__main__":
    main()
```

*(Note: Fixed a minor bug from the inline snippet where curvilinear `grid_lon` indexed `[ix, ...]` instead of `[iy, ix]`.)*

---

## 6. Recommended Next Tasks (Backlog for Agent)

1. **[ ] Smoke-test `jokioinen_skewt_compare.py`:** Confirm `harmonie_scandinavia_pressure` NetCDF dims (~80 × 80 horizontal grid) and variable names on live FMI Open Data.
2. **[ ] Add Boundary-Layer Thermodynamics:** Compute MetPy surface-based parcel ascent, CAPE/CIN, convective boundary layer top ($z_i$), Buoyancy/Shear ($B/S$) ratio, and a **0–600 m winch-tow shear & thermal index**.
3. **[ ] 2D Spatial Maps from `meps_jokioinen_200km.nc`:** Plot side-by-side 200 × 200 km maps of LCL cloud base height, 10 m wind barbs, and low-level wind convergence covering Kiikala, Räyskälä, and Oripää.
4. **[ ] Bias Logger (`Parquet`):** Append daily 00Z/12Z Obs-vs-MEPS errors ($\Delta T$, $\Delta T_d$, $\Delta \text{LCL}$, $\Delta \text{wind}$) into a local Parquet dataset.
5. **[ ] Expand Upwind Context Box:** Split static high-res land-cover crop (200 × 200 km) from NWP download crop (400 × 400 km) to catch Gulf of Finland sea-breeze convergence lines entering the south edge.
6. **[ ] ML Bias Correction Prototype:** Download cropped daylight summer subsets from the **2020–2026 FMI MEPS Zarr archive** + FMI station observations and train a LightGBM residual model targeting $\Delta T_d$ / cloud-base error (correcting a 1.5°C dewpoint-depression bias trims ~188 m of cloud-base error).
7. **[ ] Multi-Model Divergence:** Add ICON-EU and ECMWF 0.1° columns to flag low-confidence forecast days.