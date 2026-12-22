"""CLI entry point for ThermalForecast v0.2 daily brief, verification, and IGC indexing."""

from __future__ import annotations

import argparse
import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd

from thermal_forecast.config import REPO_ROOT, core_box_bounds_epsg3067, load_config
from thermal_forecast.ingest.airspace import fetch_live_finland_notams
from thermal_forecast.ingest.aws import (
    fetch_aws_observations,
    fetch_regional_surface_state,
    verify_meps_against_aws,
)
from thermal_forecast.ingest.corine import fetch_or_load_corine_bowen
from thermal_forecast.ingest.ensemble import fetch_meps_ensemble_spread
from thermal_forecast.ingest.igc import build_igc_catalog, scan_igc_zips
from thermal_forecast.ingest.meps import (
    HYBRID_PARAMS,
    HYBRID_PRODUCER,
    HYBRID_QUERY,
    SURFACE_PARAMS,
    SURFACE_PRODUCER,
    discover_meps_runs,
    download_meps_crop,
    download_meps_daylight_forecast,
    extract_meps_profile,
    extract_site_surface_winds,
    select_daylight_forecast_date,
    select_forecast_origin,
)
from thermal_forecast.ingest.sounding import fetch_latest_jokioinen_sounding, iso_z
from thermal_forecast.ml.dataset import build_historical_soaring_dataset, extract_ml_features
from thermal_forecast.ml.meps_bias_trainer import train_meps_leadtime_bias_model
from thermal_forecast.ml.quantile_model import predict_quantiles, train_quantile_models
from thermal_forecast.ml.surface_bias import apply_surface_bias_to_fields, fit_surface_bias_offsets
from thermal_forecast.physics.grid2d import attach_ml_2d_fields, compute_2d_thermal_fields
from thermal_forecast.physics.thermo import (
    compute_profile_diagnostics,
    compute_soaring_metrics,
    compute_winch_score,
    winch_runway_components,
)
from thermal_forecast.replay import build_replay_fields
from thermal_forecast.verification.bias_logger import append_bias_record
from thermal_forecast.viz.maps import plot_spatial_summary
from thermal_forecast.viz.skewt import plot_skewt_comparison
from thermal_forecast.viz.thermal_map import build_thermal_map_html, summarize_site_daylight


def _run_igc_index(cfg, proc_dir: Path) -> None:
    zip_paths = sorted(REPO_ROOT.glob("archive_finland*.zip"))
    if not zip_paths:
        print("No archive_finland*.zip files found in repo root.")
        return
    out_pq = proc_dir / "igc_jokioinen_catalog.parquet"
    print(f"Indexing {len(zip_paths)} IGC archive(s) into {out_pq.relative_to(REPO_ROOT)} ...")
    summary = build_igc_catalog(zip_paths, cfg.core_box, out_pq)
    print(
        f"[IGC Catalog] Scanned {summary['total_scanned']} files -> "
        f"{summary['in_box_count']} takeoffs inside 200x200 km core box."
    )
    if summary["in_box_count"] > 0:
        print(f"  Dates       : {summary.get('date_min')} -> {summary.get('date_max')}")
        print(
            f"  Max Alt     : median={summary.get('median_max_alt_m', float('nan')):.0f} m, "
            f"P90={summary.get('p90_max_alt_m', float('nan')):.0f} m"
        )
        print(
            f"  30s Climb   : median P90={summary.get('median_climb_p90_ms', float('nan')):.2f} m/s, "
            f"P90={summary.get('p90_climb_p90_ms', float('nan')):.2f} m/s"
        )
        print(f"  Top Sites   : {summary.get('top_sites')}")


def index_igc_main() -> None:
    cfg = load_config()
    _run_igc_index(cfg, REPO_ROOT / "data" / "processed")


def _run_build_dataset(
    proc_dir: Path,
    max_days: int = 120,
    non_flying_days: int = 0,
    batch_limit: int = 45,
) -> None:
    igc_pq = proc_dir / "igc_jokioinen_catalog.parquet"
    if not igc_pq.exists():
        raise FileNotFoundError(f"{igc_pq} not found. Run --index-igc first.")
    out_pq = proc_dir / "historical_soaring_dataset.parquet"
    df = build_historical_soaring_dataset(
        igc_pq,
        out_pq,
        min_flights_per_day=5,
        max_days=max_days,
        non_flying_days=non_flying_days,
        batch_limit=batch_limit,
        workers=2,
    )
    print(f"[ML Dataset] Saved {len(df)} day(s) -> {out_pq.relative_to(REPO_ROOT)}")
    if not df.empty:
        print(f"  Years: {df['year'].value_counts().sort_index().to_dict()}")
        if "is_flyable" in df.columns:
            print(f"  Flyable split: {df['is_flyable'].value_counts().sort_index().to_dict()}")


def _run_train_ml(proc_dir: Path) -> None:
    ds_pq = proc_dir / "historical_soaring_dataset.parquet"
    if not ds_pq.exists():
        raise FileNotFoundError(f"{ds_pq} not found. Run --build-dataset first.")
    model_path = proc_dir / "models" / "thermal_quantile_lgbm.joblib"
    summary = train_quantile_models(ds_pq, model_path)
    print(f"[ML Training] Saved CQR LightGBM bundle -> {model_path.relative_to(REPO_ROOT)}")
    print(f"  Days: {summary['n_days']} | Years: {summary['years']}")
    for tkey, m in summary["metrics"].items():
        if tkey == "flyability":
            print(
                f"  Classifier 'flyability': n_pos={m['n_pos']}, n_neg={m['n_neg']}, "
                f"ROC-AUC={m['roc_auc']}, Brier={m['brier']}, Acc={m['accuracy']}"
            )
            print(f"    Top features: {m['top_features']}")
            continue
        print(
            f"  Target '{tkey}': MAE={m['mae_p50']}, RMSE={m['rmse_p50']}, "
            f"raw-cov={m['raw_coverage_80pct']} (w={m['raw_width_median']}), "
            f"CQR-cov={m['conformal_coverage_80pct']} (q=+{m['conformal_q']}, w={m['conformal_width_median']})"
        )
        if "physics_baseline_mae" in m:
            print(f"    Physics baseline (ML-LCL+elev): MAE={m['physics_baseline_mae']}, RMSE={m['physics_baseline_rmse']} (MAE gain={m['mae_gain_vs_baseline']:+.1f} m)")
        print(f"    Top features: {m['top_features']}")


def build_dataset_main() -> None:
    _run_build_dataset(REPO_ROOT / "data" / "processed")


def train_ml_main() -> None:
    _run_train_ml(REPO_ROOT / "data" / "processed")


def _run_daylight_forecast(
    cfg,
    raw_dir: Path,
    proc_dir: Path,
    out_dir: Path,
    explicit_date: str | None = None,
    step_min: int = 120,
    skip_ensemble: bool = False,
    force_refresh: bool = False,
    skip_aws: bool = False,
) -> None:
    fdate = select_daylight_forecast_date(explicit_date=explicit_date)
    origins = discover_meps_runs(HYBRID_QUERY)
    origin_time = origins[-1] if origins else None
    print(
        f"=== ThermalForecast v0.4 Daylight Forecast ===\n"
        f"Date: {fdate.isoformat()} (06:00Z-18:00Z, step={step_min} min)\n"
        f"MEPS origin: {iso_z(origin_time) if origin_time else 'latest'} (available: {[iso_z(o) for o in origins]})"
    )

    bl_levels = ",".join(str(i) for i in range(30, 66))
    hyb_nc = download_meps_daylight_forecast(
        producer=HYBRID_PRODUCER,
        params=HYBRID_PARAMS,
        origin_time=origin_time,
        forecast_date=fdate,
        box=cfg.core_box,
        out_dir=raw_dir,
        timestep_min=step_min,
        levels=bl_levels,
    )
    sfc_nc = download_meps_daylight_forecast(
        producer=SURFACE_PRODUCER,
        params=SURFACE_PARAMS,
        origin_time=origin_time,
        forecast_date=fdate,
        box=cfg.core_box,
        out_dir=raw_dir,
        timestep_min=step_min,
        force=force_refresh,
    )
    print(f"[Cache] Hybrid : {hyb_nc.name} ({hyb_nc.stat().st_size / 1024:.0f} KB)")
    print(f"[Cache] Surface: {sfc_nc.name} ({sfc_nc.stat().st_size / 1024:.0f} KB)")

    corine: dict[str, np.ndarray] | None = None
    try:
        corine = fetch_or_load_corine_bowen(cfg.core_box, REPO_ROOT / "data" / "static")
        print(
            f"[CORINE 2024] Bowen mean={float(np.mean(corine['bowen_2d'])):.2f} | "
            f"water={float(np.mean(corine['water_frac_2d'])*100):.1f}% | "
            f"peat={float(np.mean(corine['peat_frac_2d'])*100):.1f}% | "
            f"dry trigger={float(np.mean(corine['dry_trigger_frac_2d'])*100):.1f}%"
        )
    except Exception as exc:
        print(f"[CORINE 2024] Unavailable ({exc}); falling back to uniform Bowen ratio.")

    surf_state = {"snow_median_cm": None, "rain_7d_median_mm": None, "soil_bowen_mult": 1.0}
    if not skip_aws:
        surf_state = fetch_regional_surface_state(dt.datetime.now(dt.timezone.utc))
        print(
            f"[Surface State] Snow={surf_state['snow_median_cm']} cm | "
            f"7d Rain={surf_state['rain_7d_median_mm']} mm | "
            f"Soil Bowen×{surf_state['soil_bowen_mult']:.2f}"
        )

    fields_2d = compute_2d_thermal_fields(
        hyb_nc,
        sfc_nc,
        snow_cm=surf_state["snow_median_cm"],
        bowen_2d=corine["bowen_2d"] if corine else None,
        water_frac_2d=corine["water_frac_2d"] if corine else None,
        soil_bowen_mult=surf_state["soil_bowen_mult"],
        rain_7d_mm=surf_state["rain_7d_median_mm"],
    )
    bias_offsets = fit_surface_bias_offsets(proc_dir / "aws_bias_log.parquet")
    apply_surface_bias_to_fields(fields_2d, bias_offsets)
    if bias_offsets["n_obs"] > 0:
        print(
            f"[AWS Bias Corr] Applied from n={bias_offsets['n_obs']} obs: "
            f"ΔT={-bias_offsets['t2m_bias_c']:+.2f}°C, ΔTd={-bias_offsets['td2m_bias_c']:+.2f}°C, "
            f"ΔGust={-bias_offsets['gust_bias_ms']:+.2f} m/s"
        )

    ensemble_spread: dict[str, object] | None = None
    if not skip_ensemble:
        try:
            ensemble_spread = fetch_meps_ensemble_spread(
                fields_2d["valid_times"], cfg.radiosonde.lat, cfg.radiosonde.lon
            )
            confs = [fr["confidence"] for fr in ensemble_spread["frames"]]
            print(
                f"[Ensemble] {ensemble_spread['n_members']} members ({ensemble_spread['source_file']}) "
                f"confidence: {confs}"
            )
        except Exception as exc:
            print(f"[Ensemble] Unavailable ({exc}); continuing without spread.")

    mid_utc = dt.datetime.combine(fdate, dt.time(12, 0), tzinfo=dt.timezone.utc)
    meps_mid = extract_meps_profile(hyb_nc, sfc_nc, mid_utc, cfg.radiosonde.lat, cfg.radiosonde.lon)
    mid_diag = compute_profile_diagnostics(meps_mid)

    ml_forecast: dict[str, object] | None = None
    model_path = proc_dir / "models" / "thermal_quantile_lgbm.joblib"
    if model_path.exists():
        attach_ml_2d_fields(fields_2d, model_path)
        sfc_mid = meps_mid["surface"]
        feats = extract_ml_features(
            meps_mid,
            mid_diag,
            meps_mid["valid_time"],
            aws_extra={"cloud_pct": sfc_mid["total_cloud_pct"], "wind_gust_ms": sfc_mid["wind_gust_ms"]},
        )
        preds = predict_quantiles(model_path, feats)
        if preds is not None:
            sw_mid = float(sfc_mid.get("radiation_global_wm2", 0.0) or 0.0)
            if mid_diag["regime"] != "convective_day" and sw_mid < 80.0 and "flyability_prob" in preds:
                preds["flyability_prob"] = {"p10": 0.0, "p50": 0.0, "p90": 0.0}
            ml_forecast = {**preds, "regime": mid_diag["regime"]}

    live_notams = fetch_live_finland_notams(fdate, cache_dir=raw_dir)
    print(
        f"[Airspace/NOTAM] ais.fi: {live_notams.get('total_notams_parsed', 0)} NOTAMs -> "
        f"{live_notams.get('active_feature_count', 0)} active areas, "
        f"{live_notams.get('permanent_efp_count', 0)} H24 EFP, "
        f"{live_notams.get('notice_count', 0)} regional notices"
    )

    thermal_html = out_dir / "thermal_map.html"
    build_thermal_map_html(
        fields_2d=fields_2d,
        sites=cfg.sites,
        radiosonde_cfg=cfg.radiosonde,
        output_html=thermal_html,
        origin_time=origin_time,
        igc_parquet=proc_dir / "igc_jokioinen_catalog.parquet",
        shear_600m_ms=mid_diag["shear_600m_ms"],
        ml_forecast=ml_forecast,
        ensemble_spread=ensemble_spread,
        airspace_geojson=REPO_ROOT / "configs" / "airspace_finland.geojson",
        live_notams=live_notams,
    )

    print(f"\n[Daylight Summary — {fdate.isoformat()}, {len(fields_2d['valid_times'])} frames]")
    print("  ICAO | Name       | Peak w* | Peak zi | Peak LCL | MaxGust | Score | Window")
    from thermal_forecast.config import latlon_to_epsg3067
    from thermal_forecast.viz.thermal_map import _local_hhmm
    x_m, y_m = fields_2d["x_m"], fields_2d["y_m"]
    lbls = [_local_hhmm(t) for t in fields_2d["valid_times"]]
    for icao, site in cfg.sites.items():
        sx, sy = latlon_to_epsg3067(site.lat, site.lon)
        ix = int(np.argmin(np.abs(x_m - sx)))
        iy = int(np.argmin(np.abs(y_m - sy)))
        sframes = []
        for f in fields_2d["steps"]:
            rc = winch_runway_components(float(f["u10_ms"][iy, ix]), float(f["v10_ms"][iy, ix]), site.runways_deg)
            gust = float(f["wind_gust_ms"][iy, ix])
            score, status = compute_winch_score(rc["wind_speed_ms"], gust, rc["crosswind_ms"], mid_diag["shear_600m_ms"])
            sframes.append({
                "w_star_ms": float(f["w_star_ms"][iy, ix]),
                "zi_m": float(f["zi_m_agl"][iy, ix]),
                "lcl_m": float(f["lcl_m_agl"][iy, ix]),
                "wind_speed_ms": rc["wind_speed_ms"],
                "wind_gust_ms": gust,
                "score": score,
                "status": status,
            })
        s = summarize_site_daylight(sframes, lbls)
        print(
            f"  {icao} | {site.name:<10} | {s['peak_w_star_ms']:7.2f} | {s['peak_zi_m']:7.0f} | "
            f"{s['peak_lcl_m']:8.0f} | {s['max_gust_ms']:7.1f} | {s['best_score']:5.0f} | {s['flyable_window']}"
        )

    print(f"\n[Interactive Map] Saved -> {thermal_html.relative_to(REPO_ROOT)} ({thermal_html.stat().st_size / 1024:.0f} KB)")
    print(f"                  Open in browser: file:///{thermal_html.resolve().as_posix()}")


def forecast_main() -> None:
    cfg = load_config()
    _run_daylight_forecast(cfg, REPO_ROOT / "data" / "raw", REPO_ROOT / "data" / "processed", REPO_ROOT / "outputs")


def _run_replay(cfg, proc_dir: Path, out_dir: Path, date_str: str) -> None:
    print(f"=== ThermalForecast Historical XC-Day Replay: {date_str} ===")
    corine: dict[str, np.ndarray] | None = None
    try:
        corine = fetch_or_load_corine_bowen(cfg.core_box, REPO_ROOT / "data" / "static")
    except Exception as exc:
        print(f"[CORINE 2024] Unavailable ({exc}); using uniform Bowen ratio.")

    fields_2d, obs, obs_diag = build_replay_fields(date_str, cfg, corine=corine)
    model_path = proc_dir / "models" / "thermal_quantile_lgbm.joblib"
    ml_forecast: dict[str, object] | None = None
    if model_path.exists():
        attach_ml_2d_fields(fields_2d, model_path)
        obs_feats = extract_ml_features(obs, obs_diag, obs["nominal_time"])
        preds = predict_quantiles(model_path, obs_feats)
        if preds is not None:
            ml_forecast = {**preds, "regime": "convective_day"}

    out_html = out_dir / f"replay_{date_str.replace('-', '')}_thermal_map.html"
    build_thermal_map_html(
        fields_2d=fields_2d,
        sites=cfg.sites,
        radiosonde_cfg=cfg.radiosonde,
        output_html=out_html,
        origin_time=None,
        igc_parquet=proc_dir / "igc_jokioinen_catalog.parquet",
        shear_600m_ms=obs_diag["shear_600m_ms"],
        ml_forecast=ml_forecast,
        airspace_geojson=REPO_ROOT / "configs" / "airspace_finland.geojson",
    )

    peak_w = max(float(np.nanmax(f["w_star_ms"])) for f in fields_2d["steps"])
    peak_zi = max(float(np.nanmax(f["zi_m_agl"])) for f in fields_2d["steps"])
    print(
        f"[Replay Physics] 12Z ML-LCL={obs_diag['mllcl_m_agl']:.0f} m AGL "
        f"({obs_diag['mllcl_m_agl'] + obs['sfc_elev_m']:.0f} m MSL) | "
        f"Peak w*={peak_w:.2f} m/s | Peak zi={peak_zi:.0f} m AGL | Shear600={obs_diag['shear_600m_ms']:.1f} m/s"
    )
    if ml_forecast is not None:
        tt = ml_forecast["thermal_top_m"]
        cl = ml_forecast["pg_climb_ms"]
        print(
            f"[Replay CQR ML]  Top P10/P50/P90={tt['p10']:.0f}/{tt['p50']:.0f}/{tt['p90']:.0f} m MSL | "
            f"Climb={cl['p10']:.2f}/{cl['p50']:.2f}/{cl['p90']:.2f} m/s"
        )

    igc_pq = proc_dir / "igc_jokioinen_catalog.parquet"
    if igc_pq.exists():
        df = pd.read_parquet(igc_pq)
        day_df = df[df["date"] == date_str]
        if not day_df.empty:
            print(
                f"[IGC Truth]      {len(day_df)} flight(s) on {date_str} | "
                f"P90 max alt={day_df['max_alt_m'].quantile(0.9):.0f} m MSL (max {day_df['max_alt_m'].max():.0f} m) | "
                f"Median P90 climb={day_df['climb_p90_ms'].median():.2f} m/s"
            )
    print(f"[Replay Map]     Saved -> {out_html.relative_to(REPO_ROOT)} ({out_html.stat().st_size / 1024:.0f} KB)")
    print(f"                 Open in browser: file:///{out_html.resolve().as_posix()}")


def _print_igc_summary(cfg, proc_dir: Path) -> None:
    cat_path = proc_dir / "igc_jokioinen_catalog.parquet"
    if cat_path.exists():
        df = pd.read_parquet(cat_path)
        print(f"\n[IGC Catalog] {len(df)} flights in {cat_path.relative_to(REPO_ROOT)}")
        if not df.empty:
            climbs = df["climb_p90_ms"].dropna()
            print(
                f"  Dates: {df['date'].dropna().min()} -> {df['date'].dropna().max()} | "
                f"Median max alt: {df['max_alt_m'].dropna().median():.0f} m | "
                f"Median P90 climb: {climbs.median() if not climbs.empty else float('nan'):.2f} m/s"
            )
            print(f"  Top sites: {df['site'].replace('', '(unnamed)').value_counts().head(5).to_dict()}")
        return

    sample_zip = REPO_ROOT / "archive_finland2022-2026.1.zip"
    if sample_zip.exists():
        igc_df, scanned = scan_igc_zips([sample_zip], cfg.core_box, max_files_per_zip=200)
        print(
            f"\n[IGC Smoke Sample] Scanned {scanned} files of {sample_zip.name}: "
            f"{len(igc_df)} takeoff(s) inside core box. (Run with --index-igc for full catalog.)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="ThermalForecast v0.2 CLI")
    parser.add_argument("--forecast", action="store_true", help="Download a full daylight (06Z-18Z) forecast and build interactive map with site meteograms")
    parser.add_argument("--force-refresh", action="store_true", help="Force re-download of cached MEPS surface NetCDF for --forecast")
    parser.add_argument("--replay", type=str, default=None, help="Replay a historical convective day YYYY-MM-DD from FMI sounding + AWS + IGC")
    parser.add_argument("--date", type=str, default=None, help="Forecast date YYYY-MM-DD for --forecast")
    parser.add_argument("--step-min", type=int, default=120, help="Time step in minutes for --forecast (default 120)")
    parser.add_argument("--index-igc", action="store_true", help="Index all IGC zip archives to Parquet and exit")
    parser.add_argument("--build-dataset", action="store_true", help="Build historical soaring ML training dataset from IGC + FMI 12Z soundings")
    parser.add_argument("--max-days", type=int, default=120, help="Max flying days in dataset for --build-dataset")
    parser.add_argument("--non-flying-days", type=int, default=0, help="Sample Apr-Sep 0-flight days for flyability classifier")
    parser.add_argument("--batch-limit", type=int, default=0, help="Max new days fetched per --build-dataset invocation (0=all, auto-paced)")
    parser.add_argument("--train-ml", action="store_true", help="Train Quantile LightGBM models with LOYO CV")
    parser.add_argument("--train-meps-bias", action="store_true", help="Train MEPS lead-time residual bias model from non-leaky Jokioinen logs")
    parser.add_argument("--upwind", action="store_true", help="Also download/cache the 400x400 km upwind surface crop")
    parser.add_argument("--skip-aws", action="store_true", help="Skip live multi-station FMI AWS verification")
    parser.add_argument("--skip-ensemble", action="store_true", help="Skip MET Norway THREDDS 30-member ensemble spread fetch")
    parser.add_argument("--forecast-hours", type=int, default=0, help="Download a multi-hour forecast window (using hybrid levels 30-65) for map time scrubbing")
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = REPO_ROOT / "data" / "raw"
    proc_dir = REPO_ROOT / "data" / "processed"
    out_dir = REPO_ROOT / "outputs"

    if args.replay:
        _run_replay(cfg, proc_dir, out_dir, args.replay)
        return
    if args.forecast:
        _run_daylight_forecast(
            cfg,
            raw_dir,
            proc_dir,
            out_dir,
            explicit_date=args.date,
            step_min=args.step_min,
            skip_ensemble=args.skip_ensemble,
            force_refresh=args.force_refresh,
            skip_aws=args.skip_aws,
        )
        return
    if args.train_meps_bias:
        res = train_meps_leadtime_bias_model(
            proc_dir / "jokioinen_bias_log.parquet",
            proc_dir / "models" / "meps_bias_lgbm.joblib",
        )
        print(f"[MEPS Bias Trainer] {res}")
        return
    if args.index_igc:
        _run_igc_index(cfg, proc_dir)
        return
    if args.build_dataset:
        _run_build_dataset(
            proc_dir,
            max_days=args.max_days,
            non_flying_days=args.non_flying_days,
            batch_limit=args.batch_limit,
        )
        return
    if args.train_ml:
        _run_train_ml(proc_dir)
        return

    print(
        f"=== ThermalForecast v0.3 ===\n"
        f"Core box ({cfg.crs}): center=({cfg.core_box.center_lat:.2f}N, {cfg.core_box.center_lon:.2f}E) "
        f"{int(cfg.core_box.width_km)}x{int(cfg.core_box.height_km)} km"
    )

    # 1. Latest Jokioinen sounding
    obs = fetch_latest_jokioinen_sounding(
        place=cfg.radiosonde.name,
        lookback_hours=36,
        sfc_elev_m=cfg.radiosonde.elev_m,
    )
    est_tag = " (estimated -45 min)" if obs["launch_time_estimated"] else ""
    print(
        f"\n[Sounding] {obs['name']} (id={obs['id']}) "
        f"nominal={iso_z(obs['nominal_time'])}, launch={iso_z(obs['launch_time'])}{est_tag}, "
        f"{len(obs['p_hpa'])} levels ({obs['p_hpa'][0]:.0f} -> {obs['p_hpa'][-1]:.0f} hPa)"
    )

    # 2. Discover MEPS runs & select non-leaky origin
    origins = discover_meps_runs(HYBRID_QUERY)
    origin_time, is_leakage = select_forecast_origin(origins, obs["launch_time"], min_lead_hours=3)
    print(
        f"[MEPS Runs] Available origins: {[iso_z(o) for o in origins]}\n"
        f"            Selected origin: {iso_z(origin_time) if origin_time else 'latest'} "
        f"(is_leakage={is_leakage})"
    )

    # 3. Download & cache hybrid + surface EPSG:3067 NetCDF crops
    hyb_nc = download_meps_crop(
        producer=HYBRID_PRODUCER,
        params=HYBRID_PARAMS,
        origin_time=origin_time,
        target_time_utc=obs["launch_time"],
        box=cfg.core_box,
        out_dir=raw_dir,
    )
    sfc_nc = download_meps_crop(
        producer=SURFACE_PRODUCER,
        params=SURFACE_PARAMS,
        origin_time=origin_time,
        target_time_utc=obs["launch_time"],
        box=cfg.core_box,
        out_dir=raw_dir,
    )
    print(f"[Cache] Hybrid : {hyb_nc.name} ({hyb_nc.stat().st_size / 1024:.0f} KB)")
    print(f"[Cache] Surface: {sfc_nc.name} ({sfc_nc.stat().st_size / 1024:.0f} KB)")

    if args.upwind:
        up_nc = download_meps_crop(
            producer=SURFACE_PRODUCER,
            params=SURFACE_PARAMS,
            origin_time=origin_time,
            target_time_utc=obs["launch_time"],
            box=cfg.upwind_box,
            out_dir=raw_dir,
        )
        print(f"[Cache] Upwind : {up_nc.name} ({up_nc.stat().st_size / 1024:.0f} KB)")

    # 4. Extract anchored profile
    meps = extract_meps_profile(
        hyb_nc, sfc_nc, obs["launch_time"], cfg.radiosonde.lat, cfg.radiosonde.lon
    )
    gm = meps["grid_meta"]
    lead_hours = (
        (meps["valid_time"] - origin_time).total_seconds() / 3600.0 if origin_time else None
    )

    # 5. Multi-station AWS verification (also yields median snow depth for Bowen ratio)
    snow_median_cm: float | None = None
    aws_summary: dict[str, object] = {}
    if not args.skip_aws:
        aws_df = fetch_aws_observations(meps["valid_time"], window_hours=2)
        if not aws_df.empty:
            aws_pq = proc_dir / "aws_bias_log.parquet"
            ver_df = verify_meps_against_aws(
                sfc_nc, aws_df, origin_time, meps["valid_time"], out_parquet=aws_pq
            )
            snow_vals = ver_df["snow_depth_cm"].dropna()
            snow_vals = snow_vals[snow_vals >= 0.0]
            if not snow_vals.empty:
                snow_median_cm = float(snow_vals.median())

            def _pair(col: str) -> tuple[float | None, float | None]:
                s = ver_df[col].dropna()
                if s.empty:
                    return (None, None)
                return (float(s.mean()), math.sqrt(float((s**2).mean())))

            def _stats(col: str) -> str:
                s = ver_df[col].dropna()
                if s.empty:
                    return "n/a"
                return f"bias={s.mean():+.2f}, RMSE={math.sqrt(float((s**2).mean())):.2f} (n={len(s)})"

            t_b, t_r = _pair("bias_t_c")
            td_b, _ = _pair("bias_td_c")
            w_b, _ = _pair("bias_wind_ms")
            g_b, _ = _pair("bias_gust_ms")
            aws_summary = {
                "station_count": int(len(ver_df)),
                "obs_time_utc": str(aws_df["obs_time_utc"].iloc[0]),
                "t_bias": t_b,
                "t_rmse": t_r,
                "td_bias": td_b,
                "wind_bias": w_b,
                "gust_bias": g_b,
                "snow_cm": snow_median_cm,
            }

            print(
                f"\n[AWS Verification] {len(ver_df)} stations @ {aws_df['obs_time_utc'].iloc[0]} -> {aws_pq.relative_to(REPO_ROOT)}\n"
                f"  T2m (°C)   : {_stats('bias_t_c')}\n"
                f"  Td2m (°C)  : {_stats('bias_td_c')}\n"
                f"  Wind (m/s) : {_stats('bias_wind_ms')}\n"
                f"  Gust (m/s) : {_stats('bias_gust_ms')}\n"
                f"  Snow depth : {f'{snow_median_cm:.1f} cm median (n={len(snow_vals)})' if snow_median_cm is not None else 'n/a'}"
            )
        else:
            print("\n[AWS Verification] No valid AWS observations returned in window.")

    # 6. Thermodynamics & soaring metrics
    obs_diag = compute_profile_diagnostics(obs)
    meps_diag = compute_profile_diagnostics(meps)
    sfc = meps["surface"]
    soar = compute_soaring_metrics(meps_diag, sfc, snow_cm=snow_median_cm)

    print(
        f"\n[Jokioinen Comparison] regime={meps_diag['regime']}, valid={iso_z(meps['valid_time'])}, "
        f"lead={f'{lead_hours:+.1f}h' if lead_hours is not None else 'n/a'}, "
        f"dx={gm['dx_m']:.0f} m\n"
        f"  Metric              |     Obs |    MEPS |   M - O\n"
        f"  --------------------+---------+---------+---------\n"
        f"  Sfc T (°C)          | {obs_diag['sfc_t_c']:7.1f} | {meps_diag['sfc_t_c']:7.1f} | {meps_diag['sfc_t_c']-obs_diag['sfc_t_c']:+7.1f}\n"
        f"  Sfc Td (°C)         | {obs_diag['sfc_td_c']:7.1f} | {meps_diag['sfc_td_c']:7.1f} | {meps_diag['sfc_td_c']-obs_diag['sfc_td_c']:+7.1f}\n"
        f"  SB-LCL (m AGL)      | {obs_diag['sblcl_m_agl']:7.0f} | {meps_diag['sblcl_m_agl']:7.0f} | {meps_diag['sblcl_m_agl']-obs_diag['sblcl_m_agl']:+7.0f}\n"
        f"  ML-LCL (m AGL)      | {obs_diag['mllcl_m_agl']:7.0f} | {meps_diag['mllcl_m_agl']:7.0f} | {meps_diag['mllcl_m_agl']-obs_diag['mllcl_m_agl']:+7.0f}\n"
        f"  CCL (m AGL)         | {obs_diag['ccl_m_agl']:7.0f} | {meps_diag['ccl_m_agl']:7.0f} | {meps_diag['ccl_m_agl']-obs_diag['ccl_m_agl']:+7.0f}\n"
        f"  Trigger T (°C)      | {obs_diag['trigger_temp_c']:7.1f} | {meps_diag['trigger_temp_c']:7.1f} | {meps_diag['trigger_temp_c']-obs_diag['trigger_temp_c']:+7.1f}\n"
        f"  Dry zi (m AGL)      | {obs_diag['zi_m_agl']:7.0f} | {meps_diag['zi_m_agl']:7.0f} | {meps_diag['zi_m_agl']-obs_diag['zi_m_agl']:+7.0f}\n"
        f"  ML-CAPE (J/kg)      | {obs_diag['cape_jkg']:7.0f} | {meps_diag['cape_jkg']:7.0f} | {meps_diag['cape_jkg']-obs_diag['cape_jkg']:+7.0f}\n"
        f"  0-600m Shear (m/s)  | {obs_diag['shear_600m_ms']:7.1f} | {meps_diag['shear_600m_ms']:7.1f} | {meps_diag['shear_600m_ms']-obs_diag['shear_600m_ms']:+7.1f}\n"
        f"  0-600m Turn (deg)   | {obs_diag['dir_shear_600m_deg']:7.0f} | {meps_diag['dir_shear_600m_deg']:7.0f} | {meps_diag['dir_shear_600m_deg']-obs_diag['dir_shear_600m_deg']:+7.0f}\n"
        f"\n[Soaring Physics (MEPS)]\n"
        f"  Bowen={soar['effective_bowen_ratio']:.2f} | H={soar['sensible_heat_wm2']:.0f} W/m² | "
        f"SW={sfc['radiation_global_wm2']:.0f} W/m² | Cloud L/M/H/T={sfc['low_cloud_pct']:.0f}/{sfc['mid_cloud_pct']:.0f}/{sfc['high_cloud_pct']:.0f}/{sfc['total_cloud_pct']:.0f}%\n"
        f"  w*={soar['w_star_ms']:.2f} m/s | PG climb={soar['pg_climb_ms']:.2f} m/s | "
        f"Shading={soar['shading_factor']:.2f} | B/S={soar['bs_ratio']:.2f}"
    )

    # 7. Winch-tow airfield table
    site_winds = extract_site_surface_winds(sfc_nc, obs["launch_time"], cfg.sites)
    print("\n[Winch-Tow Airfield Table]")
    print("  ICAO | Name       |  Spd | Gust | GustF | Dir | Rwy | Head | Xwind | Score | Status")
    for icao, site in cfg.sites.items():
        w = site_winds[icao]
        rc = winch_runway_components(w["u10_ms"], w["v10_ms"], site.runways_deg)
        gust_f = (
            max(0.0, w["wind_gust_ms"] - rc["wind_speed_ms"])
            if (np.isfinite(w["wind_gust_ms"]) and np.isfinite(rc["wind_speed_ms"]))
            else float("nan")
        )
        score, status = compute_winch_score(
            rc["wind_speed_ms"], w["wind_gust_ms"], rc["crosswind_ms"], meps_diag["shear_600m_ms"]
        )
        print(
            f"  {icao} | {site.name:<10} | {rc['wind_speed_ms']:4.1f} | {w['wind_gust_ms']:4.1f} | "
            f"{gust_f:5.1f} | {rc['wind_dir_deg']:3.0f} | {rc['best_runway']:03d} | "
            f"{rc['headwind_ms']:4.1f} | {rc['crosswind_ms']:5.1f} | {score:5.0f} | {status}"
        )

    # 7b. Optional ML quantile inference (if trained model exists)
    model_path = proc_dir / "models" / "thermal_quantile_lgbm.joblib"
    ml_forecast: dict[str, object] | None = None
    if model_path.exists():
        live_feats = extract_ml_features(
            meps,
            meps_diag,
            meps["valid_time"],
            aws_extra={
                "cloud_pct": sfc["total_cloud_pct"],
                "wind_gust_ms": sfc["wind_gust_ms"],
                "snow_depth_cm": snow_median_cm if snow_median_cm is not None else float("nan"),
            },
        )
        preds = predict_quantiles(model_path, live_feats)
        if preds is not None:
            ml_forecast = {**preds, "regime": meps_diag["regime"]}
            tt = preds["thermal_top_m"]
            cl = preds["pg_climb_ms"]
            ood = " [OOD: trained on Apr-Sep flying days]" if meps_diag["regime"] != "convective_day" else ""
            fly_txt = (
                f"\n  Flyability Prob           : {preds['flyability_prob']['p50'] * 100:.0f}%"
                if "flyability_prob" in preds
                else ""
            )
            print(
                f"\n[ML Quantile Forecast (LOYO-validated)]{ood}\n"
                f"  Thermal Top (P10/P50/P90) : {tt['p10']:.0f} / {tt['p50']:.0f} / {tt['p90']:.0f} m MSL\n"
                f"  P90 Climb   (P10/P50/P90) : {cl['p10']:.2f} / {cl['p50']:.2f} / {cl['p90']:.2f} m/s{fly_txt}"
            )

    # 8. Append Jokioinen bias log
    parquet_path = proc_dir / "jokioinen_bias_log.parquet"
    record = {
        "logged_at_utc": iso_z(dt.datetime.now(dt.timezone.utc)),
        "origin_time_utc": iso_z(origin_time) if origin_time else "unknown",
        "valid_time_utc": iso_z(meps["valid_time"]),
        "obs_nominal_utc": iso_z(obs["nominal_time"]),
        "obs_launch_utc": iso_z(obs["launch_time"]),
        "lead_time_h": round(lead_hours, 2) if lead_hours is not None else float("nan"),
        "is_leakage": bool(is_leakage),
        "regime": meps_diag["regime"],
        "obs_sfc_t_c": obs_diag["sfc_t_c"],
        "meps_sfc_t_c": meps_diag["sfc_t_c"],
        "bias_t_c": meps_diag["sfc_t_c"] - obs_diag["sfc_t_c"],
        "obs_sfc_td_c": obs_diag["sfc_td_c"],
        "meps_sfc_td_c": meps_diag["sfc_td_c"],
        "bias_td_c": meps_diag["sfc_td_c"] - obs_diag["sfc_td_c"],
        "obs_sblcl_m": obs_diag["sblcl_m_agl"],
        "meps_sblcl_m": meps_diag["sblcl_m_agl"],
        "obs_mllcl_m": obs_diag["mllcl_m_agl"],
        "meps_mllcl_m": meps_diag["mllcl_m_agl"],
        "bias_mllcl_m": meps_diag["mllcl_m_agl"] - obs_diag["mllcl_m_agl"],
        "obs_zi_m": obs_diag["zi_m_agl"],
        "meps_zi_m": meps_diag["zi_m_agl"],
        "obs_shear_600m_ms": obs_diag["shear_600m_ms"],
        "meps_shear_600m_ms": meps_diag["shear_600m_ms"],
        "meps_w_star_ms": soar["w_star_ms"],
        "meps_pg_climb_ms": soar["pg_climb_ms"],
        "meps_shading_factor": soar["shading_factor"],
        "meps_total_cloud_pct": sfc["total_cloud_pct"],
        "meps_radiation_global_wm2": sfc["radiation_global_wm2"],
        "meps_sfc_wind_ms": math.hypot(sfc["u10_ms"], sfc["v10_ms"])
        if (math.isfinite(sfc["u10_ms"]) and math.isfinite(sfc["v10_ms"]))
        else float("nan"),
        "meps_wind_gust_ms": sfc["wind_gust_ms"],
        "aws_snow_median_cm": snow_median_cm if snow_median_cm is not None else float("nan"),
    }
    df_log = append_bias_record(parquet_path, record)
    print(f"\n[Bias Log] Saved {len(df_log)} row(s) -> {parquet_path.relative_to(REPO_ROOT)}")

    # 9. Skew-T, 2D spatial map, and interactive Leaflet thermal map
    valid_tag = meps["valid_time"].strftime("%Y%m%dT%HZ")
    init_tag = origin_time.strftime("%Y%m%dT%HZ") if origin_time else "latest"
    skewt_png = out_dir / f"jokioinen_skewt_init{init_tag}_valid{valid_tag}.png"
    plot_skewt_comparison(
        obs=obs,
        meps=meps,
        obs_diag=obs_diag,
        meps_diag=meps_diag,
        output_png=skewt_png,
        origin_time=origin_time,
        lead_hours=lead_hours,
        is_leakage=is_leakage,
    )
    spatial_png = out_dir / f"meps_spatial_init{init_tag}_valid{valid_tag}.png"
    plot_spatial_summary(
        surface_nc=sfc_nc,
        sites=cfg.sites,
        radiosonde_lat=cfg.radiosonde.lat,
        radiosonde_lon=cfg.radiosonde.lon,
        target_time_utc=meps["valid_time"],
        output_png=spatial_png,
        origin_time=origin_time,
    )

    map_hyb_nc, map_sfc_nc = hyb_nc, sfc_nc
    if args.forecast_hours > 0 and origin_time is not None:
        bl_levels = ",".join(str(i) for i in range(30, 66))
        map_target = origin_time + dt.timedelta(hours=args.forecast_hours // 2)
        map_hyb_nc = download_meps_crop(
            producer=HYBRID_PRODUCER,
            params=HYBRID_PARAMS,
            origin_time=origin_time,
            target_time_utc=map_target,
            box=cfg.core_box,
            out_dir=raw_dir,
            levels=bl_levels,
        )
        map_sfc_nc = download_meps_crop(
            producer=SURFACE_PRODUCER,
            params=SURFACE_PARAMS,
            origin_time=origin_time,
            target_time_utc=map_target,
            box=cfg.core_box,
            out_dir=raw_dir,
        )

    corine: dict[str, np.ndarray] | None = None
    try:
        corine = fetch_or_load_corine_bowen(cfg.core_box, REPO_ROOT / "data" / "static")
    except Exception:
        pass

    fields_2d = compute_2d_thermal_fields(
        map_hyb_nc,
        map_sfc_nc,
        snow_cm=snow_median_cm,
        bowen_2d=corine["bowen_2d"] if corine else None,
        water_frac_2d=corine["water_frac_2d"] if corine else None,
    )
    if model_path.exists():
        attach_ml_2d_fields(fields_2d, model_path)
    bias_offsets = fit_surface_bias_offsets(proc_dir / "aws_bias_log.parquet")
    apply_surface_bias_to_fields(fields_2d, bias_offsets)

    ensemble_spread: dict[str, object] | None = None
    if not args.skip_ensemble:
        try:
            ensemble_spread = fetch_meps_ensemble_spread(
                fields_2d["valid_times"], cfg.radiosonde.lat, cfg.radiosonde.lon
            )
            print(
                f"[Ensemble] {ensemble_spread['n_members']} members "
                f"confidence: {[fr['confidence'] for fr in ensemble_spread['frames']]}"
            )
        except Exception as exc:
            print(f"[Ensemble] Unavailable ({exc}).")
    thermal_html = out_dir / "thermal_map.html"
    build_thermal_map_html(
        fields_2d=fields_2d,
        sites=cfg.sites,
        radiosonde_cfg=cfg.radiosonde,
        output_html=thermal_html,
        origin_time=origin_time,
        skewt_png=skewt_png,
        aws_summary=aws_summary,
        igc_parquet=proc_dir / "igc_jokioinen_catalog.parquet",
        shear_600m_ms=meps_diag["shear_600m_ms"],
        ml_forecast=ml_forecast,
        ensemble_spread=ensemble_spread,
        airspace_geojson=REPO_ROOT / "configs" / "airspace_finland.geojson",
    )
    print(f"[Plots] Skew-T  -> {skewt_png.relative_to(REPO_ROOT)}")
    print(f"        Spatial -> {spatial_png.relative_to(REPO_ROOT)}")
    print(f"[Interactive Map] Saved -> {thermal_html.relative_to(REPO_ROOT)} ({thermal_html.stat().st_size / 1024:.0f} KB)")
    print(f"                  Open in browser: file:///{thermal_html.resolve().as_posix()}")

    # 10. IGC summary
    _print_igc_summary(cfg, proc_dir)


if __name__ == "__main__":
    main()
