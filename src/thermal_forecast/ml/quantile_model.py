"""Conformalized Quantile LightGBM trainer & batch 2D inference with LOYO CV."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from thermal_forecast.ml.dataset import FEATURE_COLS

TARGETS: dict[str, str] = {
    "thermal_top_m": "igc_p90_max_alt_m",
    "pg_climb_ms": "igc_median_climb_p90_ms",
}
QUANTILES: tuple[float, float, float] = (0.10, 0.50, 0.90)
TARGET_COVERAGE = 0.80


def _new_lgbm(alpha: float) -> LGBMRegressor:
    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=120,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        min_child_samples=8,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
    )


def _non_crossing(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
    return np.maximum(0.0, stacked[0]), np.maximum(0.0, stacked[1]), np.maximum(0.0, stacked[2])


def _new_lgbm_clf() -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        num_leaves=10,
        min_child_samples=8,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
    )


def _conformal_quantile(scores: np.ndarray, alpha: float = 1.0 - TARGET_COVERAGE) -> float:
    """Finite-sample split-conformal quantile of CQR nonconformity scores."""
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return 0.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(s, level))


def train_quantile_models(
    dataset_parquet: Path,
    model_out_path: Path,
    metrics_out_path: Path | None = None,
) -> dict[str, Any]:
    """Train CQR P10/P50/P90 LightGBM models with strict Leave-One-Year-Out CV."""
    df = pd.read_parquet(dataset_parquet)
    if df.empty:
        raise ValueError(f"Training dataset {dataset_parquet} is empty.")

    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    models: dict[str, dict[float, LGBMRegressor]] = {}
    conformal_q_map: dict[str, float] = {}
    metrics: dict[str, Any] = {}
    years = sorted(int(y) for y in df["year"].dropna().unique())
    if len(years) < 2:
        raise ValueError(f"Need at least 2 unique years for LOYO CV, got {years}.")

    for target_key, target_col in TARGETS.items():
        sub = df.dropna(subset=[target_col]).reset_index(drop=True)
        X = sub[feature_cols].astype(float)
        y = sub[target_col].astype(float).to_numpy()
        y_years = sub["year"].astype(int).to_numpy()

        oof = {q: np.full(len(sub), np.nan, dtype=float) for q in QUANTILES}
        for yr in years:
            val_mask = y_years == yr
            trn_mask = ~val_mask
            if not np.any(val_mask) or np.count_nonzero(trn_mask) < 12:
                continue
            for q in QUANTILES:
                m = _new_lgbm(q)
                m.fit(X.iloc[trn_mask], y[trn_mask])
                oof[q][val_mask] = m.predict(X.iloc[val_mask])

        ok = np.isfinite(oof[0.50])
        p10, p50, p90 = _non_crossing(oof[0.10][ok], oof[0.50][ok], oof[0.90][ok])
        y_ok = y[ok]
        yr_ok = y_years[ok]
        err = p50 - y_ok
        mae = float(np.mean(np.abs(err)))
        rmse = float(math.sqrt(float(np.mean(err**2))))
        raw_cov80 = float(np.mean((y_ok >= p10) & (y_ok <= p90)))
        raw_width_med = float(np.median(p90 - p10))

        # CQR nonconformity scores + leave-one-year-out conformalized coverage check
        scores = np.maximum(p10 - y_ok, y_ok - p90)
        cqr_hits: list[bool] = []
        cqr_widths: list[float] = []
        for yr in sorted(np.unique(yr_ok)):
            vm = yr_ok == yr
            tm = ~vm
            if np.count_nonzero(tm) < 5:
                continue
            q_fold = _conformal_quantile(scores[tm])
            lo_c, _, hi_c = _non_crossing(p10[vm] - q_fold, p50[vm], p90[vm] + q_fold)
            cqr_hits.extend(((y_ok[vm] >= lo_c) & (y_ok[vm] <= hi_c)).tolist())
            cqr_widths.extend((hi_c - lo_c).tolist())

        conf_q = _conformal_quantile(scores)
        conformal_q_map[target_key] = conf_q
        conf_cov80 = float(np.mean(cqr_hits)) if cqr_hits else raw_cov80
        conf_width_med = float(np.median(cqr_widths)) if cqr_widths else raw_width_med

        t_metrics: dict[str, Any] = {
            "n_samples": int(len(sub)),
            "n_oof": int(np.count_nonzero(ok)),
            "mae_p50": round(mae, 3),
            "rmse_p50": round(rmse, 3),
            "raw_coverage_80pct": round(raw_cov80, 3),
            "raw_width_median": round(raw_width_med, 3),
            "conformal_q": round(conf_q, 3),
            "conformal_coverage_80pct": round(conf_cov80, 3),
            "conformal_width_median": round(conf_width_med, 3),
        }

        if target_key == "thermal_top_m" and "mllcl_m_agl" in sub.columns:
            base = sub["mllcl_m_agl"].astype(float).to_numpy()[ok] + 104.0
            b_ok = np.isfinite(base)
            if np.any(b_ok):
                b_err = base[b_ok] - y_ok[b_ok]
                t_metrics["physics_baseline_mae"] = round(float(np.mean(np.abs(b_err))), 1)
                t_metrics["physics_baseline_rmse"] = round(float(math.sqrt(float(np.mean(b_err**2)))), 1)
                t_metrics["mae_gain_vs_baseline"] = round(t_metrics["physics_baseline_mae"] - mae, 1)

        target_models: dict[float, LGBMRegressor] = {}
        for q in QUANTILES:
            m_full = _new_lgbm(q)
            m_full.fit(X, y)
            target_models[q] = m_full
        models[target_key] = target_models

        imps = target_models[0.50].feature_importances_
        top_idx = np.argsort(imps)[::-1][:8]
        t_metrics["top_features"] = {feature_cols[i]: int(imps[i]) for i in top_idx if imps[i] > 0}
        metrics[target_key] = t_metrics

    # Optional flyability probability classifier (is_flyable: 1=soaring day, 0=non-flying Apr-Sep day)
    flyability_model: LGBMClassifier | None = None
    if "is_flyable" in df.columns:
        clf_df = df.dropna(subset=["is_flyable"]).reset_index(drop=True)
        y_clf = clf_df["is_flyable"].astype(int).to_numpy()
        yr_clf = clf_df["year"].astype(int).to_numpy()
        if np.count_nonzero(y_clf == 1) >= 10 and np.count_nonzero(y_clf == 0) >= 10 and len(np.unique(yr_clf)) >= 2:
            X_clf = clf_df[feature_cols].astype(float)
            oof_prob = np.full(len(clf_df), np.nan, dtype=float)
            for yr in sorted(np.unique(yr_clf)):
                vm = yr_clf == yr
                tm = ~vm
                if not np.any(vm) or len(np.unique(y_clf[tm])) < 2:
                    continue
                clf = _new_lgbm_clf()
                clf.fit(X_clf.iloc[tm], y_clf[tm])
                oof_prob[vm] = clf.predict_proba(X_clf.iloc[vm])[:, 1]
            ok_c = np.isfinite(oof_prob)
            if np.any(ok_c) and len(np.unique(y_clf[ok_c])) == 2:
                roc = float(roc_auc_score(y_clf[ok_c], oof_prob[ok_c]))
                brier = float(brier_score_loss(y_clf[ok_c], oof_prob[ok_c]))
                acc = float(accuracy_score(y_clf[ok_c], (oof_prob[ok_c] >= 0.5).astype(int)))
            else:
                roc, brier, acc = float("nan"), float("nan"), float("nan")

            flyability_model = _new_lgbm_clf()
            flyability_model.fit(X_clf, y_clf)
            imps_c = flyability_model.feature_importances_
            top_c = np.argsort(imps_c)[::-1][:8]
            metrics["flyability"] = {
                "n_pos": int(np.count_nonzero(y_clf == 1)),
                "n_neg": int(np.count_nonzero(y_clf == 0)),
                "n_oof": int(np.count_nonzero(ok_c)),
                "roc_auc": round(roc, 3) if np.isfinite(roc) else None,
                "brier": round(brier, 3) if np.isfinite(brier) else None,
                "accuracy": round(acc, 3) if np.isfinite(acc) else None,
                "top_features": {feature_cols[i]: int(imps_c[i]) for i in top_c if imps_c[i] > 0},
            }

    bundle = {
        "models": models,
        "flyability_model": flyability_model,
        "feature_cols": feature_cols,
        "quantiles": list(QUANTILES),
        "conformal_q": conformal_q_map,
        "metrics": metrics,
        "n_days": int(len(df)),
        "years": years,
        "trained_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_out_path)

    m_path = metrics_out_path or model_out_path.with_name("thermal_quantile_metrics.json")
    summary_json = {
        "trained_at_utc": bundle["trained_at_utc"],
        "n_days": bundle["n_days"],
        "years": years,
        "metrics": metrics,
    }
    m_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    return summary_json


def predict_quantiles_batch(
    model_path: Path,
    df_features: pd.DataFrame,
    bundle: dict[str, Any] | None = None,
) -> dict[str, dict[str, np.ndarray]] | None:
    """Vectorized conformalized P10/P50/P90 predictions for a DataFrame of feature rows."""
    if bundle is None:
        if not model_path.exists():
            return None
        bundle = joblib.load(model_path)

    feature_cols: list[str] = bundle["feature_cols"]
    conf_map: dict[str, float] = bundle.get("conformal_q", {})
    aligned = pd.DataFrame(
        {c: df_features[c].astype(float) if c in df_features.columns else np.nan for c in feature_cols},
        index=df_features.index,
    )

    preds: dict[str, dict[str, np.ndarray]] = {}
    for target_key, q_models in bundle["models"].items():
        q_corr = float(conf_map.get(target_key, 0.0))
        raw10 = np.asarray(q_models[0.10].predict(aligned), dtype=float) - q_corr
        raw50 = np.asarray(q_models[0.50].predict(aligned), dtype=float)
        raw90 = np.asarray(q_models[0.90].predict(aligned), dtype=float) + q_corr
        p10, p50, p90 = _non_crossing(raw10, raw50, raw90)
        preds[target_key] = {"p10": p10, "p50": p50, "p90": p90}

    fly_clf = bundle.get("flyability_model")
    if fly_clf is not None:
        probs = np.clip(np.asarray(fly_clf.predict_proba(aligned)[:, 1], dtype=float), 0.0, 1.0)
        preds["flyability_prob"] = {"p10": probs, "p50": probs, "p90": probs}
    return preds


def predict_quantiles(model_path: Path, features: dict[str, float]) -> dict[str, dict[str, float]] | None:
    """Predict conformalized P10/P50/P90 quantiles for a single feature dict."""
    batch = predict_quantiles_batch(model_path, pd.DataFrame([features]))
    if batch is None:
        return None
    return {
        k: {"p10": float(v["p10"][0]), "p50": float(v["p50"][0]), "p90": float(v["p90"][0])}
        for k, v in batch.items()
    }
