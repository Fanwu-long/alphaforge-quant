"""Multi-Factor Synthesis & Purged Walk-Forward ML Engine.

Combines selected factors into strictly Out-Of-Sample (OOS) composite alpha scores using:
- equal_weight: Cross-sectional rank equal-weight blend (with train-oriented sign)
- icir_weight: Rolling / expanding window ICIR-weighted combination (strictly past IC)
- ridge: Purged Walk-Forward Ridge Regression with L2 regularization
- lightgbm: Purged Walk-Forward LightGBM Regressor with embargo gap to prevent label leakage
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core import config
from backend.core.data_store import MarketBundle
from backend.core.factor_eval import daily_rank_ic_series, evaluate_factor_matrix, preprocess_factor
from backend.core.factor_zoo import factor_library

WALK_FORWARD_FOLDS: list[dict[str, str]] = [
    {"name": "Fold1_2022", "train_start": "2020-01-01", "train_end": "2021-12-31", "test_start": "2022-01-01", "test_end": "2022-12-31"},
    {"name": "Fold2_2023", "train_start": "2020-01-01", "train_end": "2022-12-31", "test_start": "2023-01-01", "test_end": "2023-12-31"},
    {"name": "Fold3_2024", "train_start": "2020-01-01", "train_end": "2023-12-31", "test_start": "2024-01-01", "test_end": "2024-12-31"},
    {"name": "Fold4_2025", "train_start": "2020-01-01", "train_end": "2024-12-31", "test_start": "2025-01-01", "test_end": "2025-12-31"},
    {"name": "Fold5_2026", "train_start": "2020-01-01", "train_end": "2025-12-31", "test_start": "2026-01-01", "test_end": "2026-12-31"},
]


def _model_meta_path(model_id: str) -> Path:
    return config.MODELS_DIR / f"{model_id}.json"


def _model_scores_path(model_id: str) -> Path:
    return config.MODELS_DIR / f"{model_id}_scores.parquet"


def list_models() -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    for p in sorted(config.MODELS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            models.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return models


def load_model_scores(model_id: str) -> pd.DataFrame:
    p = _model_scores_path(model_id)
    if not p.is_file():
        raise FileNotFoundError(f"Model scores not found for '{model_id}'")
    return pd.read_parquet(p)


def delete_model(model_id: str) -> bool:
    mp = _model_meta_path(model_id)
    sp = _model_scores_path(model_id)
    removed = False
    if mp.is_file():
        mp.unlink()
        removed = True
    if sp.is_file():
        sp.unlink()
        removed = True
    return removed


def train_multifactor_model(
    bundle: MarketBundle,
    factor_ids: list[str],
    method: str = "icir_weight",  # equal_weight | icir_weight | ridge | lightgbm
    model_name: str | None = None,
    horizon: int = config.DEFAULT_HORIZON,
    neutralize_liq: bool = False,
    embargo_days: int = 12,
    ridge_alpha: float = 100.0,
) -> dict[str, Any]:
    """Train a strictly purged walk-forward multi-factor alpha model and save OOS score matrix."""
    if not factor_ids:
        raise ValueError("Please select at least 1 factor")

    # Precompute cross-sectionally standardized factor matrices (T x N)
    size_mat = bundle.fields.get("log_mktcap") if neutralize_liq else None
    ind_ser = bundle.meta["industry"] if (neutralize_liq and "industry" in bundle.meta.columns) else None
    f_mats: dict[str, pd.DataFrame] = {}
    for fid in factor_ids:
        raw = factor_library.compute_matrix(fid, bundle)
        f_mats[fid] = preprocess_factor(raw, bundle.tradable, neutralize_liquidity=size_mat, industries=ind_ser)

    dates = bundle.dates
    codes = bundle.codes
    T, N = len(dates), len(codes)
    K = len(factor_ids)

    # Target label: cross-sectional excess forward T+1 open-to-open return
    fwd = bundle.fwd_open_ret.get(horizon, bundle.fwd_open_ret[10])
    y_excess = fwd.sub(fwd.mean(axis=1), axis=0)
    # Cross-sectional rank-normal target for robust regression/ranking
    y_mat = y_excess.rank(axis=1, pct=True) - 0.5

    # Stack feature tensor X: shape (T, N, K), fill missing factor values with 0.0 (cross-sectional mean)
    X_tensor = np.zeros((T, N, K), dtype=np.float64)
    valid_feat_count = np.zeros((T, N), dtype=np.int32)
    for k, fid in enumerate(factor_ids):
        arr = f_mats[fid].to_numpy(dtype=np.float64)
        ok = np.isfinite(arr)
        valid_feat_count += ok.astype(np.int32)
        X_tensor[:, :, k] = np.where(ok, arr, 0.0)

    y_arr = y_mat.to_numpy(dtype=np.float64)
    trad_arr = bundle.tradable.to_numpy(dtype=bool)
    min_feats_req = max(1, (K + 1) // 2)

    oos_scores = np.full((T, N), np.nan, dtype=np.float64)
    fold_reports: list[dict[str, Any]] = []
    importances_acc = np.zeros(K, dtype=np.float64)
    n_active_folds = 0

    for fold in WALK_FORWARD_FOLDS:
        tr_idx = np.where((dates >= fold["train_start"]) & (dates <= fold["train_end"]))[0]
        te_idx = np.where((dates >= fold["test_start"]) & (dates <= fold["test_end"]))[0]
        if len(tr_idx) < 80 or len(te_idx) == 0:
            continue

        # PURGE / EMBARGO: drop the last `embargo_days` rows of training window so labels
        # spanning `horizon` days cannot overlap into the test window!
        purge = max(horizon + 2, embargo_days)
        if len(tr_idx) <= purge + 40:
            continue
        tr_idx_purged = tr_idx[:-purge]

        # Build flat training dataset
        tr_mask = trad_arr[tr_idx_purged] & np.isfinite(y_arr[tr_idx_purged]) & (valid_feat_count[tr_idx_purged] >= min_feats_req)
        X_tr = X_tensor[tr_idx_purged][tr_mask]
        y_tr = y_arr[tr_idx_purged][tr_mask]
        if len(X_tr) < 500:
            continue

        # Predict test slice
        te_mask = trad_arr[te_idx] & (valid_feat_count[te_idx] >= min_feats_req)
        X_te = X_tensor[te_idx][te_mask]
        if len(X_te) == 0:
            continue

        fold_weights = np.zeros(K, dtype=np.float64)

        if method == "equal_weight":
            # Orient each factor strictly using train IC sign
            signs = np.ones(K, dtype=np.float64)
            tr_dates_str = dates[tr_idx_purged]
            fwd_tr = fwd.loc[tr_dates_str]
            for k, fid in enumerate(factor_ids):
                ic_s = daily_rank_ic_series(f_mats[fid].loc[tr_dates_str], fwd_tr)
                signs[k] = 1.0 if (ic_s.empty or float(ic_s.mean()) >= 0) else -1.0
            fold_weights = signs / max(1, K)
            pred_te = X_te @ fold_weights

        elif method == "icir_weight":
            tr_dates_str = dates[tr_idx_purged]
            fwd_tr = fwd.loc[tr_dates_str]
            icirs = np.zeros(K, dtype=np.float64)
            for k, fid in enumerate(factor_ids):
                ic_s = daily_rank_ic_series(f_mats[fid].loc[tr_dates_str], fwd_tr)
                if len(ic_s) >= 30 and float(ic_s.std(ddof=1)) > 1e-12:
                    icirs[k] = float(ic_s.mean() / ic_s.std(ddof=1))
            denom = float(np.abs(icirs).sum())
            fold_weights = (icirs / denom) if denom > 1e-9 else (np.ones(K) / K)
            pred_te = X_te @ fold_weights

        elif method == "ridge":
            from sklearn.linear_model import Ridge

            reg = Ridge(alpha=float(ridge_alpha), random_state=42)
            reg.fit(X_tr, y_tr)
            pred_te = reg.predict(X_te)
            coef = np.asarray(reg.coef_, dtype=np.float64)
            s = float(np.abs(coef).sum())
            fold_weights = coef / s if s > 1e-12 else coef

        elif method == "lightgbm":
            import lightgbm as lgb

            reg = lgb.LGBMRegressor(
                n_estimators=160,
                learning_rate=0.035,
                num_leaves=15,
                max_depth=4,
                min_child_samples=60,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42,
                verbosity=-1,
                n_jobs=-1,
            )
            reg.fit(X_tr, y_tr)
            pred_te = reg.predict(X_te)
            imp = np.asarray(reg.feature_importances_, dtype=np.float64)
            s = float(imp.sum())
            fold_weights = imp / s if s > 1e-12 else np.ones(K) / K

        else:
            raise ValueError(f"Unsupported synthesis method: {method}")

        # Write OOS predictions into matrix
        block = np.full((len(te_idx), N), np.nan, dtype=np.float64)
        block[te_mask] = pred_te
        oos_scores[te_idx] = block

        # Evaluate this fold's OOS IC
        fold_df = pd.DataFrame(block, index=dates[te_idx], columns=codes)
        ic_fold = daily_rank_ic_series(fold_df, fwd.loc[dates[te_idx]])
        mean_ic = float(ic_fold.mean()) if len(ic_fold) else 0.0
        std_ic = float(ic_fold.std(ddof=1)) if len(ic_fold) > 1 else 0.0
        icir = mean_ic / std_ic if std_ic > 1e-12 else 0.0
        fold_reports.append({
            "fold": fold["name"],
            "train_range": [str(dates[tr_idx_purged[0]]), str(dates[tr_idx_purged[-1]])],
            "test_range": [str(dates[te_idx[0]]), str(dates[te_idx[-1]])],
            "n_train_rows": int(len(X_tr)),
            "n_test_days": int(len(te_idx)),
            "oos_mean_ic": round(mean_ic, 6),
            "oos_icir": round(icir, 6),
            "oos_win_rate": round(float((ic_fold > 0).mean()), 4) if len(ic_fold) else 0.0,
        })
        importances_acc += np.abs(fold_weights)
        n_active_folds += 1

    scores_df = pd.DataFrame(oos_scores, index=dates, columns=codes)
    # Full OOS tearsheet on the combined OOS predictions (2022–2026)
    eval_res = evaluate_factor_matrix(
        scores_df,
        bundle,
        horizon=horizon,
        train_end="2023-12-31",
        oos_start="2024-01-01",
        neutralize_liq=False,
        label_mode="open",
        include_quantiles=True,
    )

    # Feature importance summary
    if n_active_folds > 0:
        importances_acc = importances_acc / n_active_folds
        tot = float(importances_acc.sum())
        if tot > 1e-12:
            importances_acc = importances_acc / tot
    feat_importance = sorted(
        [
            {"factor_id": fid, "importance": round(float(importances_acc[i]), 4)}
            for i, fid in enumerate(factor_ids)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Persist model & scores
    ts_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_id = f"alpha_{method}_{ts_id}"
    label = (model_name or "").strip() or f"{method.upper()} ({len(factor_ids)}因子)"

    scores_df.to_parquet(_model_scores_path(model_id))
    meta = {
        "id": model_id,
        "name": label,
        "method": method,
        "factor_ids": factor_ids,
        "horizon": horizon,
        "neutralize_liq": neutralize_liq,
        "embargo_days": embargo_days,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "oos_date_range": [
            str(scores_df.dropna(how="all").index[0]) if not scores_df.dropna(how="all").empty else None,
            str(scores_df.dropna(how="all").index[-1]) if not scores_df.dropna(how="all").empty else None,
        ],
        "summary": {
            "grade": eval_res["grade"],
            "verdict": eval_res["verdict"],
            "mean_ic": eval_res["full"]["mean_ic"],
            "icir": eval_res["full"]["icir"],
            "ann_icir": eval_res["full"]["ann_icir"],
            "ann_icir_hac": eval_res["full"]["ann_icir_hac"],
            "t_stat_hac": eval_res["full"]["t_stat_hac"],
            "recent_oos_ic": eval_res["oos"]["mean_ic"],
            "recent_oos_icir": eval_res["oos"]["icir"],
            "monotonicity": eval_res["quantiles"]["monotonicity"],
            "q5_minus_q1_ann": eval_res["quantiles"]["q5_minus_q1_ann"],
            "autocorr_1d": eval_res["autocorr_1d"],
        },
        "folds": fold_reports,
        "feature_importance": feat_importance,
        "cum_ic": eval_res["cum_ic"],
        "quantiles": eval_res["quantiles"],
        "yearly": eval_res["yearly"],
    }
    _model_meta_path(model_id).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
