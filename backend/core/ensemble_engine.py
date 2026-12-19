"""Multi-Model Cross-Sectional Rank Ensemble Synthesizer (RTX GPU AlphaNet + Purged LightGBM + Purged Ridge).

Combines orthogonal model families (Neural IC-Loss + Gradient Boosted Trees + Regularized Linear)
strictly on their Purged Walk-Forward Out-Of-Sample score matrices via cross-sectional rank blending,
dramatically boosting OOS ICIR and cutting single-model variance!
"""
from __future__ import annotations

from datetime import datetime
import json
from typing import Any

import numpy as np
import pandas as pd

from backend.core import config
from backend.core.data_store import MarketBundle
from backend.core.factor_eval import daily_rank_ic_series, evaluate_factor_matrix
from backend.core.gpu_engine import gpu_train_alphanet
from backend.core.logging_setup import log
from backend.core.ml_engine import (
    WALK_FORWARD_FOLDS,
    _model_meta_path,
    _model_scores_path,
    load_model_scores,
    train_multifactor_model,
)


def train_triple_ensemble(
    bundle: MarketBundle,
    factor_ids: list[str],
    model_name: str | None = None,
    horizon: int = config.DEFAULT_HORIZON,
    neutralize_ind_size: bool = True,
    embargo_days: int = 12,
    weights: tuple[float, float, float] = (0.45, 0.40, 0.15),  # (GPU AlphaNet, LightGBM, Ridge)
) -> dict[str, Any]:
    """Train RTX GPU AlphaNet + Purged LightGBM + Purged Ridge and synthesize a strict OOS Rank Ensemble."""
    if len(factor_ids) < 3:
        raise ValueError("Ensemble requires at least 3 factors")

    log.info("Starting Triple Ensemble training (GPU AlphaNet + LightGBM + Ridge) on %d factors", len(factor_ids))

    m_gpu = gpu_train_alphanet(
        bundle=bundle,
        factor_ids=factor_ids,
        model_name=f"[Sub] GPU AlphaNet ({len(factor_ids)}F)",
        horizon=horizon,
        neutralize_ind_size=neutralize_ind_size,
        embargo_days=embargo_days,
        epochs=32,
    )
    m_lgb = train_multifactor_model(
        bundle=bundle,
        factor_ids=factor_ids,
        method="lightgbm",
        model_name=f"[Sub] Purged LightGBM ({len(factor_ids)}F)",
        horizon=horizon,
        neutralize_liq=neutralize_ind_size,
        embargo_days=embargo_days,
    )
    m_rdg = train_multifactor_model(
        bundle=bundle,
        factor_ids=factor_ids,
        method="ridge",
        model_name=f"[Sub] Purged Ridge ({len(factor_ids)}F)",
        horizon=horizon,
        neutralize_liq=neutralize_ind_size,
        embargo_days=embargo_days,
    )

    s_gpu = load_model_scores(m_gpu["id"]).rank(axis=1, pct=True) - 0.5
    s_lgb = load_model_scores(m_lgb["id"]).rank(axis=1, pct=True) - 0.5
    s_rdg = load_model_scores(m_rdg["id"]).rank(axis=1, pct=True) - 0.5

    w1, w2, w3 = weights
    w_sum = w1 + w2 + w3
    w1, w2, w3 = w1 / w_sum, w2 / w_sum, w3 / w_sum

    # Weighted cross-sectional rank blend (preserving NaN where all models are NaN)
    valid_any = s_gpu.notna() | s_lgb.notna() | s_rdg.notna()
    blend = (
        s_gpu.fillna(0.0) * w1
        + s_lgb.fillna(0.0) * w2
        + s_rdg.fillna(0.0) * w3
    ).where(valid_any)

    # Fold-by-fold OOS IC breakdown
    fwd = bundle.fwd_open_ret.get(horizon, bundle.fwd_open_ret[10])
    fold_reports: list[dict[str, Any]] = []
    dates = bundle.dates
    for fold in WALK_FORWARD_FOLDS:
        te_mask = (dates >= fold["test_start"]) & (dates <= fold["test_end"])
        te_dates = dates[te_mask]
        if len(te_dates) == 0:
            continue
        sub = blend.loc[te_dates]
        ic_f = daily_rank_ic_series(sub, fwd.loc[te_dates])
        m_ic = float(ic_f.mean()) if len(ic_f) else 0.0
        s_ic = float(ic_f.std(ddof=1)) if len(ic_f) > 1 else 0.0
        fold_reports.append({
            "fold": fold["name"],
            "train_range": [fold["train_start"], fold["train_end"]],
            "test_range": [str(te_dates[0]), str(te_dates[-1])],
            "n_train_rows": 0,
            "n_test_days": int(len(te_dates)),
            "oos_mean_ic": round(m_ic, 6),
            "oos_icir": round(m_ic / s_ic if s_ic > 1e-12 else 0.0, 6),
            "oos_win_rate": round(float((ic_f > 0).mean()), 4) if len(ic_f) else 0.0,
        })

    eval_res = evaluate_factor_matrix(
        blend, bundle, horizon=horizon, train_end="2023-12-31", oos_start="2024-01-01",
        neutralize_liq=False, label_mode="open", include_quantiles=True,
    )

    # Blended feature importance
    imp_map: dict[str, float] = {fid: 0.0 for fid in factor_ids}
    for sub_m, w in ((m_gpu, w1), (m_lgb, w2), (m_rdg, w3)):
        for row in sub_m.get("feature_importance", []):
            fid = row["factor_id"]
            if fid in imp_map:
                imp_map[fid] += w * float(row["importance"])
    feat_imp = sorted(
        [{"factor_id": k, "importance": round(v, 4)} for k, v in imp_map.items()],
        key=lambda x: x["importance"],
        reverse=True,
    )

    ts_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_id = f"alpha_ensemble_{ts_id}"
    label = (model_name or "").strip() or f"AlphaForge 三核集成 (GPU+LGB+Ridge · {len(factor_ids)}F)"
    blend.to_parquet(_model_scores_path(model_id))

    meta = {
        "id": model_id,
        "name": label,
        "method": "triple_ensemble",
        "device": m_gpu.get("device", "cuda:0"),
        "components": [
            {"id": m_gpu["id"], "method": "gpu_alphanet", "weight": round(w1, 2), "icir": m_gpu["summary"]["icir"]},
            {"id": m_lgb["id"], "method": "lightgbm", "weight": round(w2, 2), "icir": m_lgb["summary"]["icir"]},
            {"id": m_rdg["id"], "method": "ridge", "weight": round(w3, 2), "icir": m_rdg["summary"]["icir"]},
        ],
        "factor_ids": factor_ids,
        "horizon": horizon,
        "neutralize_liq": neutralize_ind_size,
        "embargo_days": embargo_days,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "oos_date_range": [
            str(blend.dropna(how="all").index[0]) if not blend.dropna(how="all").empty else None,
            str(blend.dropna(how="all").index[-1]) if not blend.dropna(how="all").empty else None,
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
        "feature_importance": feat_imp,
        "cum_ic": eval_res["cum_ic"],
        "quantiles": eval_res["quantiles"],
        "yearly": eval_res["yearly"],
    }
    _model_meta_path(model_id).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Triple Ensemble saved: %s | OOS IC=%.4f AnnICIR=%.2f", model_id, meta["summary"]["mean_ic"], meta["summary"]["ann_icir"])
    return meta
