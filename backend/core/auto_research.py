"""Autonomous Factor Discovery & Champion/Challenger Research Engine.

Runs unattended end-to-end quantitative research cycles:
  1. RTX 5070 Ti GPU Batch Factor Mining across PIT Fundamental + Technical + Turnover primitives
  2. Strict 3-Gate Institutional Quality Filter (Train Gate + GPU Orthogonality Gate + OOS Statistical Gate)
  3. Automatic Promotion of passing novel orthogonal alphas into persistent Factor Library
  4. Optional Challenger Triple-Ensemble Retraining (GPU AlphaNet + Purged LightGBM + Ridge)
  5. Champion vs Challenger OOS Backtest Benchmark & Safe Promotion Gate
  6. Persistent research run ledger (`data/auto_research_history.json`)
"""
from __future__ import annotations

from datetime import datetime
import json
import threading
import time
from typing import Any, Callable

from backend.core import config
from backend.core.backtest_engine import BacktestConfig, run_portfolio_backtest
from backend.core.data_store import MarketBundle
from backend.core.ensemble_engine import train_triple_ensemble
from backend.core.factor_zoo import factor_library
from backend.core.gpu_engine import gpu_mine_factors
from backend.core.logging_setup import log
from backend.core.ml_engine import list_models, load_model_scores
from backend.core.paper_engine import paper_engine

HISTORY_PATH = config.DATA_DIR / "auto_research_history.json"
CHAMPION_PATH = config.DATA_DIR / "champion_model.json"
_lock = threading.RLock()


def load_research_history(limit: int = 20) -> list[dict[str, Any]]:
    with _lock:
        if not HISTORY_PATH.is_file():
            return []
        try:
            data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
            return data[:limit]
        except Exception:
            return []


def _append_history(entry: dict[str, Any]) -> None:
    with _lock:
        items = load_research_history(limit=50)
        items.insert(0, entry)
        HISTORY_PATH.write_text(json.dumps(items[:50], ensure_ascii=False, indent=2), encoding="utf-8")


def get_champion() -> dict[str, Any] | None:
    with _lock:
        if CHAMPION_PATH.is_file():
            try:
                return json.loads(CHAMPION_PATH.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def set_champion(record: dict[str, Any]) -> None:
    with _lock:
        CHAMPION_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def _composite_score(bt_metrics: dict[str, Any], model_summary: dict[str, Any]) -> float:
    """Institutional OOS composite fitness: Sharpe + Excess Alpha + AnnICIR - Drawdown penalty."""
    sharpe = float(bt_metrics.get("sharpe", 0.0))
    excess = float(bt_metrics.get("excess_cagr", 0.0))
    max_dd = float(bt_metrics.get("max_dd", 0.5))
    ann_icir = float(model_summary.get("ann_icir", 0.0))
    return round(sharpe + 2.5 * excess + 0.15 * ann_icir - 1.2 * max_dd, 4)


def run_autonomous_research_cycle(
    bundle: MarketBundle,
    n_candidates: int = 360,
    min_train_icir: float = 0.09,
    max_corr: float = 0.68,
    min_oos_ic: float = 0.018,
    min_oos_icir: float = 0.14,
    min_oos_t_hac: float = 1.8,
    retrain_challenger: bool = True,
    auto_bind_champion: bool = False,
    seed: int | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute a complete autonomous factor discovery -> 3-gate promotion -> champion/challenger cycle."""
    t0 = time.time()
    run_id = f"auto_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    use_seed = int(seed if seed is not None else (int(time.time()) % 100000))
    log.info("[AutoResearch %s] Starting autonomous cycle | candidates=%d seed=%d", run_id, n_candidates, use_seed)

    # 1. Gather existing factor matrices for strict GPU orthogonality check
    existing_factors = factor_library.list_factors()
    existing_mats = []
    for f in existing_factors:
        try:
            existing_mats.append(factor_library.compute_matrix(f["id"], bundle))
        except Exception:
            continue

    if progress_cb:
        progress_cb({"stage": "1/4 GPU 批量因子挖掘", "detail": f"RTX CUDA 正在评估 {n_candidates} 个候选表达式..."})

    mine_res = gpu_mine_factors(
        bundle=bundle,
        n_candidates=n_candidates,
        horizon=config.DEFAULT_HORIZON,
        train_end=config.AUTO_RESEARCH_TRAIN_END,
        oos_start=config.AUTO_RESEARCH_VAL_START,
        oos_end=config.AUTO_RESEARCH_VAL_END,
        min_train_icir=min_train_icir,
        max_corr=max_corr,
        top_n=14,
        seed=use_seed,
        existing_matrices=existing_mats,
        progress_cb=lambda p: progress_cb({"stage": "1/4 GPU 批量因子挖掘", **p}) if progress_cb else None,
    )

    # 2. Apply Strict 3-Gate Institutional Quality Filter (evaluated ONLY on 2023 Validation window;
    # 2024+ Lockbox OOS is strictly sealed from factor selection to prevent data snooping!)
    if progress_cb:
        progress_cb({"stage": "2/4 三重门禁验真与自动入库", "detail": "在 2023 验证期校验 IC / ICIR / HAC t-stat / 正交相关性（封存 2024+ Lockbox OOS）..."})

    promoted: list[dict[str, Any]] = []
    rejected_gate: list[dict[str, Any]] = []
    for c in mine_res.get("candidates", []):
        reasons = []
        if c["oos_ic"] < min_oos_ic:
            reasons.append(f"OOS_IC {c['oos_ic']:.4f} < {min_oos_ic}")
        if c["oos_icir"] < min_oos_icir:
            reasons.append(f"OOS_ICIR {c['oos_icir']:.3f} < {min_oos_icir}")
        if c["oos_t_hac"] < min_oos_t_hac:
            reasons.append(f"HAC_t {c['oos_t_hac']:.2f} < {min_oos_t_hac}")
        if c["grade"] not in ("A", "B"):
            reasons.append(f"Grade {c['grade']} not in A/B")

        if not reasons:
            fid = f"auto_{c['name'].lower()[:22]}_{run_id[-6:]}"
            saved = factor_library.upsert_factor({
                "id": fid,
                "name": f"[Auto] {c['name']}",
                "category": c.get("category") or "Mined",
                "formula": c["formula"],
                "description": (
                    f"全自动 GPU 挖掘三重门禁通过 ({run_id}) | OOS IC={c['oos_ic']:+.4f}, "
                    f"ICIR={c['oos_icir']:+.3f}, HAC t={c['oos_t_hac']:+.2f}, MaxCorr={c['max_corr_existing']:.2f}"
                ),
                "source": "auto_mined",
                "metrics": {
                    "grade": c["grade"],
                    "verdict": c["verdict"],
                    "direction": 1,
                    "coverage": c["coverage"],
                    "train_ic": c["train_ic"],
                    "train_icir": c["train_icir"],
                    "oos_ic": c["oos_ic"],
                    "oos_icir": c["oos_icir"],
                    "oos_t_hac": c["oos_t_hac"],
                    "full_ic": c["full_ic"],
                    "full_icir": c["full_icir"],
                    "full_t_hac": c["oos_t_hac"],
                    "positive_years": c["positive_years"],
                    "total_years": c["total_years"],
                    "monotonicity": c["monotonicity"],
                    "q5_minus_q1_ann": c["q5_minus_q1_ann"],
                    "autocorr_1d": c["autocorr_1d"],
                },
            })
            promoted.append({**c, "saved_id": saved["id"]})
        else:
            rejected_gate.append({**c, "reject_reasons": reasons})

    log.info(
        "[AutoResearch %s] Mining done: evaluated=%d, promoted=%d, rejected_gate=%d",
        run_id, mine_res["total_evaluated"], len(promoted), len(rejected_gate),
    )

    # 3. Challenger Triple-Ensemble Training & Champion/Challenger Gate
    challenger_report: dict[str, Any] | None = None
    promoted_to_champion = False

    if retrain_challenger:
        if progress_cb:
            progress_cb({"stage": "3/4 挑战者三核集成训练", "detail": "RTX GPU AlphaNet + Purged LightGBM + Ridge..."})

        # Select top diversified factors (prioritizing A/B grade + newly promoted orthogonal alphas!)
        all_f = factor_library.list_factors()
        valid_f = [
            f for f in all_f
            if isinstance(f.get("metrics"), dict) and isinstance(f["metrics"].get("train_icir"), (int, float))
        ]
        # Pick top factors strictly by Train ICIR across categories + newly promoted
        valid_f.sort(key=lambda x: abs(x["metrics"]["train_icir"]), reverse=True)
        chosen_ids: list[str] = []
        # Always include newly auto-mined factors first (up to 4)
        for p in promoted[:4]:
            chosen_ids.append(p["saved_id"])
        for f in valid_f:
            if f["id"] not in chosen_ids:
                chosen_ids.append(f["id"])
            if len(chosen_ids) >= 22:
                break

        challenger_model = train_triple_ensemble(
            bundle=bundle,
            factor_ids=chosen_ids,
            model_name=f"三核集成 Challenger ({run_id[-6:]} · {len(chosen_ids)}F)",
            horizon=config.DEFAULT_HORIZON,
            neutralize_ind_size=True,
            embargo_days=12,
        )

        if progress_cb:
            progress_cb({"stage": "4/4 冠军/挑战者验证期回测对比", "detail": "仅在 2022–2023 验证期执行 Champion/Challenger 晋级对比（封存 2024+ Lockbox OOS）..."})

        sc = load_model_scores(challenger_model["id"])
        # Strict anti-snooping: Champion promotion uses ONLY pre-Lockbox validation window (<= 2023-12-31)
        val_end = min(str(bundle.dates[-1]), config.AUTO_RESEARCH_VAL_END)
        bt_val = run_portfolio_backtest(
            bundle=bundle,
            score_matrix=sc,
            cfg=BacktestConfig(
                strategy_type="alpha_model",
                source_id=challenger_model["id"],
                start_date="2022-01-01",
                end_date=val_end,
                initial_cash=config.DEFAULT_INITIAL_CASH,
                top_k=12,
                max_single_weight=0.12,
                max_industry_weight=0.25,
                vol_target=0.0,
                stop_loss_pct=0.14,
                weighting="inv_vol",
                rebalance_freq="monthly",
                score_smoothing=10,
                sell_rank_buffer=48,
                min_hold_days=10,
                max_turnover_names=3,
                execution_price="next_open",
                index_gate=False,
                dd_halt=0.20,
                benchmark="000300",
            ),
            save_run=False,
        )
        # Full-period telemetry backtest (saved for dashboard inspection, NOT used to select Champion!)
        bt = run_portfolio_backtest(
            bundle=bundle,
            score_matrix=sc,
            cfg=BacktestConfig(
                strategy_type="alpha_model",
                source_id=challenger_model["id"],
                start_date="2022-01-01",
                end_date=str(bundle.dates[-1]),
                initial_cash=config.DEFAULT_INITIAL_CASH,
                top_k=12,
                max_single_weight=0.12,
                max_industry_weight=0.25,
                vol_target=0.0,
                stop_loss_pct=0.14,
                weighting="inv_vol",
                rebalance_freq="monthly",
                score_smoothing=10,
                sell_rank_buffer=48,
                min_hold_days=10,
                max_turnover_names=3,
                execution_price="next_open",
                index_gate=False,
                dd_halt=0.20,
                benchmark="000300",
            ),
            save_run=True,
        )

        # Score strictly on pre-Lockbox validation metrics
        val_summary = {
            "ann_icir": float(
                next(
                    (f.get("oos_icir", 0.0) * (252.0 / config.DEFAULT_HORIZON) ** 0.5 for f in challenger_model.get("folds", []) if f.get("fold") == "Fold2_2023"),
                    0.0,
                )
            )
        }
        ch_score = _composite_score(bt_val["metrics"], val_summary)
        cur_champ = get_champion()
        champ_score = float(cur_champ["composite_score"]) if cur_champ else -999.0

        if ch_score > champ_score:
            promoted_to_champion = True
            champ_rec = {
                "model_id": challenger_model["id"],
                "model_name": challenger_model["name"],
                "run_id": bt["run_id"],
                "promoted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "composite_score": ch_score,
                "metrics": bt["metrics"],
                "model_summary": challenger_model["summary"],
            }
            set_champion(champ_rec)
            if auto_bind_champion:
                paper_engine.update_settings(active_model_id=challenger_model["id"])
            log.info("[AutoResearch %s] NEW CHAMPION promoted: %s (score %.4f > %.4f)", run_id, challenger_model["id"], ch_score, champ_score)

        challenger_report = {
            "model_id": challenger_model["id"],
            "model_name": challenger_model["name"],
            "backtest_run_id": bt["run_id"],
            "composite_score": ch_score,
            "previous_champion_score": None if cur_champ is None else champ_score,
            "promoted_to_champion": promoted_to_champion,
            "cagr": bt["metrics"]["cagr"],
            "excess_cagr": bt["metrics"]["excess_cagr"],
            "sharpe": bt["metrics"]["sharpe"],
            "max_dd": bt["metrics"]["max_dd"],
            "ann_icir": challenger_model["summary"]["ann_icir"],
            "oos_ic": challenger_model["summary"]["mean_ic"],
        }

    elapsed = round(time.time() - t0, 2)
    entry = {
        "run_id": run_id,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": elapsed,
        "device": mine_res.get("device", "cuda:0"),
        "seed": use_seed,
        "total_evaluated": mine_res["total_evaluated"],
        "throughput_fps": mine_res.get("throughput_factors_per_sec", 0),
        "oos_retention_rate": mine_res.get("oos_retention_rate", 0),
        "promoted_count": len(promoted),
        "promoted_factors": promoted,
        "rejected_count": len(rejected_gate),
        "challenger": challenger_report,
        "promoted_to_champion": promoted_to_champion,
    }
    _append_history(entry)
    return entry
