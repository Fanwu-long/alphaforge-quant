"""Single-command launcher for AlphaForge Quant Terminal v3.0.

Usage:
    python run.py [--host 127.0.0.1] [--port 8000] [--no-browser]
"""
from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn

from backend.core.backtest_engine import BacktestConfig, list_backtest_runs, run_portfolio_backtest
from backend.core.data_store import data_store
from backend.core.factor_zoo import factor_library
from backend.core.gpu_engine import get_gpu_status, gpu_train_alphanet
from backend.core.ml_engine import list_models, load_model_scores, train_multifactor_model
from backend.core.paper_engine import paper_engine


def bootstrap_initial_research(force_retrain: bool = False) -> None:
    """Compile expanded CSI800 + PIT Financials bundle, evaluate 35 factors, train GPU AlphaNet,
    run T+1 Open backtest, and bind winning model to the SQLite paper account."""
    gpu = get_gpu_status()
    print(f"[AlphaForge v3.0] Hardware: {gpu.get('name')} ({gpu.get('vram_total_gb', 0)}GB CUDA={gpu.get('available')})")

    print("[AlphaForge v3.0] Loading 2D A-share market + PIT financial matrix bundle...")
    bundle = data_store.get_bundle()
    s = bundle.summary()
    print(
        f"[AlphaForge v3.0] Universe Ready: {s['n_stocks']} stocks, {s['n_industries']} industries, "
        f"{s['n_financial_quarters']} PIT quarters, {s['n_dates']} days ({s['date_start']} -> {s['date_end']})"
    )

    print("[AlphaForge v3.0] Evaluating 35 built-in Technical + PIT Fundamental factors...")
    factors = factor_library.evaluate_all_missing(bundle, force=force_retrain)

    models = list_models()
    if not models or force_retrain:
        # Select strong multi-style feature set covering Fundamental, Valuation, Liquidity/Turnover, Volatility, Microstructure
        preferred = [
            "fin_roe_pit", "fin_gross_margin_pit", "fin_ocf_yield_pit", "fin_cash_quality_pit",
            "fin_rev_yoy_pit", "fin_profit_yoy_pit", "fin_profit_qoq_pit", "fin_pb_roe_value",
            "val_ep_lag1", "val_bp_lag1",
            "liq_low_turnover_20", "liq_turnover_stab_20", "liq_vp_corr_20", "liq_ret_vol_corr_20",
            "micro_overnight_minus_intraday", "mom_overnight_20", "rev_intraday_20",
            "vol_low_20", "vol_hl_range_20", "vol_skew_20",
        ]
        avail_ids = {f["id"] for f in factors}
        pick = [fid for fid in preferred if fid in avail_ids]

        print(f"[AlphaForge v3.0] Training RTX GPU AlphaNet (IC-Loss, Industry+Size Neutralized) on {len(pick)} factors...")
        gpu_model = gpu_train_alphanet(
            bundle=bundle,
            factor_ids=pick,
            model_name="RTX GPU AlphaNet (20因子·财报+量价·行业市值中性)",
            horizon=10,
            neutralize_ind_size=True,
            embargo_days=12,
            epochs=32,
        )
        print(f"[AlphaForge v3.0] GPU AlphaNet OOS Summary: {gpu_model['summary']}")

        print(f"[AlphaForge v3.0] Training Purged LightGBM ensemble comparison on {len(pick)} factors...")
        lgb_model = train_multifactor_model(
            bundle=bundle,
            factor_ids=pick,
            method="lightgbm",
            model_name="Purged LightGBM (20因子·财报+量价)",
            horizon=10,
            neutralize_liq=True,
            embargo_days=12,
        )
        print(f"[AlphaForge v3.0] LightGBM OOS Summary: {lgb_model['summary']}")

        # Pick best model by OOS ICIR for default showcase & paper trading
        best = gpu_model if (gpu_model["summary"]["icir"] >= lgb_model["summary"]["icir"]) else lgb_model
        paper_engine.update_settings(active_model_id=best["id"], top_k=12, max_single_weight=0.12, sell_rank_buffer=45)

        print("[AlphaForge v3.0] Running T+1 Open Backtests (Dual-MA Baseline + LightGBM + GPU AlphaNet)...")
        run_portfolio_backtest(
            bundle, None,
            BacktestConfig(
                strategy_type="dual_ma", start_date="2022-01-01", end_date=str(bundle.dates[-1]),
                top_k=12, max_single_weight=0.12, weighting="equal", rebalance_freq="biweekly",
                sell_rank_buffer=40, min_hold_days=10, max_turnover_names=3, execution_price="next_open",
                index_gate=False, dd_halt=0.25, benchmark="000300",
            ),
            save_run=True,
        )
        time.sleep(1.05)
        for mod in (lgb_model, gpu_model):
            scores = load_model_scores(mod["id"])
            bt = run_portfolio_backtest(
                bundle, scores,
                BacktestConfig(
                    strategy_type="alpha_model", source_id=mod["id"],
                    start_date="2022-01-01", end_date=str(bundle.dates[-1]),
                    top_k=12, max_single_weight=0.12, weighting="inv_vol", rebalance_freq="biweekly",
                    sell_rank_buffer=45, min_hold_days=10, max_turnover_names=3, execution_price="next_open",
                    index_gate=False, dd_halt=0.25, benchmark="000300",
                ),
                save_run=True,
            )
            print(f"[AlphaForge v3.0] Backtest {mod['name']} => CAGR={bt['metrics']['cagr']*100:.2f}% Alpha={bt['metrics']['excess_cagr']*100:+.2f}% Sharpe={bt['metrics']['sharpe']:.2f} MaxDD={bt['metrics']['max_dd']*100:.2f}%")
            time.sleep(1.05)

    paper_engine.mark_to_market(bundle)


def main() -> None:
    parser = argparse.ArgumentParser(description="AlphaForge Quant Terminal v3.0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()

    if not args.skip_bootstrap:
        bootstrap_initial_research(force_retrain=args.force_retrain)

    url = f"http://{args.host}:{args.port}"
    print(f"[AlphaForge v3.0] Terminal running at {url}  (API docs: {url}/docs)")

    if not args.no_browser:
        def _open():
            time.sleep(1.2)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run("backend.app:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
