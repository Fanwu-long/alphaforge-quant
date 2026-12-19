"""End-to-end verification tests for AlphaForge Quant v3.0 (GPU, PIT Financials, Paper Trading, API)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.core.backtest_engine import BacktestConfig, run_portfolio_backtest
from backend.core.data_store import data_store
from backend.core.factor_dsl import FormulaError, evaluate_formula
from backend.core.factor_eval import evaluate_factor_matrix
from backend.core.gpu_engine import get_gpu_status, gpu_mine_factors, gpu_train_alphanet
from backend.core.ml_engine import delete_model, load_model_scores
from backend.core.paper_engine import paper_engine


@pytest.fixture(scope="module")
def bundle():
    return data_store.get_bundle()


def test_expanded_universe_and_pit_financials(bundle):
    s = bundle.summary()
    assert s["n_stocks"] >= 600
    assert s["n_dates"] >= 1600
    assert s["n_financial_quarters"] >= 10
    assert s["roe_coverage"] > 0.5
    assert s["industry_coverage"] > 0.8
    assert s["n_event_files"] >= 10
    assert "preview_score_pit" in bundle.fields
    assert "000300" in s["indexes"] and "000905" in s["indexes"] and "000852" in s["indexes"]


def test_factor_dsl_safety_and_pit_fundamental_eval(bundle):
    mat = evaluate_formula("0.5 * cs_rank(bp_pit) + 0.5 * cs_rank(roe_pit)", bundle.fields)
    res = evaluate_factor_matrix(mat, bundle, horizon=10, neutralize_liq=True, label_mode="open")
    assert res["coverage"] > 0.6
    assert res["train"]["n_days"] > 400
    assert res["oos"]["n_days"] > 400

    with pytest.raises(FormulaError):
        evaluate_formula("__import__('os').system('echo bad')", bundle.fields)


def test_rtx_gpu_factor_mining(bundle):
    gpu = get_gpu_status()
    assert gpu["available"] is True
    res = gpu_mine_factors(
        bundle=bundle,
        n_candidates=120,
        horizon=10,
        min_train_icir=0.05,
        max_corr=0.75,
        top_n=5,
        seed=42,
    )
    assert res["total_evaluated"] == 120
    assert res["discovered_count"] >= 1
    assert "RTX" in res["device"] or "NVIDIA" in res["device"]


def test_gpu_alphanet_and_backtest_concentration_guard(bundle):
    model = gpu_train_alphanet(
        bundle=bundle,
        factor_ids=["fin_roe_pit", "fin_ocf_yield_pit", "val_bp_lag1", "liq_low_turnover_20", "vol_low_20"],
        model_name="pytest_gpu_net",
        horizon=10,
        neutralize_ind_size=True,
        epochs=10,
    )
    try:
        scores = load_model_scores(model["id"])
        assert len(model["folds"]) >= 4
        bt = run_portfolio_backtest(
            bundle=bundle,
            score_matrix=scores,
            cfg=BacktestConfig(
                strategy_type="alpha_model",
                source_id=model["id"],
                start_date="2022-01-01",
                end_date=str(bundle.dates[-1]),
                initial_cash=200_000.0,
                top_k=12,
                max_single_weight=0.12,
                weighting="inv_vol",
                rebalance_freq="monthly",
                score_smoothing=10,
                execution_price="next_open",
                index_gate=False,
            ),
            save_run=False,
        )
        assert bt["metrics"]["max_single_weight_observed"] < 0.22
        assert bt["metrics"]["max_positions_observed"] <= 12
        assert bt["audit"]["no_same_day_close_lookahead"] is True
        assert len(bt["industry_exposure"]) >= 1
    finally:
        delete_model(model["id"])


def test_paper_trading_and_api_endpoints(bundle):
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/gpu/status").json()["available"] is True

    r_mkt = client.get("/api/market/stocks?limit=40")
    assert r_mkt.status_code == 200
    stocks_list = r_mkt.json()["stocks"]
    # Pick a stock with price < 80 RMB so 1 lot (100 shares) respects 15% single-stock risk limit
    first_code = next(s["code"] for s in stocks_list if s.get("close") and 2.0 < s["close"] < 80.0)
    r_k = client.get(f"/api/market/stock/{first_code}")
    assert r_k.status_code == 200
    assert len(r_k.json()["kline"]["ohlc"]) > 50

    # Paper trading buy + Pre-Trade Risk Guard + T+1 enforcement check
    paper_engine.reset_account(initial_cash=200_000.0)
    r_pre = client.post("/api/paper/precheck", json={"code": first_code, "side": "BUY", "shares": 100})
    assert r_pre.status_code == 200
    assert r_pre.json()["check"]["approved"] is True
    # Oversized order must be blocked by Pre-Trade Risk Guard!
    r_over = client.post("/api/paper/order", json={"code": first_code, "side": "BUY", "shares": 50000})
    assert r_over.status_code == 400
    r_buy = client.post("/api/paper/order", json={"code": first_code, "side": "BUY", "shares": 100})
    assert r_buy.status_code == 200
    # Selling same day must be blocked by A-share T+1!
    r_sell = client.post("/api/paper/order", json={"code": first_code, "side": "SELL", "shares": 100})
    assert r_sell.status_code == 400
    paper_engine.reset_account(initial_cash=200_000.0)

    assert client.get("/api/scheduler/config").status_code == 200
    assert client.get("/api/auto-research/status").status_code == 200
    r_doc = client.get("/api/system/doctor")
    assert r_doc.status_code == 200
    assert r_doc.json()["doctor"]["health_score"] >= 70
    assert client.get("/api/system/logs").status_code == 200
    r_radar = client.get(f"/api/risk-radar/scan?live_news=false&codes={first_code}")
    assert r_radar.status_code == 200
    assert r_radar.json()["radar"]["summary"]["total"] == 1
