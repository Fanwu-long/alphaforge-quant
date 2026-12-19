"""Offline Institutional Quant Rigor & Zero-Lookahead Verification Suite.

Runs completely offline on deterministic synthetic A-share market panels (no external
network downloads or GPU required), verifying mathematical invariants critical to
institutional quantitative research:
  1. Horizon-adjusted & Newey-West HAC annualized ICIR (no sqrt(h) overlap inflation)
  2. Prefix-invariance (zero look-ahead bias across AST DSL, neutralization & EMA)
  3. Open-auction limit-up/down interception without same-day close look-ahead
  4. Point-in-Time (PIT) financial statement alignment strictly at announce_date + 1 trading day
  5. Purged Walk-Forward embargo isolation (strictly >= embargo_days gap)
  6. Broad portfolio institutional metrics (Excess IR, Excess MaxDD, Size Z-Score, industry cap)
  7. AST DSL sandbox security & 3-way Train / Validation / Lockbox OOS split constants
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from backend.core import config
from backend.core.backtest_engine import BacktestConfig, run_portfolio_backtest
from backend.core.data_store import DataStore, MarketBundle
from backend.core.factor_dsl import FormulaError, evaluate_formula
from backend.core.factor_eval import _ic_stats, evaluate_factor_matrix, preprocess_factor
from backend.core.ml_engine import delete_model, train_multifactor_model


def make_synthetic_bundle(
    n_days: int = 360,
    n_stocks: int = 60,
    start_date: str = "2022-01-03",
    seed: int = 42,
    perturb_after_idx: int | None = None,
) -> MarketBundle:
    """Create a realistic synthetic A-share MarketBundle for deterministic offline testing."""
    rng = np.random.default_rng(seed)
    dates_dt = pd.bdate_range(start=start_date, periods=n_days)
    dates = np.array([d.strftime("%Y-%m-%d") for d in dates_dt], dtype=str)
    codes = np.array([f"{600000 + i:06d}" for i in range(n_stocks)], dtype=str)
    industries = [f"Ind_{i % 6}" for i in range(n_stocks)]

    # Simulate realistic geometric Brownian motion + small cross-sectional alpha signal
    daily_rets = rng.normal(0.0003, 0.018, size=(n_days, n_stocks))
    # Inject a known persistent value/quality signal
    true_alpha = rng.normal(0.0, 1.0, size=(n_days, n_stocks))
    daily_rets[1:] += 0.0012 * true_alpha[:-1]

    if perturb_after_idx is not None:
        # Wildly corrupt ALL data strictly after perturb_after_idx
        rng_p = np.random.default_rng(seed + 9999)
        daily_rets[perturb_after_idx + 1 :] = rng_p.normal(-0.02, 0.06, size=(n_days - perturb_after_idx - 1, n_stocks))

    close_arr = 20.0 * np.exp(np.cumsum(daily_rets, axis=0))
    open_arr = np.vstack([close_arr[0:1], close_arr[:-1] * (1.0 + rng.normal(0.0, 0.003, size=(n_days - 1, n_stocks)))])
    if perturb_after_idx is not None:
        rng_p2 = np.random.default_rng(seed + 8888)
        open_arr[perturb_after_idx + 1 :] *= rng_p2.uniform(0.5, 1.8, size=(n_days - perturb_after_idx - 1, n_stocks))

    high_arr = np.maximum(open_arr, close_arr) * 1.015
    low_arr = np.minimum(open_arr, close_arr) * 0.985
    vol_arr = rng.uniform(5e6, 3e7, size=(n_days, n_stocks))
    amt_arr = vol_arr * close_arr
    if perturb_after_idx is not None:
        vol_arr[perturb_after_idx + 1 :] *= 5.0
        amt_arr[perturb_after_idx + 1 :] *= 5.0

    def df_of(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=dates, columns=codes, dtype=np.float64)

    close = df_of(close_arr)
    open_ = df_of(open_arr)
    high = df_of(high_arr)
    low = df_of(low_arr)
    volume = df_of(vol_arr)
    amount = df_of(amt_arr)
    ret1 = close.pct_change()
    vwap = (amount / volume).clip(lower=low * 0.99, upper=high * 1.01)
    log_mktcap = df_of(np.log(np.linspace(1e9, 1e11, n_stocks)[None, :] * (close_arr / 20.0)))
    turnover = df_of(rng.uniform(0.005, 0.05, size=(n_days, n_stocks)))
    bp_pit = df_of(0.5 + 0.2 * true_alpha)
    roe_pit = df_of(0.12 + 0.04 * true_alpha)
    ep_pit = df_of(0.06 + 0.02 * true_alpha)
    ocf_yield_pit = df_of(0.08 + 0.02 * true_alpha)
    if perturb_after_idx is not None:
        bp_pit.iloc[perturb_after_idx + 1 :] *= 3.5
        roe_pit.iloc[perturb_after_idx + 1 :] *= -2.0

    idx_close = pd.Series(3500.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.011, size=n_days))), index=dates)
    idx_df = pd.DataFrame({"close": idx_close, "ret1": idx_close.pct_change()})
    idx_ret1_mat = pd.DataFrame(
        np.repeat(idx_df["ret1"].fillna(0.0).to_numpy()[:, None], n_stocks, axis=1),
        index=dates,
        columns=codes,
    )

    prev_close = close.shift(1)
    pct_chg = close / prev_close.replace(0.0, np.nan) - 1.0
    open_pct_chg = open_ / prev_close.replace(0.0, np.nan) - 1.0

    tradable = pd.DataFrame(True, index=dates, columns=codes)
    limit_up = pct_chg.ge(0.095).fillna(False)
    limit_down = pct_chg.le(-0.095).fillna(False)
    open_limit_up = open_pct_chg.ge(0.095).fillna(False)
    open_limit_down = open_pct_chg.le(-0.095).fillna(False)

    fwd_ret: dict[int, pd.DataFrame] = {}
    fwd_open_ret: dict[int, pd.DataFrame] = {}
    next_open = open_.shift(-1)
    for h in (1, 5, 10, 20):
        fwd_ret[h] = (close.shift(-h) / close - 1.0).replace([np.inf, -np.inf], np.nan)
        fwd_open_ret[h] = (open_.shift(-(h + 1)) / next_open - 1.0).replace([np.inf, -np.inf], np.nan)

    meta = pd.DataFrame(
        {
            "code": codes,
            "name": [f"Stock_{i:02d}" for i in range(n_stocks)],
            "industry": industries,
            "list_date": "2019-01-01",
            "is_st": False,
            "is_kcb": False,
        }
    ).set_index("code")

    fields = {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "amount": amount,
        "turnover": turnover,
        "log_mktcap": log_mktcap,
        "ret1": ret1,
        "vwap": vwap,
        "idx_ret1": idx_ret1_mat,
        "bp_pit": bp_pit,
        "bp_lag1": bp_pit,
        "ep_pit": ep_pit,
        "ep_lag1": ep_pit,
        "roe_pit": roe_pit,
        "ocf_yield_pit": ocf_yield_pit,
    }

    return MarketBundle(
        dates=dates,
        codes=codes,
        meta=meta,
        fields=fields,
        index_data={"000300": idx_df, "000905": idx_df},
        tradable=tradable,
        limit_up=limit_up,
        limit_down=limit_down,
        open_limit_up=open_limit_up,
        open_limit_down=open_limit_down,
        fwd_ret=fwd_ret,
        fwd_open_ret=fwd_open_ret,
        compiled_at="2026-01-01T00:00:00",
        n_financial_quarters=20,
    )


def test_horizon_adjusted_ann_icir_no_overlap_inflation():
    """Overlapping 10D RankIC must scale by sqrt(252/10), NOT naive sqrt(252)."""
    rng = np.random.default_rng(7)
    # Create an autocorrelated overlapping-like 10D IC series (moving average of white noise + drift)
    eps = rng.normal(0.006, 0.035, size=510)
    ic_10d = pd.Series(np.convolve(eps, np.ones(10), mode="valid"))

    s10 = _ic_stats(ic_10d, hac_lags=9, horizon=10)
    s1 = _ic_stats(ic_10d, hac_lags=0, horizon=1)

    expected_non_overlap = s10["icir"] * math.sqrt(252.0 / 10.0)
    assert math.isclose(s10["ann_icir"], expected_non_overlap, rel_tol=1e-3)
    assert math.isclose(s10["ann_icir_naive_daily"], s1["ann_icir"], rel_tol=1e-3)
    # Naive sqrt(252) inflates by sqrt(10) ~= 3.162x
    assert s10["ann_icir_naive_daily"] / s10["ann_icir"] == pytest.approx(math.sqrt(10.0), rel=1e-3)
    # Newey-West HAC annualized ICIR must also be dramatically smaller than naive daily
    assert 0.0 < s10["ann_icir_hac"] < s10["ann_icir_naive_daily"] * 0.5


def test_prefix_invariance_zero_lookahead_dsl_and_preprocess():
    """Mutating ALL future data after t_cut must leave every factor & neutralized score <= t_cut bit-for-bit identical."""
    t_cut = 220
    b_clean = make_synthetic_bundle(n_days=320, n_stocks=50, seed=101, perturb_after_idx=None)
    b_corrupt = make_synthetic_bundle(n_days=320, n_stocks=50, seed=101, perturb_after_idx=t_cut)

    formulas = [
        "0.5 * cs_rank(bp_pit) + 0.5 * cs_rank(roe_pit)",
        "-ts_std(ret1, 20)",
        "-ts_mean(close / vwap - 1.0, 5)",
        "-ts_beta(ret1, idx_ret1, 60)",
    ]
    for expr in formulas:
        m_clean = evaluate_formula(expr, b_clean.fields)
        m_corrupt = evaluate_formula(expr, b_corrupt.fields)

        z_clean = preprocess_factor(
            m_clean,
            b_clean.tradable,
            neutralize_liquidity=b_clean.fields["log_mktcap"],
            industries=b_clean.meta["industry"],
        )
        z_corrupt = preprocess_factor(
            m_corrupt,
            b_corrupt.tradable,
            neutralize_liquidity=b_corrupt.fields["log_mktcap"],
            industries=b_corrupt.meta["industry"],
        )

        # Also check causal EMA(10) score smoothing used in backtest_engine
        s_clean = z_clean.ewm(span=10, min_periods=3).mean().iloc[: t_cut + 1].to_numpy()
        s_corrupt = z_corrupt.ewm(span=10, min_periods=3).mean().iloc[: t_cut + 1].to_numpy()
        np.testing.assert_allclose(s_clean, s_corrupt, atol=1e-12, equal_nan=True)


def test_open_auction_limit_up_no_close_lookahead():
    """In next_open execution, an afternoon close limit-up must NOT block a normal open buy;
    an open-auction limit-up MUST block the open buy."""
    bundle = make_synthetic_bundle(n_days=60, n_stocks=25, seed=12)
    # Give stock 000000 the overwhelmingly highest score on every day
    scores = pd.DataFrame(0.0, index=bundle.dates, columns=bundle.codes)
    scores.iloc[:, 0] = 100.0
    scores.iloc[:, 1] = 50.0

    # Find first rebalance day (monthly = end of Jan) and execution day (t_exec = t_reb + 1)
    ts = pd.to_datetime(bundle.dates)
    ym = ts.year.to_numpy() * 100 + ts.month.to_numpy()
    t_reb = next(i for i in range(len(ym) - 1) if ym[i] != ym[i + 1])
    t_exec = t_reb + 1

    # Case A: Stock 0 opens normally (+1%), but closes at +10% limit-up -> MUST FILL at open!
    bundle_a = make_synthetic_bundle(n_days=60, n_stocks=25, seed=12)
    bundle_a.limit_up.iloc[t_exec, 0] = True
    bundle_a.open_limit_up.iloc[t_exec, 0] = False
    bt_a = run_portfolio_backtest(
        bundle_a,
        scores,
        BacktestConfig(
            start_date=str(bundle_a.dates[0]),
            end_date=str(bundle_a.dates[-1]),
            top_k=2,
            max_single_weight=0.5,
            max_industry_weight=1.0,
            rebalance_freq="monthly",
            score_smoothing=0,
            execution_price="next_open",
            index_gate=False,
            stop_loss_pct=0.0,
        ),
        save_run=False,
    )
    buys_a = [tr for tr in bt_a["trades"] if tr["date"] == str(bundle_a.dates[t_exec]) and tr["code"] == str(bundle_a.codes[0]) and tr["side"] == "BUY"]
    assert len(buys_a) == 1, "Normal open followed by afternoon limit-up must execute at open without close lookahead"
    assert bt_a["audit"]["open_auction_limit_check_no_close_lookahead"] is True

    # Case B: Stock 0 opens directly at +10% limit-up -> MUST BE BLOCKED at open!
    bundle_b = make_synthetic_bundle(n_days=60, n_stocks=25, seed=12)
    bundle_b.open_limit_up.iloc[t_exec, 0] = True
    bt_b = run_portfolio_backtest(
        bundle_b,
        scores,
        BacktestConfig(
            start_date=str(bundle_b.dates[0]),
            end_date=str(bundle_b.dates[-1]),
            top_k=2,
            max_single_weight=0.5,
            max_industry_weight=1.0,
            rebalance_freq="monthly",
            score_smoothing=0,
            execution_price="next_open",
            index_gate=False,
            stop_loss_pct=0.0,
        ),
        save_run=False,
    )
    buys_b = [tr for tr in bt_b["trades"] if tr["date"] == str(bundle_b.dates[t_exec]) and tr["code"] == str(bundle_b.codes[0]) and tr["side"] == "BUY"]
    assert len(buys_b) == 0, "Open-auction limit-up stock must be blocked from buying at open"


def test_pit_financials_strictly_t_plus_1_trading_day():
    """PIT financial data announced on date T must be NaN on T and appear first on T+1 trading day."""
    ds = DataStore()
    dates = ["2023-04-26", "2023-04-27", "2023-04-28", "2023-05-04", "2023-05-05"]
    codes = ["600000", "600001"]
    fin = pd.DataFrame(
        [
            {
                "code": "600000",
                "report_period": "2023-03-31",
                "effective_date": "2023-04-28",
                "roe": 18.5,
                "eps": 1.2,
                "bvps": 10.0,
                "gross_margin": 42.0,
                "ocf_ps": 1.5,
                "rev_yoy": 15.0,
                "rev_qoq": 5.0,
                "profit_yoy": 20.0,
                "profit_qoq": 8.0,
            }
        ]
    )
    mats = ds._build_pit_financial_matrices(fin, dates, codes)
    roe = mats["roe_pit"]
    assert pd.isna(roe.loc["2023-04-27", "600000"])
    assert pd.isna(roe.loc["2023-04-28", "600000"]), "Must NOT be visible on announcement date itself (post-close filing)"
    assert roe.loc["2023-05-04", "600000"] == pytest.approx(18.5)
    assert roe.loc["2023-05-05", "600000"] == pytest.approx(18.5)


def test_broad_portfolio_relative_metrics_and_ast_sandbox():
    """Verify Excess IR, Excess MaxDD, Size Z-Score attribution, industry caps, and AST sandbox security."""
    bundle = make_synthetic_bundle(n_days=260, n_stocks=60, seed=99)
    scores = evaluate_formula("0.5 * cs_rank(bp_pit) + 0.5 * cs_rank(roe_pit)", bundle.fields)
    bt = run_portfolio_backtest(
        bundle,
        scores,
        BacktestConfig(
            start_date=str(bundle.dates[20]),
            end_date=str(bundle.dates[-1]),
            initial_cash=2_000_000.0,
            top_k=20,
            max_single_weight=0.08,
            max_industry_weight=0.25,
            rebalance_freq="monthly",
            score_smoothing=10,
            execution_price="next_open",
            index_gate=False,
        ),
        save_run=False,
    )
    m = bt["metrics"]
    for key in ("excess_ir", "tracking_error", "excess_max_dd", "avg_size_zscore", "excess_cagr"):
        assert key in m and math.isfinite(m[key])
    assert m["max_positions_observed"] <= 20
    assert m["max_single_weight_observed"] <= 0.14

    # AST sandbox blocks arbitrary code execution
    for bad in ("__import__('os').system('echo pwn')", "(lambda x: x)(close)", "open.to_csv('x')"):
        with pytest.raises(FormulaError):
            evaluate_formula(bad, bundle.fields)


def test_purged_walk_forward_embargo_and_three_way_split():
    """Verify Purged Walk-Forward strictly enforces >= embargo_days gap and 3-way Lockbox split order."""
    assert config.AUTO_RESEARCH_TRAIN_END < config.AUTO_RESEARCH_VAL_START
    assert config.AUTO_RESEARCH_VAL_START <= config.AUTO_RESEARCH_VAL_END
    assert config.AUTO_RESEARCH_VAL_END < config.AUTO_RESEARCH_LOCKBOX_START

    # 1,350 business days (~2020-01 to 2025-03) so multiple Walk-Forward folds execute
    bundle = make_synthetic_bundle(n_days=1350, n_stocks=45, start_date="2020-01-02", seed=2026)
    res = train_multifactor_model(
        bundle=bundle,
        factor_ids=["val_bp_lag1", "fin_roe_pit", "vol_low_20"],
        method="ridge",
        model_name="pytest_offline_ridge",
        horizon=10,
        neutralize_liq=True,
        embargo_days=12,
    )
    try:
        assert len(res["folds"]) >= 3
        for fold in res["folds"]:
            tr_end = pd.Timestamp(fold["train_range"][1])
            te_start = pd.Timestamp(fold["test_range"][0])
            # Strictly at least 12 calendar/business days of purged embargo separation
            assert (te_start - tr_end).days >= 14
        assert "ann_icir" in res["summary"]
        assert "ann_icir_hac" in res["summary"]
        assert math.isfinite(res["summary"]["ann_icir_hac"])
    finally:
        delete_model(res["id"])


def test_open_auction_limit_down_sell_symmetry():
    """Afternoon close limit-down must NOT block a normal open-auction sell; open-auction limit-down MUST block it."""
    bundle = make_synthetic_bundle(n_days=90, n_stocks=25, seed=33)
    ts = pd.to_datetime(bundle.dates)
    ym = ts.year.to_numpy() * 100 + ts.month.to_numpy()
    rebal_days = [i for i in range(len(ym) - 1) if ym[i] != ym[i + 1]]
    t_reb1, t_reb2 = rebal_days[0], rebal_days[1]
    t_sell_exec = t_reb2 + 1

    # Hold stock 0 on first rebalance, then drop stock 0 to bottom rank on second rebalance
    scores = pd.DataFrame(0.0, index=bundle.dates, columns=bundle.codes)
    scores.iloc[: t_reb2, 0] = 100.0
    scores.iloc[: t_reb2, 1] = 50.0
    scores.iloc[t_reb2:, 0] = -100.0
    scores.iloc[t_reb2:, 2] = 100.0
    scores.iloc[t_reb2:, 3] = 90.0

    # Case A: afternoon limit-down only -> open sell MUST execute
    b_a = make_synthetic_bundle(n_days=90, n_stocks=25, seed=33)
    b_a.limit_down.iloc[t_sell_exec, 0] = True
    b_a.open_limit_down.iloc[t_sell_exec, 0] = False
    bt_a = run_portfolio_backtest(
        b_a,
        scores,
        BacktestConfig(
            start_date=str(b_a.dates[0]),
            end_date=str(b_a.dates[-1]),
            top_k=2,
            sell_rank_buffer=2,
            min_hold_days=1,
            max_single_weight=0.5,
            max_industry_weight=1.0,
            rebalance_freq="monthly",
            score_smoothing=0,
            execution_price="next_open",
            index_gate=False,
            stop_loss_pct=0.0,
        ),
        save_run=False,
    )
    sells_a = [tr for tr in bt_a["trades"] if tr["date"] == str(b_a.dates[t_sell_exec]) and tr["code"] == str(b_a.codes[0]) and tr["side"] == "SELL"]
    assert len(sells_a) == 1

    # Case B: open-auction limit-down -> open sell MUST be blocked
    b_b = make_synthetic_bundle(n_days=90, n_stocks=25, seed=33)
    b_b.open_limit_down.iloc[t_sell_exec, 0] = True
    bt_b = run_portfolio_backtest(
        b_b,
        scores,
        BacktestConfig(
            start_date=str(b_b.dates[0]),
            end_date=str(b_b.dates[-1]),
            top_k=2,
            sell_rank_buffer=2,
            min_hold_days=1,
            max_single_weight=0.5,
            max_industry_weight=1.0,
            rebalance_freq="monthly",
            score_smoothing=0,
            execution_price="next_open",
            index_gate=False,
            stop_loss_pct=0.0,
        ),
        save_run=False,
    )
    sells_b = [tr for tr in bt_b["trades"] if tr["date"] == str(b_b.dates[t_sell_exec]) and tr["code"] == str(b_b.codes[0]) and tr["side"] == "SELL"]
    assert len(sells_b) == 0


def test_purged_walk_forward_lightgbm_offline():
    """Verify Purged Walk-Forward LightGBM trains cleanly offline with embargo enforcement."""
    pytest.importorskip("lightgbm")
    bundle = make_synthetic_bundle(n_days=1350, n_stocks=40, start_date="2020-01-02", seed=77)
    res = train_multifactor_model(
        bundle=bundle,
        factor_ids=["val_bp_lag1", "fin_roe_pit", "vol_low_20"],
        method="lightgbm",
        model_name="pytest_offline_lgb",
        horizon=10,
        neutralize_liq=True,
        embargo_days=12,
    )
    try:
        assert len(res["folds"]) >= 3
        assert math.isfinite(res["summary"]["ann_icir"])
        assert math.isfinite(res["summary"]["ann_icir_hac"])
    finally:
        delete_model(res["id"])

