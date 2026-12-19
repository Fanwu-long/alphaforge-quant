"""Rigorous Factor Evaluation & Diagnostics Engine.

Computes cross-sectional RankIC, ICIR, Newey-West HAC t-stat, Train vs OOS split metrics,
yearly IC breakdown, 5-quantile layered NAV curves, IC decay across horizons,
autocorrelation (turnover proxy), and pairwise correlation matrices.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from backend.core import config
from backend.core.data_store import MarketBundle


def preprocess_factor(
    raw: pd.DataFrame,
    tradable: pd.DataFrame,
    neutralize_liquidity: pd.DataFrame | None = None,
    industries: pd.Series | None = None,
    mad_k: float = 3.0,
) -> pd.DataFrame:
    """Apply tradable mask, MAD winsorization, z-score, optional industry demeaning & size/liquidity neutralization."""
    x = raw.where(tradable).replace([np.inf, -np.inf], np.nan)
    med = x.median(axis=1)
    mad = x.sub(med, axis=0).abs().median(axis=1)
    bound = 1.4826 * mad * mad_k
    x = x.clip(lower=med - bound, upper=med + bound, axis=0)
    mean = x.mean(axis=1)
    std = x.std(axis=1).replace(0.0, np.nan)
    z = x.sub(mean, axis=0).div(std, axis=0)

    # Industry neutralization (cross-sectional demean within each industry with >= 3 valid stocks)
    if industries is not None:
        ind_aligned = industries.reindex(z.columns).fillna("未知")
        z_arr = z.to_numpy(dtype=np.float64).copy()
        for ind_name, grp in ind_aligned.groupby(ind_aligned):
            if ind_name == "未知" or len(grp) < 3:
                continue
            col_idx = [z.columns.get_loc(c) for c in grp.index]
            sub = z_arr[:, col_idx]
            with np.errstate(invalid="ignore"):
                cnt = np.sum(np.isfinite(sub), axis=1, keepdims=True)
                sum_v = np.nansum(sub, axis=1, keepdims=True)
                ind_mean = np.where(cnt >= 3, sum_v / np.where(cnt > 0, cnt, 1), 0.0)
                sub = np.where(cnt >= 3, sub - ind_mean, sub)
            z_arr[:, col_idx] = sub
        z = pd.DataFrame(z_arr, index=z.index, columns=z.columns)

    if neutralize_liquidity is not None:
        # Cross-sectional OLS residual against log_mktcap / log(amount)
        liq = neutralize_liquidity.where(z.notna())
        liq_m = liq.mean(axis=1)
        liq_d = liq.sub(liq_m, axis=0)
        z_d = z.sub(z.mean(axis=1), axis=0)
        cov = (z_d * liq_d).sum(axis=1)
        var = (liq_d * liq_d).sum(axis=1).replace(0.0, np.nan)
        beta = (cov / var).fillna(0.0)
        resid = z_d.sub(liq_d.mul(beta, axis=0))
        r_std = resid.std(axis=1).replace(0.0, np.nan)
        z = resid.sub(resid.mean(axis=1), axis=0).div(r_std, axis=0)

    return z


def daily_rank_ic_series(
    factor: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    min_obs: int = 30,
) -> pd.Series:
    """Vectorized daily cross-sectional Spearman RankIC (exact via rank + Pearson)."""
    mask = factor.notna() & fwd_ret.notna()
    cnt = mask.sum(axis=1)
    f_m = factor.where(mask)
    r_m = fwd_ret.where(mask)
    f_rank = f_m.rank(axis=1)
    r_rank = r_m.rank(axis=1)
    f_d = f_rank.sub(f_rank.mean(axis=1), axis=0)
    r_d = r_rank.sub(r_rank.mean(axis=1), axis=0)
    num = (f_d * r_d).sum(axis=1)
    den = np.sqrt((f_d * f_d).sum(axis=1) * (r_d * r_d).sum(axis=1)).replace(0.0, np.nan)
    ic = (num / den).where(cnt >= min_obs)
    return ic.dropna()


def newey_west_lrv_and_tstat(series: np.ndarray, lags: int = 9) -> tuple[float, float, float]:
    """Return (long_run_variance, Newey-West HAC t-statistic, two-sided p-value)."""
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 15:
        return 0.0, 0.0, 1.0
    mean = float(arr.mean())
    d = arr - mean
    gamma0 = float(np.dot(d, d) / n)
    L = min(lags, max(1, n // 4))
    var = gamma0
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        gk = float(np.dot(d[k:], d[:-k]) / n)
        var += 2.0 * w * gk
    if var <= 1e-18:
        return 0.0, 0.0, 1.0
    se = math.sqrt(var / n)
    t_val = mean / se
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), df=n - 1)))
    return float(var), float(t_val), p_val


def newey_west_tstat(series: np.ndarray, lags: int = 9) -> tuple[float, float]:
    """Newey-West HAC t-statistic and two-sided p-value for autocorrelated IC series."""
    _, t_val, p_val = newey_west_lrv_and_tstat(series, lags=lags)
    return t_val, p_val


def _ic_stats(ic: pd.Series, hac_lags: int = 9, horizon: int = 1) -> dict[str, Any]:
    """Compute cross-sectional IC summary with horizon-adjusted & HAC annualized ICIR.

    For overlapping h-day forward returns evaluated daily, multiplying daily ICIR by sqrt(252)
    inflates annualized ICIR by ~sqrt(h) due to (h-1)-day serial overlap. We therefore report:
      - ann_icir: non-overlapping period annualization, icir * sqrt(252 / horizon)
      - ann_icir_hac: Newey-West long-run variance adjusted, (mean_ic / sqrt(LRV)) * sqrt(252)
      - ann_icir_naive_daily: unadjusted icir * sqrt(252) kept only for diagnostic comparison
    """
    if ic.empty or len(ic) < 10:
        return {
            "n_days": int(len(ic)),
            "mean_ic": 0.0,
            "std_ic": 0.0,
            "icir": 0.0,
            "ann_icir": 0.0,
            "ann_icir_hac": 0.0,
            "ann_icir_naive_daily": 0.0,
            "t_stat_hac": 0.0,
            "p_value_hac": 1.0,
            "win_rate": 0.0,
        }
    arr = ic.to_numpy(dtype=np.float64)
    mean_ic = float(arr.mean())
    std_ic = float(arr.std(ddof=1))
    icir = float(mean_ic / std_ic) if std_ic > 1e-12 else 0.0
    eff_horizon = max(1, int(horizon))
    ann_icir = float(icir * math.sqrt(252.0 / eff_horizon))
    ann_icir_naive = float(icir * math.sqrt(252.0))
    lrv, t_hac, p_hac = newey_west_lrv_and_tstat(arr, lags=hac_lags)
    ann_icir_hac = float((mean_ic / math.sqrt(lrv)) * math.sqrt(252.0)) if lrv > 1e-18 else 0.0
    win_rate = float((arr > 0).mean())
    return {
        "n_days": int(len(arr)),
        "mean_ic": round(mean_ic, 6),
        "std_ic": round(std_ic, 6),
        "icir": round(icir, 6),
        "ann_icir": round(ann_icir, 4),
        "ann_icir_hac": round(ann_icir_hac, 4),
        "ann_icir_naive_daily": round(ann_icir_naive, 4),
        "t_stat_hac": round(t_hac, 4),
        "p_value_hac": round(p_hac, 6),
        "win_rate": round(win_rate, 4),
    }


def factor_autocorr(factor: pd.DataFrame, lag: int = 1) -> float:
    """Mean cross-sectional rank autocorrelation at lag days (measures stability / low turnover)."""
    r0 = factor.rank(axis=1)
    r1 = r0.shift(lag)
    mask = r0.notna() & r1.notna()
    a = r0.where(mask)
    b = r1.where(mask)
    ad = a.sub(a.mean(axis=1), axis=0)
    bd = b.sub(b.mean(axis=1), axis=0)
    num = (ad * bd).sum(axis=1)
    den = np.sqrt((ad * ad).sum(axis=1) * (bd * bd).sum(axis=1)).replace(0.0, np.nan)
    s = (num / den).dropna()
    return round(float(s.mean()), 4) if len(s) else 0.0


def quantile_analysis(
    factor: pd.DataFrame,
    fwd_ret_1d: pd.DataFrame,
    n_quantiles: int = 5,
    rebalance_step: int = 5,
) -> dict[str, Any]:
    """Compute realistic layered quantile portfolio curves (rebalanced every rebalance_step days)."""
    dates = factor.index.tolist()
    pct_rank = factor.rank(axis=1, pct=True)
    # Assign quantile 0..n_quantiles-1 on rebalance dates, forward-fill holdings between rebalances
    q_assign = pd.DataFrame(np.nan, index=factor.index, columns=factor.columns)
    for i in range(0, len(dates), rebalance_step):
        row = pct_rank.iloc[i]
        if row.notna().sum() < n_quantiles * 5:
            continue
        q = np.floor(row.clip(0.0, 0.999999) * n_quantiles)
        q_assign.iloc[i] = q
    q_hold = q_assign.ffill(limit=rebalance_step - 1)

    # Next-day close-to-close return aligned with holdings decided at close t (applied to t+1)
    r_next = fwd_ret_1d
    q_daily_rets: dict[str, pd.Series] = {}
    for q_idx in range(n_quantiles):
        mask = q_hold == q_idx
        daily_r = r_next.where(mask).mean(axis=1).fillna(0.0)
        q_daily_rets[f"Q{q_idx + 1}"] = daily_r

    univ_mean = r_next.where(q_hold.notna()).mean(axis=1).fillna(0.0)
    ls_ret = (q_daily_rets[f"Q{n_quantiles}"] - q_daily_rets["Q1"]) * 0.5
    top_excess = q_daily_rets[f"Q{n_quantiles}"] - univ_mean

    # Build NAV curves (downsample slightly if huge, keep every 2nd day or full ~1600 points)
    step_plot = max(1, len(dates) // 450)
    plot_idx = dates[::step_plot]
    if dates and plot_idx[-1] != dates[-1]:
        plot_idx.append(dates[-1])

    curves: dict[str, list[float]] = {}
    ann_rets: dict[str, float] = {}
    for name, s in {**q_daily_rets, "LS": ls_ret, "TopExcess": top_excess}.items():
        nav = (1.0 + s).cumprod()
        curves[name] = [round(float(v), 4) for v in nav.loc[plot_idx].to_numpy()]
        n_d = max(1, int((q_hold.notna().any(axis=1)).sum()))
        final_nav = float(nav.iloc[-1]) if len(nav) else 1.0
        ann_rets[name] = round((final_nav ** (252.0 / n_d) - 1.0) if final_nav > 0 else -1.0, 4)

    # Monotonicity: Spearman correlation between quantile index (1..5) and annualized return
    q_vals = [ann_rets[f"Q{i + 1}"] for i in range(n_quantiles)]
    mono = float(stats.spearmanr(np.arange(n_quantiles), q_vals).statistic) if len(set(q_vals)) > 1 else 0.0
    if not math.isfinite(mono):
        mono = 0.0

    return {
        "dates": plot_idx,
        "curves": curves,
        "ann_returns": ann_rets,
        "monotonicity": round(mono, 4),
        "q5_minus_q1_ann": round(ann_rets[f"Q{n_quantiles}"] - ann_rets["Q1"], 4),
    }


def grade_factor(
    oos_stats: dict[str, Any],
    full_stats: dict[str, Any],
    pos_years: int,
    total_years: int,
    monotonicity: float,
    coverage: float,
) -> tuple[str, str]:
    """Assign transparent institutional quality grade (A/B/C/Reject) with explanation."""
    if coverage < 0.45 or oos_stats["n_days"] < 120:
        return "Reject", "样本覆盖不足或样本外有效交易日过少"
    oos_ic = abs(oos_stats["mean_ic"])
    oos_ir = abs(oos_stats["icir"])
    full_ic = abs(full_stats["mean_ic"])
    same_sign = (oos_stats["mean_ic"] * full_stats["mean_ic"]) > 0
    yr_ratio = pos_years / max(1, total_years)
    # Direction-adjusted consistency
    if full_stats["mean_ic"] < 0:
        yr_ratio = (total_years - pos_years) / max(1, total_years)
        mono_ok = monotonicity <= -0.6
    else:
        mono_ok = monotonicity >= 0.6

    if same_sign and oos_ic >= 0.03 and oos_ir >= 0.20 and yr_ratio >= 0.70 and mono_ok:
        return "A", "样本外 RankIC/ICIR 强劲，年度一致性与分层单调性优秀"
    if same_sign and oos_ic >= 0.02 and oos_ir >= 0.12 and yr_ratio >= 0.55:
        return "B", "样本外具备稳定统计显著性，可纳入多因子候选池"
    if same_sign and (oos_ic >= 0.012 or full_ic >= 0.018) and abs(full_stats["t_stat_hac"]) >= 1.6:
        return "C", "具备一定弱预测力，建议与其他正交因子组合使用"
    return "Reject", "样本外显著性不足或年度不稳定，不建议单独实盘"


def evaluate_factor_matrix(
    factor_raw: pd.DataFrame,
    bundle: MarketBundle,
    horizon: int = config.DEFAULT_HORIZON,
    train_end: str = config.DEFAULT_TRAIN_END,
    oos_start: str = config.DEFAULT_OOS_START,
    neutralize_liq: bool = False,
    label_mode: str = "open",
    include_quantiles: bool = True,
) -> dict[str, Any]:
    """Run full institutional factor tearsheet on a 2D (Date x Code) factor matrix."""
    size_mat = bundle.fields.get("log_mktcap") if neutralize_liq else None
    ind_ser = bundle.meta["industry"] if (neutralize_liq and "industry" in bundle.meta.columns) else None
    z = preprocess_factor(factor_raw, bundle.tradable, neutralize_liquidity=size_mat, industries=ind_ser)

    # Pick execution-aligned label (T+1 open -> T+1+h open) or close-to-close
    ret_map = bundle.fwd_open_ret if label_mode == "open" else bundle.fwd_ret
    fwd = ret_map.get(horizon, ret_map[10])

    ic_full = daily_rank_ic_series(z, fwd)
    ic_train = ic_full[ic_full.index <= train_end]
    ic_oos = ic_full[ic_full.index >= oos_start]

    hac_lags = max(1, horizon - 1)
    full_s = _ic_stats(ic_full, hac_lags=hac_lags, horizon=horizon)
    train_s = _ic_stats(ic_train, hac_lags=hac_lags, horizon=horizon)
    oos_s = _ic_stats(ic_oos, hac_lags=hac_lags, horizon=horizon)

    # Yearly breakdown
    yearly: list[dict[str, Any]] = []
    if not ic_full.empty:
        years = pd.Series(ic_full.index).str.slice(0, 4).values
        for yr in sorted(set(years)):
            sub = ic_full[years == yr]
            s = _ic_stats(sub, hac_lags=hac_lags, horizon=horizon)
            yearly.append({
                "year": yr,
                "mean_ic": s["mean_ic"],
                "icir": s["icir"],
                "win_rate": s["win_rate"],
                "n_days": s["n_days"],
            })

    pos_years = sum(1 for y in yearly if y["mean_ic"] > 0)
    total_years = len(yearly)

    # Coverage relative to tradable cells
    tradable_cells = int(bundle.tradable.sum().sum())
    valid_cells = int((z.notna() & bundle.tradable).sum().sum())
    coverage = round(valid_cells / max(1, tradable_cells), 4)

    # Cumulative IC curve (downsampled for lightweight API response)
    cum_ic_s = ic_full.cumsum()
    step = max(1, len(cum_ic_s) // 450)
    ic_dates = cum_ic_s.index.tolist()[::step]
    if len(cum_ic_s) and ic_dates[-1] != cum_ic_s.index[-1]:
        ic_dates.append(cum_ic_s.index[-1])
    cum_ic_vals = [round(float(v), 5) for v in cum_ic_s.loc[ic_dates].to_numpy()]
    roll60_vals = [
        round(float(v), 5) if np.isfinite(v) else 0.0
        for v in ic_full.rolling(60, min_periods=20).mean().loc[ic_dates].to_numpy()
    ]

    # IC decay across horizons 1, 5, 10, 20
    decay: list[dict[str, Any]] = []
    for h in (1, 5, 10, 20):
        ic_h = daily_rank_ic_series(z, ret_map[h])
        st_h = _ic_stats(ic_h, hac_lags=max(1, h - 1), horizon=h)
        decay.append({"horizon": h, "mean_ic": st_h["mean_ic"], "icir": st_h["icir"], "ann_icir": st_h["ann_icir"]})

    # Factor autocorrelation
    ac1 = factor_autocorr(z, lag=1)
    ac5 = factor_autocorr(z, lag=5)

    # Quantile analysis
    q_res = (
        quantile_analysis(z, ret_map[1], n_quantiles=5, rebalance_step=max(1, min(horizon, 10)))
        if include_quantiles
        else {"dates": [], "curves": {}, "ann_returns": {}, "monotonicity": 0.0, "q5_minus_q1_ann": 0.0}
    )

    grade, verdict = grade_factor(oos_s, full_s, pos_years, total_years, q_res["monotonicity"], coverage)

    return {
        "horizon": horizon,
        "label_mode": label_mode,
        "neutralize_liq": neutralize_liq,
        "train_end": train_end,
        "oos_start": oos_start,
        "coverage": coverage,
        "direction": 1 if full_s["mean_ic"] >= 0 else -1,
        "grade": grade,
        "verdict": verdict,
        "full": full_s,
        "train": train_s,
        "oos": oos_s,
        "positive_years": pos_years,
        "total_years": total_years,
        "yearly": yearly,
        "cum_ic": {"dates": ic_dates, "values": cum_ic_vals, "rolling_60d": roll60_vals},
        "ic_decay": decay,
        "autocorr_1d": ac1,
        "autocorr_5d": ac5,
        "quantiles": q_res,
    }


def fast_ic_score(
    factor_raw: pd.DataFrame,
    tradable: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    train_end: str,
    oos_start: str,
) -> dict[str, float]:
    """Ultra-fast evaluation used inside Genetic Programming & Grid factor mining."""
    z = factor_raw.where(tradable).replace([np.inf, -np.inf], np.nan)
    valid_ratio = float(z.notna().sum().sum() / max(1, tradable.sum().sum()))
    if valid_ratio < 0.45:
        return {"valid": False, "coverage": valid_ratio}

    ic = daily_rank_ic_series(z, fwd_ret, min_obs=30)
    ic_tr = ic[ic.index <= train_end]
    ic_oos = ic[ic.index >= oos_start]
    if len(ic_tr) < 120 or len(ic_oos) < 100:
        return {"valid": False, "coverage": valid_ratio}

    tr_mean = float(ic_tr.mean())
    tr_std = float(ic_tr.std(ddof=1))
    tr_ir = tr_mean / tr_std if tr_std > 1e-12 else 0.0

    oos_mean = float(ic_oos.mean())
    oos_std = float(ic_oos.std(ddof=1))
    oos_ir = oos_mean / oos_std if oos_std > 1e-12 else 0.0

    # Check yearly stability on train set ONLY (strict anti-overfitting fitness!)
    tr_years = pd.Series(ic_tr.index).str.slice(0, 4).values
    yr_means = [float(ic_tr[tr_years == y].mean()) for y in sorted(set(tr_years))]
    if tr_mean >= 0:
        tr_yr_consistency = sum(1 for m in yr_means if m > 0) / max(1, len(yr_means))
    else:
        tr_yr_consistency = sum(1 for m in yr_means if m < 0) / max(1, len(yr_means))

    return {
        "valid": True,
        "coverage": round(valid_ratio, 4),
        "train_ic": round(tr_mean, 6),
        "train_icir": round(tr_ir, 6),
        "oos_ic": round(oos_mean, 6),
        "oos_icir": round(oos_ir, 6),
        "full_ic": round(float(ic.mean()), 6),
        "full_icir": round(float(ic.mean() / max(1e-12, ic.std(ddof=1))), 6),
        "train_yr_consistency": round(tr_yr_consistency, 4),
    }


def pairwise_factor_correlation(factors: dict[str, pd.DataFrame], sample_step: int = 5) -> dict[str, Any]:
    """Compute mean cross-sectional rank correlation matrix across a set of factor matrices."""
    names = list(factors.keys())
    k = len(names)
    if k == 0:
        return {"names": [], "matrix": []}
    # Sample dates every sample_step days and stack cross-sectional ranks
    ranked: dict[str, np.ndarray] = {}
    for name in names:
        df = factors[name].iloc[::sample_step]
        r = df.rank(axis=1, pct=True)
        r = r.sub(r.mean(axis=1), axis=0)
        ranked[name] = r.to_numpy(dtype=np.float64).ravel()

    mat = np.eye(k, dtype=np.float64)
    for i in range(k):
        ai = ranked[names[i]]
        for j in range(i + 1, k):
            aj = ranked[names[j]]
            m = np.isfinite(ai) & np.isfinite(aj)
            if m.sum() < 200:
                c = 0.0
            else:
                xi = ai[m]
                xj = aj[m]
                den = float(np.sqrt(np.dot(xi, xi) * np.dot(xj, xj)))
                c = float(np.dot(xi, xj) / den) if den > 1e-12 else 0.0
            mat[i, j] = mat[j, i] = round(c, 4)

    return {"names": names, "matrix": mat.tolist()}
