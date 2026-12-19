"""Production Data Integrity & Health Auditor (Data Doctor)."""
from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from backend.core import config
from backend.core.data_store import MarketBundle


def run_data_doctor(bundle: MarketBundle) -> dict[str, Any]:
    """Audit universe freshness, bar completeness, extreme price jumps, PIT financials, and disk cache."""
    close = bundle.fields["close"]
    ret1 = bundle.fields["ret1"]
    issues: list[dict[str, str]] = []
    score = 100

    # 1. Index vs Stock staleness check
    stock_end = str(bundle.dates[-1])
    idx_end = str(bundle.index_data["000300"].index[-1]) if "000300" in bundle.index_data else stock_end
    if stock_end < idx_end:
        issues.append({"severity": "WARN", "code": "STALE_STOCKS", "detail": f"个股行情截止 {stock_end}，落后沪深300 ({idx_end})"})
        score -= 8

    # 2. Sparse stocks check (< 250 bars)
    bar_counts = close.notna().sum(axis=0)
    sparse = bar_counts[bar_counts < 250]
    if len(sparse) > 0:
        issues.append({"severity": "INFO", "code": "SPARSE_BARS", "detail": f"{len(sparse)} 只次新股有效交易日不足 250 天（回测会自动按上市满60日过滤）"})

    # 3. Extreme unadjusted split / anomaly check (|ret1| > 0.35 on non-first day)
    extreme_mask = ret1.abs() > 0.35
    n_extreme = int(extreme_mask.sum().sum())
    if n_extreme > 50:
        issues.append({"severity": "WARN", "code": "EXTREME_JUMPS", "detail": f"检测到 {n_extreme} 处单日涨跌幅超 35% 异常点（可能含复权/新股首日）"})
        score -= 5

    # 4. PIT Financials & Industry Coverage
    s = bundle.summary()
    if s["roe_coverage"] < 0.65:
        issues.append({"severity": "WARN", "code": "LOW_ROE_COV", "detail": f"PIT 财报 ROE 覆盖率偏低 ({s['roe_coverage']*100:.1f}%)"})
        score -= 10
    if s["industry_coverage"] < 0.85:
        issues.append({"severity": "WARN", "code": "LOW_IND_COV", "detail": f"行业分类覆盖率 {s['industry_coverage']*100:.1f}%"})
        score -= 5
    if s["n_financial_quarters"] < 12:
        issues.append({"severity": "WARN", "code": "FEW_QUARTERS", "detail": f"仅缓存 {s['n_financial_quarters']} 个季度财报"})
        score -= 10

    # 5. Stale tail stocks (stocks missing latest 10 trading days — delisted/suspended/stale CSI300 files)
    tail_missing = int(close.iloc[-10:].isna().all(axis=0).sum())
    if tail_missing > 0:
        issues.append({
            "severity": "INFO",
            "code": "TAIL_INACTIVE",
            "detail": f"{tail_missing} 只股票在最近 10 个交易日无新行情（停牌或旧缓存待增量同步）",
        })

    # Disk footprint
    total_bytes = sum(p.stat().st_size for p in config.DATA_DIR.rglob("*") if p.is_file())
    return {
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "health_score": max(0, score),
        "status": "HEALTHY" if score >= 85 else ("DEGRADED" if score >= 65 else "CRITICAL"),
        "universe": {
            "n_stocks": s["n_stocks"],
            "n_dates": s["n_dates"],
            "date_start": s["date_start"],
            "date_end": s["date_end"],
            "index_end": idx_end,
            "n_industries": s["n_industries"],
            "n_financial_quarters": s["n_financial_quarters"],
            "roe_coverage": s["roe_coverage"],
            "ep_coverage": s["ep_coverage"],
            "industry_coverage": s["industry_coverage"],
            "tail_inactive_stocks": tail_missing,
            "extreme_return_cells": n_extreme,
            "disk_mb": round(total_bytes / (1024 ** 2), 1),
        },
        "issues": issues,
    }
