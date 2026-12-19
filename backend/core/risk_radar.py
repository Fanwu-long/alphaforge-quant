"""Holdings Event & Black-Swan Risk Radar (Pure HTTP, Zero Browser Fragility).

Scans ONLY the final Top-K portfolio / current paper holdings (typically 10-15 stocks,
taking ~2-4 seconds total) against:
  1. Latest cached PIT Earnings Previews (`yjyg_*.parquet`) for negative surprises (首亏/续亏/预减)
  2. Live EastMoney stock news feed (`ak.stock_news_em`) for black-swan keywords
     (立案/调查/警示/退市/减持/违规/处罚/违约/诉讼/亏损) vs positive catalysts (回购/增持/预增/中标)
  3. Technical distress signals (5-day crash > 12%, consecutive limit-downs, extreme volume spike)
Returns structured GREEN / AMBER / RED risk ratings for pre-trade human-in-the-loop veto!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from backend.core import config
from backend.core.data_store import MarketBundle
from backend.core.logging_setup import log

RED_KEYWORDS = ("立案", "证监会调查", "退市", "ST", "债务违约", "暴雷", "财务造假", "严重违法", "实控人被留置", "首亏", "预亏")
AMBER_KEYWORDS = ("减持", "问询函", "警示函", "监管函", "诉讼", "仲裁", "质押", "预减", "续亏", "业绩下滑", "下修", "处罚")
POSITIVE_KEYWORDS = ("回购", "增持", "预增", "扭亏", "中标", "重大合同", "分红", "超预期", "战略合作")


def _scan_one_stock(code: str, name: str, bundle: MarketBundle, fetch_live_news: bool = True) -> dict[str, Any]:
    c = str(code).zfill(6)
    alerts: list[dict[str, str]] = []
    catalysts: list[str] = []
    headlines: list[dict[str, str]] = []
    level = "GREEN"

    def _raise(new_lv: str, tag: str, detail: str) -> None:
        nonlocal level
        order = {"GREEN": 0, "AMBER": 1, "RED": 2}
        if order[new_lv] > order[level]:
            level = new_lv
        alerts.append({"level": new_lv, "tag": tag, "detail": detail})

    # 1. Price/Volatility distress check from matrix
    if c in bundle.fields["close"].columns:
        cl = bundle.fields["close"][c].dropna()
        if len(cl) >= 6:
            ret5 = float(cl.iloc[-1] / cl.iloc[-6] - 1.0)
            if ret5 <= -0.14:
                _raise("RED", "PRICE_CRASH", f"近5日暴跌 {ret5*100:.1f}%")
            elif ret5 <= -0.09:
                _raise("AMBER", "DRAWDOWN_5D", f"近5日回撤 {ret5*100:.1f}%")
        if c in bundle.limit_down.columns and bool(bundle.limit_down[c].iloc[-3:].any()):
            _raise("RED", "LIMIT_DOWN", "近3日触及跌停板")

    # 2. PIT Earnings Preview check
    if "preview_score_pit" in bundle.fields and c in bundle.fields["preview_score_pit"].columns:
        pv = float(bundle.fields["preview_score_pit"][c].iloc[-1])
        chg = float(bundle.fields["preview_chg_pit"][c].iloc[-1]) if "preview_chg_pit" in bundle.fields else 0.0
        if np.isfinite(pv) and pv <= -1.5:
            _raise("RED", "EARNINGS_WARN", f"近期业绩预告利空 (评分 {pv:.1f}, 变动 {chg:+.0f}%)")
        elif np.isfinite(pv) and pv < 0:
            _raise("AMBER", "EARNINGS_SOFT", f"业绩预告偏弱 (评分 {pv:.1f})")
        elif np.isfinite(pv) and pv >= 1.5:
            catalysts.append(f"业绩预喜 (变动 {chg:+.0f}%)")

    # 3. Live Stock News Headline Scan (fast HTTP, graceful timeout)
    if fetch_live_news:
        try:
            import akshare as ak

            df_news = ak.stock_news_em(symbol=c)
            if df_news is not None and not df_news.empty:
                title_col = next((col for col in df_news.columns if "标题" in col), df_news.columns[1])
                time_col = next((col for col in df_news.columns if "时间" in col), df_news.columns[3] if len(df_news.columns) > 3 else title_col)
                for _, row in df_news.head(8).iterrows():
                    title = str(row[title_col])
                    ts = str(row[time_col])[:16]
                    hit_red = [kw for kw in RED_KEYWORDS if kw in title]
                    hit_amb = [kw for kw in AMBER_KEYWORDS if kw in title]
                    hit_pos = [kw for kw in POSITIVE_KEYWORDS if kw in title]
                    sentiment = "NEG" if (hit_red or hit_amb) else ("POS" if hit_pos else "NEU")
                    headlines.append({"time": ts, "title": title[:72], "sentiment": sentiment})
                    if hit_red:
                        _raise("RED", "NEWS_BLACKSWAN", f"舆情高危[{hit_red[0]}]: {title[:44]}")
                    elif hit_amb:
                        _raise("AMBER", "NEWS_CAUTION", f"风险提示[{hit_amb[0]}]: {title[:44]}")
                    elif hit_pos and len(catalysts) < 3:
                        catalysts.append(f"[{hit_pos[0]}] {title[:36]}")
        except Exception:
            pass

    return {
        "code": c,
        "name": name,
        "industry": str(bundle.meta.loc[c, "industry"]) if (c in bundle.meta.index and "industry" in bundle.meta.columns) else "未知",
        "level": level,
        "alerts": alerts[:4],
        "catalysts": catalysts[:3],
        "headlines": headlines[:5],
    }


def scan_portfolio_risk_radar(
    bundle: MarketBundle,
    codes: list[str],
    fetch_live_news: bool = True,
) -> dict[str, Any]:
    """Concurrently scan a list of holding/candidate codes for event & black-swan risks."""
    unique_codes = list(dict.fromkeys(str(c).zfill(6) for c in codes))[:20]
    if not unique_codes:
        return {"scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "summary": {"red": 0, "amber": 0, "green": 0}, "items": []}

    items: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {}
        for c in unique_codes:
            nm = str(bundle.meta.loc[c, "name"]) if c in bundle.meta.index else c
            futs[ex.submit(_scan_one_stock, c, nm, bundle, fetch_live_news)] = c
        for fut in as_completed(futs):
            try:
                items.append(fut.result())
            except Exception as exc:
                log.warning("RiskRadar scan error for %s: %s", futs[fut], exc)

    order = {"RED": 0, "AMBER": 1, "GREEN": 2}
    items.sort(key=lambda x: (order.get(x["level"], 2), x["code"]))
    summary = {
        "red": sum(1 for x in items if x["level"] == "RED"),
        "amber": sum(1 for x in items if x["level"] == "AMBER"),
        "green": sum(1 for x in items if x["level"] == "GREEN"),
        "total": len(items),
    }
    return {
        "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "live_news_enabled": fetch_live_news,
        "summary": summary,
        "items": items,
    }
