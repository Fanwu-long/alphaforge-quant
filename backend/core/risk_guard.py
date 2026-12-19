"""Institutional Pre-Trade Risk Control Engine & Broker Order CSV Exporter.

Every manual or automated order passes through PreTradeRiskGuard before execution:
1. Universe / ST / KCB / Suspension / Limit-Up / Limit-Down compliance
2. Lot-size (100-share integer) & Fat-finger notional cap
3. Max single-stock weight cap (prevents concentration blowups)
4. Max single-industry weight cap (prevents sector concentration)
5. Minimum cash reserve buffer check
6. A-share T+1 sellable shares verification
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
import io
from typing import Any

import numpy as np

from backend.core import config
from backend.core.data_store import MarketBundle


@dataclass
class RiskLimits:
    max_single_weight: float = 0.12
    max_industry_weight: float = 0.28
    min_cash_reserve_pct: float = 0.02
    max_single_order_notional: float = 100_000.0
    block_st_kcb: bool = True
    enforce_t1: bool = True
    enforce_lot_100: bool = True


class PreTradeRiskGuard:
    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()

    def check_order(
        self,
        bundle: MarketBundle,
        code: str,
        side: str,
        shares: int,
        cash: float,
        equity: float,
        positions: dict[str, dict[str, Any]],
        trade_date: str | None = None,
    ) -> dict[str, Any]:
        """Validate a single order against all institutional pre-trade compliance rules."""
        checks: list[dict[str, Any]] = []
        c = str(code).zfill(6)
        side_u = side.upper()
        last_date = trade_date or str(bundle.dates[-1])

        def _add(rule: str, passed: bool, detail: str) -> None:
            checks.append({"rule": rule, "passed": passed, "detail": detail})

        # 1. Universe existence
        in_uni = c in bundle.codes
        _add("UNIVERSE_CHECK", in_uni, f"{c} 在本地可交易股票池内" if in_uni else f"{c} 不在本地股票池")
        if not in_uni:
            return {"approved": False, "code": c, "side": side_u, "checks": checks, "reject_reason": f"{c} 不在本地股票池"}

        # 2. Lot size
        lot_ok = (shares >= config.DEFAULT_LOT_SIZE) and (shares % config.DEFAULT_LOT_SIZE == 0)
        _add("LOT_100_CHECK", lot_ok if self.limits.enforce_lot_100 else True, f"委托 {shares} 股 (整手100股)")

        # 3. ST / KCB & Tradability
        m_row = bundle.meta.loc[c] if c in bundle.meta.index else None
        is_st = bool(m_row["is_st"]) if m_row is not None else False
        is_kcb = bool(m_row["is_kcb"]) if m_row is not None else False
        ind = str(m_row["industry"]) if (m_row is not None and "industry" in m_row.index) else "未知"
        st_ok = (not is_st and not is_kcb) if self.limits.block_st_kcb else True
        _add("BOARD_ST_FILTER", st_ok, f"行业={ind}, ST={is_st}, 科创={is_kcb}")

        # 4. Price, Suspension & Limit Move
        px_series = bundle.fields["close"][c].dropna()
        px = float(px_series.iloc[-1]) if len(px_series) else 0.0
        vol_last = float(bundle.fields["volume"][c].iloc[-1]) if c in bundle.fields["volume"].columns else 0.0
        suspended = (px <= 0) or (not np.isfinite(vol_last)) or (vol_last <= 0)
        _add("SUSPENSION_CHECK", not suspended, f"最新价 ¥{px:.2f}, 成交量正常" if not suspended else "标的停牌或无有效行情")

        lim_up = bool(bundle.limit_up[c].iloc[-1]) if c in bundle.limit_up.columns else False
        lim_dn = bool(bundle.limit_down[c].iloc[-1]) if c in bundle.limit_down.columns else False
        lim_ok = (not lim_up) if side_u == "BUY" else (not lim_dn)
        _add("LIMIT_MOVE_GUARD", lim_ok, "未触及涨跌停拦截" if lim_ok else ("涨停禁止追买" if side_u == "BUY" else "跌停禁止追卖"))

        notional = shares * px
        if side_u == "BUY":
            # 5. Fat-finger notional cap
            ff_ok = notional <= max(self.limits.max_single_order_notional, equity * 0.4)
            _add("FAT_FINGER_CAP", ff_ok, f"委托金额 ¥{notional:,.0f}")

            # 6. Cash reserve check
            min_cash = equity * self.limits.min_cash_reserve_pct
            est_cost = notional * (1.0 + config.DEFAULT_SLIPPAGE + config.DEFAULT_COMMISSION_RATE) + config.DEFAULT_MIN_COMMISSION
            cash_ok = (cash - est_cost) >= min_cash - 1e-6
            _add("CASH_RESERVE_CHECK", cash_ok, f"买后剩余现金 ¥{cash - est_cost:,.0f} (保留底线 ¥{min_cash:,.0f})")

            # 7. Single-stock weight cap
            cur_mv = positions[c]["shares"] * px if c in positions else 0.0
            proj_w = (cur_mv + notional) / max(1.0, equity)
            w_ok = proj_w <= self.limits.max_single_weight + 0.015
            _add("SINGLE_STOCK_WEIGHT", w_ok, f"买后单票占比 {proj_w*100:.1f}% (上限 {self.limits.max_single_weight*100:.0f}%)")

            # 8. Industry weight cap
            ind_mv = sum(
                p["shares"] * p["last_price"]
                for p in positions.values()
                if p.get("industry", "未知") == ind
            )
            proj_ind_w = (ind_mv + notional) / max(1.0, equity)
            ind_ok = True if ind == "未知" else (proj_ind_w <= self.limits.max_industry_weight + 0.02)
            _add("INDUSTRY_CONCENTRATION", ind_ok, f"行业[{ind}]买后占比 {proj_ind_w*100:.1f}% (上限 {self.limits.max_industry_weight*100:.0f}%)")
        else:
            pos = positions.get(c)
            held = int(pos["shares"]) if pos else 0
            sellable = int(pos["sellable_shares"]) if pos else 0
            if pos and str(pos.get("buy_date", "")) < last_date:
                sellable = held
            t1_ok = (sellable >= shares) if self.limits.enforce_t1 else (held >= shares)
            _add("T1_SELLABLE_CHECK", t1_ok, f"可卖 {sellable} 股 / 拟卖 {shares} 股 (持仓 {held})")

        failed = [x for x in checks if not x["passed"]]
        return {
            "approved": len(failed) == 0,
            "code": c,
            "side": side_u,
            "shares": shares,
            "est_price": round(px, 3),
            "est_notional": round(notional, 2),
            "industry": ind,
            "checks": checks,
            "reject_reason": "; ".join(f"{x['rule']}: {x['detail']}" for x in failed) if failed else "",
        }


def export_orders_csv(orders: list[dict[str, Any]], fmt: str = "qmt") -> str:
    """Export target rebalance orders in broker-ready CSV format (QMT / PTrade / Standard)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    if fmt == "qmt":
        writer.writerow(["证券代码", "市场", "证券名称", "买卖方向", "委托数量", "参考价格", "预估金额", "调仓原因"])
        for o in orders:
            c = str(o["code"]).zfill(6)
            mkt = "SH" if c.startswith(("5", "6", "9")) else "SZ"
            side_cn = "买入" if str(o["side"]).upper() == "BUY" else "卖出"
            px = float(o.get("est_price", o.get("price", 0.0)) or 0.0)
            sh = int(o.get("shares", 0))
            writer.writerow([f"{c}.{mkt}", mkt, o.get("name", c), side_cn, sh, f"{px:.2f}", f"{px * sh:.2f}", o.get("reason", "")])
    else:
        writer.writerow(["date", "code", "name", "side", "shares", "ref_price", "est_notional", "reason"])
        today = datetime.now().strftime("%Y-%m-%d")
        for o in orders:
            px = float(o.get("est_price", o.get("price", 0.0)) or 0.0)
            sh = int(o.get("shares", 0))
            writer.writerow([today, str(o["code"]).zfill(6), o.get("name", ""), o["side"], sh, f"{px:.2f}", f"{px * sh:.2f}", o.get("reason", "")])
    return buf.getvalue()
