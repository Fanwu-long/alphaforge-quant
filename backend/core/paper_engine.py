"""Persistent SQLite Paper Trading Engine (A-Share T+1, 100-Share Lots, Real Ledger).

Manages a durable personal paper trading portfolio in `data/paper_trading.db`:
- Account configuration (cash, initial_cash, active_model_id, top_k, max_single_weight, stop_loss)
- Positions ledger with T+1 `buy_date` & `sellable_shares` tracking
- Order management (`PENDING`, `FILLED`, `CANCELLED`, `REJECTED`) supporting both AUTO rebalance & MANUAL orders
- Daily NAV curve snapshots vs CSI300/CSI500 benchmark
- Full execution & automated pipeline audit logs
"""
from __future__ import annotations

from datetime import datetime
import json
import sqlite3
import threading
from typing import Any

import numpy as np

from backend.core import config
from backend.core.data_store import MarketBundle
from backend.core.logging_setup import log
from backend.core.ml_engine import load_model_scores
from backend.core.risk_guard import PreTradeRiskGuard, RiskLimits

DB_PATH = config.DATA_DIR / "paper_trading.db"


class PaperTradingEngine:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._lock, self._conn() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_cash REAL NOT NULL,
                    cash REAL NOT NULL,
                    active_model_id TEXT DEFAULT '',
                    top_k INTEGER DEFAULT 10,
                    max_single_weight REAL DEFAULT 0.15,
                    sell_rank_buffer INTEGER DEFAULT 35,
                    benchmark TEXT DEFAULT '000300',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS positions (
                    code TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    industry TEXT DEFAULT '未知',
                    shares INTEGER NOT NULL,
                    sellable_shares INTEGER NOT NULL,
                    avg_cost REAL NOT NULL,
                    buy_date TEXT NOT NULL,
                    last_price REAL NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    price REAL NOT NULL,
                    notional REAL NOT NULL,
                    fee REAL NOT NULL,
                    status TEXT NOT NULL,
                    source TEXT NOT NULL,
                    reason TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS nav_history (
                    date TEXT PRIMARY KEY,
                    equity REAL NOT NULL,
                    cash REAL NOT NULL,
                    market_value REAL NOT NULL,
                    benchmark_close REAL DEFAULT 0,
                    positions_count INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS pipeline_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    trigger_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL
                );
                """
            )
            cur = con.execute("SELECT id FROM account WHERE id = 1").fetchone()
            if cur is None:
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                con.execute(
                    """INSERT INTO account (id, initial_cash, cash, active_model_id, top_k, max_single_weight, sell_rank_buffer, benchmark, created_at, updated_at)
                       VALUES (1, ?, ?, '', 10, 0.15, 35, '000300', ?, ?)""",
                    (config.DEFAULT_INITIAL_CASH, config.DEFAULT_INITIAL_CASH, now, now),
                )

    def reset_account(
        self,
        initial_cash: float = config.DEFAULT_INITIAL_CASH,
        active_model_id: str = "",
        top_k: int = 10,
        max_single_weight: float = 0.15,
    ) -> dict[str, Any]:
        with self._lock, self._conn() as con:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            con.execute("DELETE FROM positions")
            con.execute("DELETE FROM orders")
            con.execute("DELETE FROM nav_history")
            con.execute(
                """UPDATE account SET initial_cash=?, cash=?, active_model_id=?, top_k=?, max_single_weight=?, updated_at=? WHERE id=1""",
                (float(initial_cash), float(initial_cash), active_model_id, int(top_k), float(max_single_weight), now),
            )
        return {"status": "reset", "initial_cash": initial_cash}

    def update_settings(
        self,
        active_model_id: str | None = None,
        top_k: int | None = None,
        max_single_weight: float | None = None,
        sell_rank_buffer: int | None = None,
        benchmark: str | None = None,
    ) -> dict[str, Any]:
        with self._lock, self._conn() as con:
            acc = dict(con.execute("SELECT * FROM account WHERE id = 1").fetchone())
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            con.execute(
                """UPDATE account SET active_model_id=?, top_k=?, max_single_weight=?, sell_rank_buffer=?, benchmark=?, updated_at=? WHERE id=1""",
                (
                    active_model_id if active_model_id is not None else acc["active_model_id"],
                    int(top_k) if top_k is not None else acc["top_k"],
                    float(max_single_weight) if max_single_weight is not None else acc["max_single_weight"],
                    int(sell_rank_buffer) if sell_rank_buffer is not None else acc["sell_rank_buffer"],
                    benchmark if benchmark is not None else acc["benchmark"],
                    now,
                ),
            )
            return dict(con.execute("SELECT * FROM account WHERE id = 1").fetchone())

    def mark_to_market(self, bundle: MarketBundle) -> dict[str, Any]:
        """Update latest prices, unlock T+1 sellable shares for prior-day buys, and record NAV snapshot."""
        last_date = str(bundle.dates[-1])
        close_last = bundle.fields["close"].iloc[-1]
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._lock, self._conn() as con:
            acc = dict(con.execute("SELECT * FROM account WHERE id = 1").fetchone())
            pos_rows = [dict(r) for r in con.execute("SELECT * FROM positions").fetchall()]
            mv = 0.0
            for p in pos_rows:
                code = p["code"]
                px = float(close_last[code]) if (code in close_last.index and np.isfinite(close_last[code])) else float(p["last_price"])
                # Unlock T+1 sellable if buy_date < last_date
                sellable = p["shares"] if p["buy_date"] < last_date else p["sellable_shares"]
                con.execute(
                    "UPDATE positions SET last_price=?, sellable_shares=?, updated_at=? WHERE code=?",
                    (px, sellable, now, code),
                )
                mv += p["shares"] * px

            eq = float(acc["cash"]) + mv
            bm_df = bundle.index_data.get(acc["benchmark"] or "000300")
            bm_c = float(bm_df["close"].iloc[-1]) if (bm_df is not None and not bm_df.empty) else 0.0
            con.execute(
                """INSERT OR REPLACE INTO nav_history (date, equity, cash, market_value, benchmark_close, positions_count)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (last_date, round(eq, 2), round(float(acc["cash"]), 2), round(mv, 2), round(bm_c, 2), len(pos_rows)),
            )
        return self.get_state(bundle)

    def precheck_order(self, bundle: MarketBundle, code: str, side: str, shares: int) -> dict[str, Any]:
        """Run institutional Pre-Trade Risk Guard audit on a proposed order without executing."""
        state = self.get_state(bundle)
        acc = state["account"]
        guard = PreTradeRiskGuard(RiskLimits(
            max_single_weight=float(acc.get("max_single_weight", 0.15)),
            max_industry_weight=0.28,
            min_cash_reserve_pct=0.01,
        ))
        pos_map = {p["code"]: p for p in state["positions"]}
        return guard.check_order(
            bundle=bundle,
            code=code,
            side=side,
            shares=int(shares),
            cash=float(state["cash"]),
            equity=float(state["equity"]),
            positions=pos_map,
            trade_date=str(bundle.dates[-1]),
        )

    def place_order(
        self,
        bundle: MarketBundle,
        code: str,
        side: str,
        shares: int,
        source: str = "MANUAL",
        reason: str = "手动模拟委托",
    ) -> dict[str, Any]:
        """Execute a paper BUY or SELL order with Pre-Trade Risk Guard, lot rounding, T+1, and realistic costs."""
        chk = self.precheck_order(bundle, code, side, shares)
        if not chk["approved"]:
            log.warning("[RiskGuard REJECT] %s %s %d: %s", side, code, shares, chk["reject_reason"])
            raise ValueError(f"事前风控拦截: {chk['reject_reason']}")

        c = str(code).zfill(6)
        side_u = side.upper()
        lot = config.DEFAULT_LOT_SIZE
        qty = (int(shares) // lot) * lot

        last_date = str(bundle.dates[-1])
        px_raw = float(bundle.fields["close"][c].dropna().iloc[-1])
        meta_row = bundle.meta.loc[c] if c in bundle.meta.index else None
        name = str(meta_row["name"]) if meta_row is not None else c
        ind = str(meta_row["industry"]) if (meta_row is not None and "industry" in meta_row.index) else "未知"
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._lock, self._conn() as con:
            acc = dict(con.execute("SELECT * FROM account WHERE id = 1").fetchone())
            cash = float(acc["cash"])
            pos_row = con.execute("SELECT * FROM positions WHERE code = ?", (c,)).fetchone()

            if side_u == "BUY":
                fill = px_raw * (1.0 + config.DEFAULT_SLIPPAGE)
                notional = qty * fill
                fee = max(notional * config.DEFAULT_COMMISSION_RATE, config.DEFAULT_MIN_COMMISSION)
                total = notional + fee
                if total > cash + 1e-6:
                    raise ValueError(f"现金不足: 需 ¥{total:,.2f}，可用 ¥{cash:,.2f}")
                new_cash = cash - total
                if pos_row:
                    old_sh = int(pos_row["shares"])
                    old_cost = float(pos_row["avg_cost"])
                    new_sh = old_sh + qty
                    new_cost = (old_sh * old_cost + notional) / new_sh
                    # New shares bought today are NOT sellable today (T+1)
                    con.execute(
                        "UPDATE positions SET shares=?, avg_cost=?, buy_date=?, last_price=?, updated_at=? WHERE code=?",
                        (new_sh, new_cost, last_date, px_raw, now, c),
                    )
                else:
                    con.execute(
                        """INSERT INTO positions (code, name, industry, shares, sellable_shares, avg_cost, buy_date, last_price, updated_at)
                           VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?)""",
                        (c, name, ind, qty, fill, last_date, px_raw, now),
                    )
                con.execute("UPDATE account SET cash=?, updated_at=? WHERE id=1", (new_cash, now))
            else:
                if not pos_row:
                    raise ValueError(f"当前未持有 {c}")
                held = int(pos_row["shares"])
                sellable = int(pos_row["sellable_shares"])
                # Unlock T+1 if buy_date < last_date
                if str(pos_row["buy_date"]) < last_date:
                    sellable = held
                if sellable < qty:
                    raise ValueError(f"A股 T+1 限制: 可卖 {sellable} 股 < 委托 {qty} 股")
                fill = px_raw * (1.0 - config.DEFAULT_SLIPPAGE)
                notional = qty * fill
                comm = max(notional * config.DEFAULT_COMMISSION_RATE, config.DEFAULT_MIN_COMMISSION)
                tax = notional * config.DEFAULT_STAMP_TAX_RATE
                fee = comm + tax
                proceeds = max(0.0, notional - fee)
                new_cash = cash + proceeds
                rem = held - qty
                if rem <= 0:
                    con.execute("DELETE FROM positions WHERE code = ?", (c,))
                else:
                    con.execute(
                        "UPDATE positions SET shares=?, sellable_shares=?, last_price=?, updated_at=? WHERE code=?",
                        (rem, max(0, sellable - qty), px_raw, now, c),
                    )
                con.execute("UPDATE account SET cash=?, updated_at=? WHERE id=1", (new_cash, now))

            cur = con.execute(
                """INSERT INTO orders (created_at, trade_date, code, name, side, shares, price, notional, fee, status, source, reason)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'FILLED', ?, ?)""",
                (now, last_date, c, name, side_u, qty, round(fill, 3), round(notional, 2), round(fee, 2), source, reason),
            )
            order_id = cur.lastrowid

        self.mark_to_market(bundle)
        log.info("[PaperOrder FILLED] %s %s %s x %d @ %.3f (fee=%.2f, src=%s)", side_u, c, name, qty, fill, fee, source)
        return {
            "order_id": order_id, "code": c, "name": name, "side": side_u,
            "shares": qty, "price": round(fill, 3), "fee": round(fee, 2),
            "risk_checks": chk["checks"],
        }

    def auto_rebalance(self, bundle: MarketBundle, model_id: str | None = None, dry_run: bool = False) -> dict[str, Any]:
        """Compute target portfolio from an Alpha Model and execute (or preview) rebalance orders."""
        state = self.mark_to_market(bundle)
        acc = state["account"]
        mid = model_id or acc["active_model_id"]
        if not mid:
            raise ValueError("尚未绑定模拟盘驱动策略模型 (active_model_id)")

        scores_df = load_model_scores(mid)
        # Same causal EMA(10) smoothing as the production backtest config (keeps live == backtest)
        scores_df = scores_df.ewm(span=10, min_periods=3).mean().where(scores_df.notna())
        last_valid = scores_df.dropna(how="all")
        if last_valid.empty:
            raise ValueError("模型打分矩阵为空")

        score_date = str(last_valid.index[-1])
        sc_row = last_valid.iloc[-1].dropna()
        trad_row = bundle.tradable.loc[score_date] if score_date in bundle.tradable.index else bundle.tradable.iloc[-1]
        valid_codes = [c for c in sc_row.index if c in trad_row.index and bool(trad_row[c])]
        ranked = sc_row.loc[valid_codes].sort_values(ascending=False)
        rank_list = ranked.index.tolist()
        rank_map = {c: i + 1 for i, c in enumerate(rank_list)}

        top_k = int(acc["top_k"])
        sell_buf = int(acc["sell_rank_buffer"])
        max_w = float(acc["max_single_weight"])
        equity = float(state["equity"])
        lot = config.DEFAULT_LOT_SIZE

        held_map = {p["code"]: p for p in state["positions"]}
        planned_sells: list[dict[str, Any]] = []
        planned_buys: list[dict[str, Any]] = []

        # 1. Sell holdings that dropped outside sell_rank_buffer
        for code, pos in held_map.items():
            rk = rank_map.get(code, 99999)
            if rk > sell_buf and pos["sellable_shares"] >= lot:
                planned_sells.append({
                    "code": code,
                    "name": pos["name"],
                    "side": "SELL",
                    "shares": int(pos["sellable_shares"]),
                    "reason": f"自动调仓: 排名跌至 #{rk} (> {sell_buf})",
                })

        # 2. Buy top-K stocks not currently held
        selling_codes = {x["code"] for x in planned_sells}
        slots = max(0, top_k - (len(held_map) - len(selling_codes)))
        target_w = min(1.0 / max(1, top_k), max_w)
        close_last = bundle.fields["close"].iloc[-1]

        for code in rank_list[:top_k]:
            if slots <= 0:
                break
            if code in held_map:
                continue
            px = float(close_last[code]) if code in close_last.index and np.isfinite(close_last[code]) else 0.0
            if px <= 0:
                continue
            qty = int((equity * target_w / (px * (1.0 + config.DEFAULT_SLIPPAGE))) // lot) * lot
            if qty < lot:
                continue
            nm = str(bundle.meta.loc[code, "name"]) if code in bundle.meta.index else code
            planned_buys.append({
                "code": code,
                "name": nm,
                "side": "BUY",
                "shares": qty,
                "est_price": round(px, 2),
                "reason": f"自动调仓: 模型 Top-{top_k} 入选 (Rank #{rank_map[code]})",
            })
            slots -= 1

        executed: list[dict[str, Any]] = []
        errors: list[str] = []
        if not dry_run:
            for o in planned_sells + planned_buys:
                try:
                    res = self.place_order(bundle, o["code"], o["side"], o["shares"], source="AUTO", reason=o["reason"])
                    executed.append(res)
                except Exception as exc:
                    errors.append(f"{o['side']} {o['code']}: {exc}")

        return {
            "dry_run": dry_run,
            "model_id": mid,
            "score_date": score_date,
            "planned_sells": planned_sells,
            "planned_buys": planned_buys,
            "executed": executed,
            "errors": errors,
        }

    def log_pipeline_run(self, started_at: str, trigger_type: str, status: str, summary: dict[str, Any]) -> None:
        with self._lock, self._conn() as con:
            con.execute(
                """INSERT INTO pipeline_logs (started_at, finished_at, trigger_type, status, summary)
                   VALUES (?, ?, ?, ?, ?)""",
                (started_at, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), trigger_type, status, json.dumps(summary, ensure_ascii=False)),
            )

    def get_state(self, bundle: MarketBundle | None = None) -> dict[str, Any]:
        with self._lock, self._conn() as con:
            acc = dict(con.execute("SELECT * FROM account WHERE id = 1").fetchone())
            positions = [dict(r) for r in con.execute("SELECT * FROM positions ORDER BY shares * last_price DESC").fetchall()]
            orders = [dict(r) for r in con.execute("SELECT * FROM orders ORDER BY id DESC LIMIT 100").fetchall()]
            nav_rows = [dict(r) for r in con.execute("SELECT * FROM nav_history ORDER BY date ASC").fetchall()]
            logs = [dict(r) for r in con.execute("SELECT * FROM pipeline_logs ORDER BY id DESC LIMIT 25").fetchall()]

        mv = sum(p["shares"] * p["last_price"] for p in positions)
        equity = float(acc["cash"]) + mv
        total_pnl = equity - float(acc["initial_cash"])
        total_ret = total_pnl / max(1.0, float(acc["initial_cash"]))

        for p in positions:
            p["market_value"] = round(p["shares"] * p["last_price"], 2)
            p["weight"] = round(p["market_value"] / max(1e-6, equity), 4)
            p["unrealized_pnl"] = round((p["last_price"] - p["avg_cost"]) * p["shares"], 2)
            p["unrealized_pnl_pct"] = round((p["last_price"] / p["avg_cost"] - 1.0) if p["avg_cost"] > 0 else 0.0, 4)

        for lg in logs:
            try:
                lg["summary"] = json.loads(lg["summary"])
            except Exception:
                pass

        return {
            "account": acc,
            "equity": round(equity, 2),
            "cash": round(float(acc["cash"]), 2),
            "market_value": round(mv, 2),
            "gross_exposure": round(mv / max(1e-6, equity), 4),
            "total_pnl": round(total_pnl, 2),
            "total_return": round(total_ret, 4),
            "positions": positions,
            "orders": orders,
            "nav_history": nav_rows,
            "pipeline_logs": logs,
        }


paper_engine = PaperTradingEngine()
