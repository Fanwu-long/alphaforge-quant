"""High-speed 2D matrix DataStore (Date x Code) for AlphaForge Quant v3.0.

Features:
- Scales seamlessly from 280 CSI300 stocks to 700+ CSI800 / 1,800+ CSI1800 stocks.
- True Point-In-Time (PIT) Quarterly Financial Statements aligned strictly by `最新公告日期 + 1 trading day`:
  roe_pit, eps_pit, bvps_pit, gross_margin_pit, ocf_ps_pit, rev_yoy_pit, rev_qoq_pit, profit_yoy_pit, profit_qoq_pit.
- Derived PIT Valuation & Cash Quality: ep_pit, bp_pit, ocf_yield_pit, cash_quality_pit.
- Real daily turnover & float market cap (`log_mktcap`) + Industry classification (`所处行业`).
- Board-aware A-share price limits (10% / 20% / 5%) & suspension masks.
- Individual stock K-line + quarterly financial history query for interactive terminal charts.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from backend.core import config

FIN_DIR = config.DATA_DIR / "financials"
FIN_DIR.mkdir(parents=True, exist_ok=True)


def _limit_pct_for_code(code: str, is_st: bool) -> float:
    if is_st:
        return 0.047
    c = str(code).zfill(6)
    if c.startswith(("300", "301", "688", "689")):
        return 0.195
    if c.startswith(("8", "4", "92")):
        return 0.295
    return 0.095


@dataclass
class MarketBundle:
    dates: np.ndarray
    codes: np.ndarray
    meta: pd.DataFrame                   # indexed by code: name, industry, list_date, is_st, is_kcb
    fields: dict[str, pd.DataFrame]      # 2D (Date x Code) float64 matrices
    index_data: dict[str, pd.DataFrame]  # '000300', '000905', '000852'
    tradable: pd.DataFrame
    limit_up: pd.DataFrame
    limit_down: pd.DataFrame
    fwd_ret: dict[int, pd.DataFrame]
    fwd_open_ret: dict[int, pd.DataFrame]
    compiled_at: str
    n_financial_quarters: int = 0
    open_limit_up: pd.DataFrame | None = None
    open_limit_down: pd.DataFrame | None = None

    def summary(self) -> dict[str, Any]:
        close_cov = float(self.fields["close"].notna().mean().mean())
        ep_cov = float(self.fields["ep_pit"].notna().mean().mean())
        roe_cov = float(self.fields["roe_pit"].notna().mean().mean())
        ind_cov = float((self.meta["industry"].fillna("未知") != "未知").mean()) if "industry" in self.meta.columns else 0.0
        n_ind = int(self.meta["industry"].nunique()) if "industry" in self.meta.columns else 0

        idx_summary = {}
        for ic, df in self.index_data.items():
            if not df.empty:
                last_c = float(df["close"].iloc[-1])
                last_r = float(df["ret1"].iloc[-1]) if pd.notna(df["ret1"].iloc[-1]) else 0.0
                # Last 30 bars for ticker sparkline
                spark = [round(float(v), 2) for v in df["close"].tail(30).to_numpy()]
                idx_summary[ic] = {
                    "code": ic,
                    "name": {
                        "000300": "沪深300",
                        "000905": "中证500",
                        "000852": "中证1000",
                        "399006": "创业板指",
                        "000688": "科创50",
                    }.get(ic, ic),
                    "close": round(last_c, 2),
                    "ret1": round(last_r, 4),
                    "date": str(df.index[-1]),
                    "sparkline": spark,
                }

        ev_dir = config.DATA_DIR / "events"
        n_event_files = len(list(ev_dir.glob("*.parquet"))) if ev_dir.is_dir() else 0
        return {
            "n_stocks": int(len(self.codes)),
            "n_dates": int(len(self.dates)),
            "date_start": str(self.dates[0]) if len(self.dates) else None,
            "date_end": str(self.dates[-1]) if len(self.dates) else None,
            "close_coverage": round(close_cov, 4),
            "ep_coverage": round(ep_cov, 4),
            "roe_coverage": round(roe_cov, 4),
            "industry_coverage": round(ind_cov, 4),
            "n_industries": n_ind,
            "n_financial_quarters": self.n_financial_quarters,
            "n_event_files": n_event_files,
            "indexes": sorted(list(self.index_data.keys())),
            "index_quotes": idx_summary,
            "compiled_at": self.compiled_at,
            "pit_lag_policy": "季度财报与业绩预告严格按公告日+1交易日生效；日频估值(PE/PB)严格T-1滞后。",
        }


class DataStore:
    _CORE_KEYS = (
        "open", "high", "low", "close", "volume", "amount",
        "turnover", "outstanding_share",
        "pe_lag1", "pb_lag1", "ep_lag1", "bp_lag1",
        "roe_pit", "eps_pit", "bvps_pit", "gross_margin_pit", "ocf_ps_pit",
        "rev_yoy_pit", "rev_qoq_pit", "profit_yoy_pit", "profit_qoq_pit",
        "dps_pit",
        "preview_score_pit", "preview_chg_pit", "holder_chg_pit",
    )

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bundle: MarketBundle | None = None
        self._fin_raw_cache: pd.DataFrame | None = None

    def get_bundle(self, force_rebuild: bool = False) -> MarketBundle:
        with self._lock:
            if self._bundle is not None and not force_rebuild:
                return self._bundle
            if not force_rebuild and self._compiled_cache_fresh():
                try:
                    self._bundle = self._load_compiled()
                    return self._bundle
                except Exception:
                    pass
            self._bundle = self._build_and_save()
            return self._bundle

    def _source_signature(self) -> dict[str, Any]:
        daily_files = sorted(config.DAILY_DIR.glob("*.parquet"))
        fund_files = sorted(config.FUNDAMENTALS_DIR.glob("*.parquet"))
        fin_files = sorted(FIN_DIR.glob("yjbb_*.parquet"))
        div_files = sorted(FIN_DIR.glob("fhps_*.parquet"))
        ev_files = sorted((config.DATA_DIR / "events").glob("*.parquet"))
        idx_files = sorted(config.INDEX_DIR.glob("*.parquet"))
        max_mtime = 0.0
        for p in daily_files + fund_files + fin_files + div_files + ev_files + idx_files:
            mt = p.stat().st_mtime
            if mt > max_mtime:
                max_mtime = mt
        return {
            "n_daily": len(daily_files),
            "n_fund": len(fund_files),
            "n_fin": len(fin_files),
            "n_div": len(div_files),
            "n_ev": len(ev_files),
            "n_idx": len(idx_files),
            "max_mtime": round(max_mtime, 2),
            "schema_ver": 6,
        }

    def _compiled_cache_fresh(self) -> bool:
        sig_path = config.COMPILED_DIR / "signature.json"
        meta_path = config.COMPILED_DIR / "meta_enriched.parquet"
        if not sig_path.is_file() or not meta_path.is_file():
            return False
        for k in self._CORE_KEYS:
            if not (config.COMPILED_DIR / f"{k}.parquet").is_file():
                return False
        try:
            saved = json.loads(sig_path.read_text(encoding="utf-8"))
            return saved.get("signature") == self._source_signature()
        except Exception:
            return False

    def _load_indexes(self) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for p in sorted(config.INDEX_DIR.glob("*.parquet")):
            code = p.stem.zfill(6)
            df = pd.read_parquet(p).copy()
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df = df.sort_values("date").drop_duplicates("date").set_index("date")
            df["close"] = pd.to_numeric(df["close"], errors="coerce").astype(np.float64)
            df["ret1"] = df["close"].pct_change()
            out[code] = df[["close", "ret1"]]
        return out

    def _load_financial_statements(self) -> tuple[pd.DataFrame, dict[str, str], dict[str, str], int]:
        """Load all cached quarterly yjbb_*.parquet files, returning cleaned table + industry/name maps."""
        fin_files = sorted(FIN_DIR.glob("yjbb_*.parquet"))
        if not fin_files:
            return pd.DataFrame(), {}, {}, 0

        col_map = {
            "股票代码": "code",
            "股票简称": "name",
            "每股收益": "eps",
            "营业总收入-同比增长": "rev_yoy",
            "营业总收入-季度环比增长": "rev_qoq",
            "净利润-同比增长": "profit_yoy",
            "净利润-季度环比增长": "profit_qoq",
            "每股净资产": "bvps",
            "净资产收益率": "roe",
            "每股经营现金流量": "ocf_ps",
            "销售毛利率": "gross_margin",
            "所处行业": "industry",
            "最新公告日期": "announce_date",
        }

        frames: list[pd.DataFrame] = []
        for p in fin_files:
            try:
                df = pd.read_parquet(p)
                if df.empty:
                    continue
                ren = {k: v for k, v in col_map.items() if k in df.columns}
                sub = df.rename(columns=ren).copy()
                if "code" not in sub.columns:
                    continue
                sub["code"] = sub["code"].astype(str).str.zfill(6)
                if "report_period" not in sub.columns:
                    qd = p.stem.replace("yjbb_", "")
                    sub["report_period"] = f"{qd[:4]}-{qd[4:6]}-{qd[6:8]}"
                keep = [c for c in ["code", "name", "industry", "report_period", "announce_date",
                                    "eps", "bvps", "roe", "gross_margin", "ocf_ps",
                                    "rev_yoy", "rev_qoq", "profit_yoy", "profit_qoq"] if c in sub.columns]
                frames.append(sub[keep])
            except Exception:
                continue

        if not frames:
            return pd.DataFrame(), {}, {}, 0

        fin = pd.concat(frames, ignore_index=True)
        # Parse announcement date safely; fallback conservatively to report_period + 90 days
        ann = pd.to_datetime(fin.get("announce_date"), errors="coerce")
        rep = pd.to_datetime(fin["report_period"], errors="coerce")
        eff = ann.fillna(rep + pd.Timedelta(days=90))
        # Ensure announce_date is never earlier than report_period
        eff = eff.where(eff >= rep, rep + pd.Timedelta(days=30))
        fin["effective_date"] = eff.dt.strftime("%Y-%m-%d")

        num_cols = ["eps", "bvps", "roe", "gross_margin", "ocf_ps", "rev_yoy", "rev_qoq", "profit_yoy", "profit_qoq"]
        for c in num_cols:
            if c in fin.columns:
                fin[c] = pd.to_numeric(fin[c], errors="coerce")
            else:
                fin[c] = np.nan

        # Build latest industry & name lookup
        fin_sorted = fin.sort_values(["report_period", "effective_date"])
        ind_map: dict[str, str] = {}
        name_map: dict[str, str] = {}
        if "industry" in fin_sorted.columns:
            valid_ind = fin_sorted[fin_sorted["industry"].notna() & (fin_sorted["industry"].astype(str).str.strip() != "")]
            ind_map = valid_ind.drop_duplicates("code", keep="last").set_index("code")["industry"].astype(str).to_dict()
        if "name" in fin_sorted.columns:
            valid_nm = fin_sorted[fin_sorted["name"].notna() & (fin_sorted["name"].astype(str).str.strip() != "")]
            name_map = valid_nm.drop_duplicates("code", keep="last").set_index("code")["name"].astype(str).to_dict()

        self._fin_raw_cache = fin_sorted
        return fin_sorted, ind_map, name_map, len(fin_files)

    def _build_pit_financial_matrices(
        self,
        fin: pd.DataFrame,
        dates: list[str],
        codes: list[str],
    ) -> dict[str, pd.DataFrame]:
        """Pivot quarterly financial reports onto (Date x Code) strictly using announce_date + 1 trading day!"""
        field_pairs = [
            ("roe", "roe_pit"),
            ("eps", "eps_pit"),
            ("bvps", "bvps_pit"),
            ("gross_margin", "gross_margin_pit"),
            ("ocf_ps", "ocf_ps_pit"),
            ("rev_yoy", "rev_yoy_pit"),
            ("rev_qoq", "rev_qoq_pit"),
            ("profit_yoy", "profit_yoy_pit"),
            ("profit_qoq", "profit_qoq_pit"),
        ]
        if fin.empty:
            return {dst: pd.DataFrame(np.nan, index=dates, columns=codes, dtype=np.float64) for _, dst in field_pairs}

        code_set = set(codes)
        sub = fin[fin["code"].isin(code_set)].copy()
        if sub.empty:
            return {dst: pd.DataFrame(np.nan, index=dates, columns=codes, dtype=np.float64) for _, dst in field_pairs}

        # Map each effective_date to the NEXT strictly greater trading date in `dates` (true T+1 PIT!)
        dates_arr = np.array(dates, dtype="U10")
        eff_arr = sub["effective_date"].to_numpy(dtype="U10")
        pos = np.searchsorted(dates_arr, eff_arr, side="right")  # strictly after announce date!
        valid_pos = pos < len(dates_arr)
        sub = sub.loc[valid_pos].copy()
        sub["pit_trade_date"] = dates_arr[pos[valid_pos]]

        # If multiple reports become effective on the same trading date, keep the newest report_period
        sub = sub.sort_values(["pit_trade_date", "report_period"]).drop_duplicates(["pit_trade_date", "code"], keep="last")

        out: dict[str, pd.DataFrame] = {}
        for src, dst in field_pairs:
            piv = sub.pivot(index="pit_trade_date", columns="code", values=src)
            # Reindex to full trading calendar and forward-fill (max 280 trading days ~ 1 year stale cap)
            mat = piv.reindex(index=dates, columns=codes).ffill(limit=280).astype(np.float64)
            out[dst] = mat
        return out

    def _build_dividend_matrix(self, dates: list[str], codes: list[str]) -> pd.DataFrame:
        """Build PIT cash dividend per share (`dps_pit`) from fhps_*.parquet aligned strictly on 预案公告日 + 1 trading day."""
        div_files = sorted(FIN_DIR.glob("fhps_*.parquet"))
        empty = pd.DataFrame(np.nan, index=dates, columns=codes, dtype=np.float64)
        if not div_files:
            return empty

        parts: list[pd.DataFrame] = []
        code_set = set(codes)
        for p in div_files:
            try:
                df = pd.read_parquet(p)
            except Exception:
                continue
            if df.empty or "代码" not in df.columns:
                continue
            cash_col = next((c for c in df.columns if "现金分红" in c and "比例" in c), None)
            ann_col = next((c for c in df.columns if "预案公告日" in c or "最新公告日期" in c), None)
            if cash_col is None:
                continue
            rep = str(df["report_period"].iloc[0]) if "report_period" in df.columns else f"{p.stem[5:9]}-12-31"
            ann = pd.to_datetime(df[ann_col], errors="coerce") if ann_col else pd.Series(pd.NaT, index=df.index)
            eff = ann.fillna(pd.Timestamp(rep) + pd.Timedelta(days=120))
            parts.append(pd.DataFrame({
                "code": df["代码"].astype(str).str.zfill(6),
                "report_period": rep,
                "eff": eff.dt.strftime("%Y-%m-%d"),
                "dps": pd.to_numeric(df[cash_col], errors="coerce").fillna(0.0).clip(0.0, 200.0) / 10.0,
            }))
        if not parts:
            return empty

        dv = pd.concat(parts, ignore_index=True)
        dv = dv[dv["code"].isin(code_set) & dv["eff"].notna()]
        if dv.empty:
            return empty

        dates_arr = np.array(dates, dtype="U10")
        eff_arr = dv["eff"].to_numpy(dtype="U10")
        pos = np.searchsorted(dates_arr, eff_arr, side="right")
        ok = pos < len(dates_arr)
        sub = dv.loc[ok].copy()
        sub["td"] = dates_arr[pos[ok]]
        sub = sub.sort_values(["td", "report_period"]).drop_duplicates(["td", "code"], keep="last")
        piv = sub.pivot(index="td", columns="code", values="dps")
        return piv.reindex(index=dates, columns=codes).ffill(limit=300).astype(np.float64)

    _PREVIEW_TYPE_SCORE = {
        "预增": 2.0, "扭亏": 2.0, "略增": 1.0, "续盈": 0.5, "增减": 0.0, "不确定": 0.0,
        "略减": -1.0, "续亏": -1.5, "预减": -2.0, "首亏": -2.5,
    }

    def _build_event_matrices(self, dates: list[str], codes: list[str]) -> dict[str, pd.DataFrame]:
        """Event-driven PIT matrices (effective strictly on the trading day AFTER 公告日期):
        - preview_score_pit: 业绩预告 type score (预增/扭亏 +2 ... 首亏 -2.5), decays after 60 trading days
        - preview_chg_pit:   业绩预告 expected net-profit change %, clipped [-100, 300]
        - holder_chg_pit:    -(股东户数增减比例) — fewer holders = chip concentration (bullish)
        """
        ev_dir = config.DATA_DIR / "events"
        empty = lambda: pd.DataFrame(np.nan, index=dates, columns=codes, dtype=np.float64)  # noqa: E731
        out = {"preview_score_pit": empty(), "preview_chg_pit": empty(), "holder_chg_pit": empty()}
        dates_arr = np.array(dates, dtype="U10")
        code_set = set(codes)

        def _pivot(df: pd.DataFrame, val_col: str, ffill_limit: int) -> pd.DataFrame:
            eff = df["eff"].to_numpy(dtype="U10")
            pos = np.searchsorted(dates_arr, eff, side="right")  # strictly after announcement
            ok = pos < len(dates_arr)
            sub = df.loc[ok].copy()
            sub["td"] = dates_arr[pos[ok]]
            sub = sub.sort_values(["td", "report_period"]).drop_duplicates(["td", "code"], keep="last")
            piv = sub.pivot(index="td", columns="code", values=val_col)
            return piv.reindex(index=dates, columns=codes).ffill(limit=ffill_limit).astype(np.float64)

        # 1) Earnings previews
        yj_files = sorted(ev_dir.glob("yjyg_*.parquet"))
        if yj_files:
            parts = []
            for p in yj_files:
                try:
                    df = pd.read_parquet(p)
                except Exception:
                    continue
                if df.empty or "股票代码" not in df.columns:
                    continue
                ind = df["预测指标"].astype(str)
                df = df[ind.str.contains("净利润") & ~ind.str.contains("扣除")]
                parts.append(pd.DataFrame({
                    "code": df["股票代码"].astype(str).str.zfill(6),
                    "report_period": df["report_period"].astype(str),
                    "eff": pd.to_datetime(df["公告日期"], errors="coerce").dt.strftime("%Y-%m-%d"),
                    "score": df["预告类型"].astype(str).map(self._PREVIEW_TYPE_SCORE),
                    "chg": pd.to_numeric(df["业绩变动幅度"], errors="coerce").clip(-100, 300),
                }))
            if parts:
                yj = pd.concat(parts, ignore_index=True)
                yj = yj[yj["code"].isin(code_set) & yj["eff"].notna()]
                if not yj.empty:
                    out["preview_score_pit"] = _pivot(yj.dropna(subset=["score"]), "score", 60)
                    out["preview_chg_pit"] = _pivot(yj.dropna(subset=["chg"]), "chg", 60)

        # 2) Shareholder counts (conservative effective date = max(公告日期, 截止日+15d))
        gd_files = sorted(ev_dir.glob("gdhs_*.parquet"))
        if gd_files:
            parts = []
            for p in gd_files:
                try:
                    df = pd.read_parquet(p)
                except Exception:
                    continue
                if df.empty or "代码" not in df.columns:
                    continue
                ann = pd.to_datetime(df["公告日期"], errors="coerce")
                cut = pd.to_datetime(df["股东户数统计截止日-本次"], errors="coerce") + pd.Timedelta(days=15)
                eff = pd.concat([ann, cut], axis=1).max(axis=1)
                parts.append(pd.DataFrame({
                    "code": df["代码"].astype(str).str.zfill(6),
                    "report_period": df["report_period"].astype(str),
                    "eff": eff.dt.strftime("%Y-%m-%d"),
                    "hchg": -pd.to_numeric(df["股东户数-增减比例"], errors="coerce").clip(-80, 200),
                }))
            if parts:
                gd = pd.concat(parts, ignore_index=True)
                gd = gd[gd["code"].isin(code_set) & gd["eff"].notna()].dropna(subset=["hchg"])
                if not gd.empty:
                    out["holder_chg_pit"] = _pivot(gd, "hchg", 130)
        return out

    def _load_meta(self, codes: list[str], ind_map: dict[str, str], fin_name_map: dict[str, str]) -> pd.DataFrame:
        base_df = pd.DataFrame()
        for name in ("universe.parquet", "stocks.parquet"):
            p = config.META_DIR / name
            if p.is_file():
                base_df = pd.read_parquet(p).copy()
                base_df["code"] = base_df["code"].astype(str).str.zfill(6)
                base_df = base_df.drop_duplicates("code").set_index("code")
                break

        rows = []
        for c in codes:
            prev = base_df.loc[c] if (not base_df.empty and c in base_df.index) else {}
            nm = str(prev.get("name", "")) if isinstance(prev, (dict, pd.Series)) else ""
            if not nm or nm == "nan" or nm == c:
                nm = fin_name_map.get(c, c)
            ind = ind_map.get(c) or (str(prev.get("industry", "")) if isinstance(prev, (dict, pd.Series)) else "") or "未知"
            if ind == "nan" or ind == "None":
                ind = "未知"
            rows.append({
                "code": c,
                "name": nm,
                "industry": ind,
                "list_date": str(prev.get("list_date", "2019-01-01")) if isinstance(prev, (dict, pd.Series)) else "2019-01-01",
                "is_st": ("ST" in nm.upper()) or bool(prev.get("is_st", False) if isinstance(prev, (dict, pd.Series)) else False),
                "is_kcb": c.startswith(("688", "689")),
            })
        return pd.DataFrame(rows).set_index("code")

    def _finalize_bundle(
        self,
        matrices: dict[str, pd.DataFrame],
        meta: pd.DataFrame,
        compiled_at: str,
        n_fin_q: int,
    ) -> MarketBundle:
        close = matrices["close"]
        open_ = matrices["open"]
        high = matrices["high"]
        low = matrices["low"]
        volume = matrices["volume"]
        amount = matrices["amount"]
        turnover = matrices["turnover"]
        out_share = matrices["outstanding_share"]

        dates = close.index.to_numpy(dtype=str)
        codes = close.columns.to_numpy(dtype=str)
        index_data = self._load_indexes()

        # Derived core market fields
        ret1 = close.pct_change()
        vwap = (amount / volume.replace(0.0, np.nan)).where(volume > 0, close)
        ratio = (vwap / close.replace(0.0, np.nan)).median().median()
        if pd.notna(ratio) and ratio > 50.0:
            vwap = vwap / 100.0
        vwap = vwap.clip(lower=low * 0.99, upper=high * 1.01)

        # Market cap (float mktcap where outstanding_share exists; fallback to smooth amount proxy)
        raw_mktcap = (close * out_share).where(out_share > 0)
        amt_proxy = amount.rolling(20, min_periods=5).mean() * 40.0
        mktcap = raw_mktcap.fillna(amt_proxy).clip(lower=1e6)
        log_mktcap = np.log(mktcap)

        # Turnover: use real daily turnover where available, otherwise fallback to amount / 60d mean amount * 0.015
        rel_to = (amount / amount.rolling(60, min_periods=15).mean().replace(0.0, np.nan)) * 0.015
        turnover_clean = turnover.where(turnover > 0).fillna(rel_to)

        # True PIT Valuation & Cash-Flow Quality factors (combine quarterly PIT with legacy daily PE/PB fallback!)
        eps_pit = matrices["eps_pit"]
        bvps_pit = matrices["bvps_pit"]
        ocf_ps_pit = matrices["ocf_ps_pit"]
        ep_from_fin = (eps_pit / close.where(close > 0.1)).replace([np.inf, -np.inf], np.nan)
        bp_from_fin = (bvps_pit / close.where(close > 0.1)).replace([np.inf, -np.inf], np.nan)

        # Merge: prefer legacy daily ep_lag1/bp_lag1 where present, fill all new CSI500+ stocks with true PIT fin ratios!
        ep_pit = matrices["ep_lag1"].fillna(ep_from_fin)
        bp_pit = matrices["bp_lag1"].fillna(bp_from_fin)
        pe_clean = matrices["pe_lag1"].fillna((1.0 / ep_pit.where(ep_pit > 1e-4)).clip(0.0, 300.0))
        pb_clean = matrices["pb_lag1"].fillna((1.0 / bp_pit.where(bp_pit > 1e-4)).clip(0.0, 50.0))
        dps_pit = matrices["dps_pit"].fillna(0.0).where(close.notna())
        div_yield_pit = (dps_pit / close.shift(1).where(close.shift(1) > 0.1)).clip(0.0, 0.20).where(close.notna())
        ocf_yield_pit = (ocf_ps_pit / close.where(close > 0.1)).replace([np.inf, -np.inf], np.nan)
        cash_quality_pit = (ocf_ps_pit / (eps_pit.abs() + 0.1)).clip(-10.0, 10.0)

        # Broadcast index close & ret1
        idx_df = index_data.get("000300")
        if idx_df is not None:
            idx_close_s = idx_df["close"].reindex(close.index).ffill()
            idx_ret1_s = idx_df["ret1"].reindex(close.index).fillna(0.0)
        else:
            idx_close_s = close.mean(axis=1)
            idx_ret1_s = ret1.mean(axis=1).fillna(0.0)

        idx_close_mat = pd.DataFrame(
            np.repeat(idx_close_s.to_numpy()[:, None], len(codes), axis=1),
            index=close.index,
            columns=close.columns,
        )
        idx_ret1_mat = pd.DataFrame(
            np.repeat(idx_ret1_s.to_numpy()[:, None], len(codes), axis=1),
            index=close.index,
            columns=close.columns,
        )

        fields = {
            **matrices,
            # Event fields: "no event in window" is informative (neutral 0), not missing
            "preview_score_pit": matrices["preview_score_pit"].fillna(0.0).where(close.notna()),
            "preview_chg_pit": matrices["preview_chg_pit"].fillna(0.0).where(close.notna()),
            "turnover": turnover_clean,
            "log_mktcap": log_mktcap,
            "pe_lag1": pe_clean,
            "pb_lag1": pb_clean,
            "ep_pit": ep_pit,
            "bp_pit": bp_pit,
            "ep_lag1": ep_pit,  # Keep backward-compatible alias covering ALL 1,500+ stocks!
            "bp_lag1": bp_pit,
            "dps_pit": dps_pit,
            "div_yield_pit": div_yield_pit,
            "ocf_yield_pit": ocf_yield_pit,
            "cash_quality_pit": cash_quality_pit,
            "vwap": vwap,
            "ret1": ret1,
            "idx_close": idx_close_mat,
            "idx_ret1": idx_ret1_mat,
        }

        prev_close = close.shift(1)
        pct_chg = close / prev_close.replace(0.0, np.nan) - 1.0
        open_pct_chg = open_ / prev_close.replace(0.0, np.nan) - 1.0
        limits = np.array(
            [_limit_pct_for_code(c, bool(meta.loc[c, "is_st"]) if c in meta.index else False) for c in codes],
            dtype=np.float64,
        )
        limit_up = pct_chg.ge(limits[None, :])
        limit_down = pct_chg.le(-limits[None, :])
        open_limit_up = open_pct_chg.ge(limits[None, :])
        open_limit_down = open_pct_chg.le(-limits[None, :])

        bar_count = close.notna().cumsum()
        avg_amt_20 = amount.rolling(20, min_periods=10).mean()
        not_suspended = close.notna() & (close > 0) & volume.notna() & (volume > 0)
        tradable = not_suspended & (bar_count >= config.DEFAULT_MIN_LIST_DAYS) & (avg_amt_20 >= 10_000_000.0)
        bad_cols = [c for c in codes if c in meta.index and (bool(meta.loc[c, "is_st"]) or bool(meta.loc[c, "is_kcb"]))]
        if bad_cols:
            tradable[bad_cols] = False

        fwd_ret: dict[int, pd.DataFrame] = {}
        fwd_open_ret: dict[int, pd.DataFrame] = {}
        next_open = open_.shift(-1)
        for h in (1, 5, 10, 20):
            fwd_ret[h] = (close.shift(-h) / close - 1.0).replace([np.inf, -np.inf], np.nan)
            fwd_open_ret[h] = (open_.shift(-(h + 1)) / next_open - 1.0).replace([np.inf, -np.inf], np.nan)

        return MarketBundle(
            dates=dates,
            codes=codes,
            meta=meta,
            fields=fields,
            index_data=index_data,
            tradable=tradable,
            limit_up=limit_up.fillna(False),
            limit_down=limit_down.fillna(False),
            fwd_ret=fwd_ret,
            fwd_open_ret=fwd_open_ret,
            compiled_at=compiled_at,
            n_financial_quarters=n_fin_q,
            open_limit_up=open_limit_up.fillna(False),
            open_limit_down=open_limit_down.fillna(False),
        )

    def _build_and_save(self) -> MarketBundle:
        daily_files = sorted(config.DAILY_DIR.glob("*.parquet"))
        if not daily_files:
            raise RuntimeError(f"No daily parquet files found in {config.DAILY_DIR}")

        parts: list[pd.DataFrame] = []
        for p in daily_files:
            try:
                df = pd.read_parquet(p)
            except Exception:
                continue
            if df.empty or len(df) < 30:
                continue
            code = p.stem.zfill(6)
            sub = pd.DataFrame({
                "date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
                "code": code,
                "open": pd.to_numeric(df["open"], errors="coerce"),
                "high": pd.to_numeric(df["high"], errors="coerce"),
                "low": pd.to_numeric(df["low"], errors="coerce"),
                "close": pd.to_numeric(df["close"], errors="coerce"),
                "volume": pd.to_numeric(df["volume"], errors="coerce"),
                "amount": pd.to_numeric(df["amount"], errors="coerce"),
                "turnover": pd.to_numeric(df["turnover"], errors="coerce") if "turnover" in df.columns else np.nan,
                "outstanding_share": pd.to_numeric(df["outstanding_share"], errors="coerce") if "outstanding_share" in df.columns else np.nan,
            })
            parts.append(sub)

        all_daily = pd.concat(parts, ignore_index=True).drop_duplicates(["date", "code"], keep="last")
        dates = sorted(all_daily["date"].unique().tolist())
        codes = sorted(all_daily["code"].unique().tolist())

        matrices: dict[str, pd.DataFrame] = {}
        for col in ("open", "high", "low", "close", "volume", "amount", "turnover", "outstanding_share"):
            mat = all_daily.pivot(index="date", columns="code", values=col)
            mat = mat.reindex(index=dates, columns=codes).astype(np.float64)
            matrices[col] = mat

        # Legacy daily PE/PB fundamentals (strictly shifted T-1)
        fund_files = sorted(config.FUNDAMENTALS_DIR.glob("*.parquet"))
        pe_parts: list[pd.DataFrame] = []
        code_set = set(codes)
        for p in fund_files:
            code = p.stem.zfill(6)
            if code not in code_set:
                continue
            try:
                df = pd.read_parquet(p)
            except Exception:
                continue
            if df.empty:
                continue
            pe_parts.append(pd.DataFrame({
                "date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
                "code": code,
                "pe_ttm": pd.to_numeric(df.get("pe_ttm"), errors="coerce"),
                "pb": pd.to_numeric(df.get("pb"), errors="coerce"),
            }))

        if pe_parts:
            all_fund = pd.concat(pe_parts, ignore_index=True).drop_duplicates(["date", "code"], keep="last")
            pe_raw = all_fund.pivot(index="date", columns="code", values="pe_ttm").reindex(index=dates, columns=codes).astype(np.float64)
            pb_raw = all_fund.pivot(index="date", columns="code", values="pb").reindex(index=dates, columns=codes).astype(np.float64)
            pe_lag1 = pe_raw.ffill(limit=5).shift(1)
            pb_lag1 = pb_raw.ffill(limit=5).shift(1)
        else:
            pe_lag1 = pd.DataFrame(np.nan, index=dates, columns=codes, dtype=np.float64)
            pb_lag1 = pd.DataFrame(np.nan, index=dates, columns=codes, dtype=np.float64)

        matrices["pe_lag1"] = pe_lag1
        matrices["pb_lag1"] = pb_lag1
        matrices["ep_lag1"] = (1.0 / pe_lag1.where(pe_lag1.abs() > 1e-6)).replace([np.inf, -np.inf], np.nan)
        matrices["bp_lag1"] = (1.0 / pb_lag1.where(pb_lag1 > 1e-6)).replace([np.inf, -np.inf], np.nan)

        # TRUE PIT Quarterly Financial Statements + Cash Dividends + Event Matrices
        fin_df, ind_map, fin_name_map, n_fin_q = self._load_financial_statements()
        fin_mats = self._build_pit_financial_matrices(fin_df, dates, codes)
        matrices.update(fin_mats)
        matrices["dps_pit"] = self._build_dividend_matrix(dates, codes)
        matrices.update(self._build_event_matrices(dates, codes))

        meta = self._load_meta(codes, ind_map, fin_name_map)
        compiled_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        config.COMPILED_DIR.mkdir(parents=True, exist_ok=True)
        for k in self._CORE_KEYS:
            matrices[k].to_parquet(config.COMPILED_DIR / f"{k}.parquet")
        meta.reset_index().to_parquet(config.COMPILED_DIR / "meta_enriched.parquet", index=False)
        (config.COMPILED_DIR / "signature.json").write_text(
            json.dumps(
                {"signature": self._source_signature(), "compiled_at": compiled_at, "n_fin_q": n_fin_q},
                indent=2,
            ),
            encoding="utf-8",
        )
        return self._finalize_bundle(matrices, meta, compiled_at, n_fin_q)

    def _load_compiled(self) -> MarketBundle:
        sig_data = json.loads((config.COMPILED_DIR / "signature.json").read_text(encoding="utf-8"))
        matrices = {k: pd.read_parquet(config.COMPILED_DIR / f"{k}.parquet") for k in self._CORE_KEYS}
        meta = pd.read_parquet(config.COMPILED_DIR / "meta_enriched.parquet").set_index("code")
        return self._finalize_bundle(matrices, meta, sig_data.get("compiled_at", ""), int(sig_data.get("n_fin_q", 0)))

    def get_stock_detail(self, code: str, limit_bars: int = 300) -> dict[str, Any]:
        """Return interactive K-line OHLCV + MA5/20/60 + quarterly financial statement history for a stock."""
        bundle = self.get_bundle()
        c = str(code).zfill(6)
        if c not in bundle.codes:
            raise KeyError(f"Stock {c} not found in universe")

        df = pd.DataFrame({
            "date": bundle.dates,
            "open": bundle.fields["open"][c].to_numpy(),
            "high": bundle.fields["high"][c].to_numpy(),
            "low": bundle.fields["low"][c].to_numpy(),
            "close": bundle.fields["close"][c].to_numpy(),
            "volume": bundle.fields["volume"][c].to_numpy(),
            "amount": bundle.fields["amount"][c].to_numpy(),
            "turnover": bundle.fields["turnover"][c].to_numpy(),
        }).dropna(subset=["close"])

        df["ma5"] = df["close"].rolling(5).mean()
        df["ma20"] = df["close"].rolling(20).mean()
        df["ma60"] = df["close"].rolling(60).mean()
        df["ret1"] = df["close"].pct_change()
        tail = df.tail(limit_bars)

        # Latest fundamental snapshot
        m_row = bundle.meta.loc[c] if c in bundle.meta.index else {}
        def _last_val(field: str) -> float | None:
            s = bundle.fields[field][c].dropna()
            return round(float(s.iloc[-1]), 4) if len(s) else None

        # Quarterly financial history from cached yjbb files
        if self._fin_raw_cache is None:
            self._load_financial_statements()
        fin_history: list[dict[str, Any]] = []
        if self._fin_raw_cache is not None and not self._fin_raw_cache.empty:
            sub = self._fin_raw_cache[self._fin_raw_cache["code"] == c].sort_values("report_period")
            for _, r in sub.tail(16).iterrows():
                fin_history.append({
                    "period": str(r["report_period"]),
                    "announce_date": str(r["effective_date"]),
                    "roe": round(float(r["roe"]), 2) if pd.notna(r["roe"]) else None,
                    "eps": round(float(r["eps"]), 3) if pd.notna(r["eps"]) else None,
                    "bvps": round(float(r["bvps"]), 2) if pd.notna(r["bvps"]) else None,
                    "gross_margin": round(float(r["gross_margin"]), 2) if pd.notna(r["gross_margin"]) else None,
                    "ocf_ps": round(float(r["ocf_ps"]), 3) if pd.notna(r["ocf_ps"]) else None,
                    "rev_yoy": round(float(r["rev_yoy"]), 2) if pd.notna(r["rev_yoy"]) else None,
                    "profit_yoy": round(float(r["profit_yoy"]), 2) if pd.notna(r["profit_yoy"]) else None,
                })

        return {
            "code": c,
            "name": str(m_row["name"]) if isinstance(m_row, pd.Series) else c,
            "industry": str(m_row["industry"]) if isinstance(m_row, pd.Series) else "未知",
            "latest": {
                "date": str(tail["date"].iloc[-1]) if len(tail) else None,
                "close": round(float(tail["close"].iloc[-1]), 2) if len(tail) else None,
                "ret1": round(float(tail["ret1"].iloc[-1]), 4) if len(tail) and pd.notna(tail["ret1"].iloc[-1]) else 0.0,
                "pe_lag1": _last_val("pe_lag1"),
                "pb_lag1": _last_val("pb_lag1"),
                "roe_pit": _last_val("roe_pit"),
                "gross_margin_pit": _last_val("gross_margin_pit"),
                "rev_yoy_pit": _last_val("rev_yoy_pit"),
                "profit_yoy_pit": _last_val("profit_yoy_pit"),
                "ocf_yield_pit": _last_val("ocf_yield_pit"),
                "turnover": _last_val("turnover"),
            },
            "kline": {
                "dates": tail["date"].tolist(),
                "ohlc": [
                    [round(float(r.open), 2), round(float(r.close), 2), round(float(r.low), 2), round(float(r.high), 2)]
                    for r in tail.itertuples()
                ],
                "volume": [round(float(v), 0) if pd.notna(v) else 0 for v in tail["volume"]],
                "ma5": [round(float(v), 2) if pd.notna(v) else None for v in tail["ma5"]],
                "ma20": [round(float(v), 2) if pd.notna(v) else None for v in tail["ma20"]],
                "ma60": [round(float(v), 2) if pd.notna(v) else None for v in tail["ma60"]],
            },
            "financials": fin_history,
        }

    def get_market_pulse(self) -> dict[str, Any]:
        """Compute full-universe market breadth, limit stats, and industry momentum heat on latest trading day."""
        bundle = self.get_bundle()
        ret_last = bundle.fields["ret1"].iloc[-1].dropna()
        amt_last = bundle.fields["amount"].iloc[-1].dropna()
        lu_last = bundle.limit_up.iloc[-1]
        ld_last = bundle.limit_down.iloc[-1]

        adv = int((ret_last > 0).sum())
        dec = int((ret_last < 0).sum())
        flat = int((ret_last == 0).sum())
        lim_up = int(lu_last.sum())
        lim_dn = int(ld_last.sum())
        total_amt_bn = round(float(amt_last.sum()) / 1e8, 1)  # 亿元

        # Top/Bottom industries by equal-weight daily return (min 4 stocks)
        ind_df = pd.DataFrame({
            "ret": ret_last,
            "ind": bundle.meta["industry"].reindex(ret_last.index).fillna("未知"),
        })
        grp = ind_df.groupby("ind")["ret"].agg(["mean", "count"])
        grp = grp[grp["count"] >= 4].sort_values("mean", ascending=False)
        top_inds = [{"industry": str(k), "ret": round(float(r["mean"]), 4), "count": int(r["count"])} for k, r in grp.head(5).iterrows()]
        bot_inds = [{"industry": str(k), "ret": round(float(r["mean"]), 4), "count": int(r["count"])} for k, r in grp.tail(5).iterrows()]

        return {
            "date": str(bundle.dates[-1]),
            "advancers": adv,
            "decliners": dec,
            "flat": flat,
            "limit_up": lim_up,
            "limit_down": lim_dn,
            "total_amount_yi": total_amt_bn,
            "median_ret": round(float(ret_last.median()), 4) if len(ret_last) else 0.0,
            "top_industries": top_inds,
            "bottom_industries": bot_inds,
        }

    def sync_incremental_akshare(
        self,
        max_stocks: int = 0,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """High-speed parallel incremental update of ALL cached stocks & 5 core indexes from Sina/AKShare."""
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from scripts.expand_data import _fetch_one_stock, fetch_indexes

        fetch_indexes()
        bundle = self.get_bundle()
        idx_last = str(bundle.index_data["000300"].index[-1]) if "000300" in bundle.index_data else datetime.now().strftime("%Y-%m-%d")
        today_str = datetime.now().strftime("%Y%m%d")

        # Prioritize stale stocks first!
        close_last = bundle.fields["close"].apply(lambda s: s.last_valid_index())
        stale_codes = [str(c) for c in bundle.codes if str(close_last.get(c, "")) < idx_last]
        codes = stale_codes[:max_stocks] if (max_stocks and max_stocks > 0) else stale_codes
        if not codes:
            return {"status": "up_to_date", "updated": 0, "failed": 0, "total": 0, "latest_date": idx_last}

        updated = 0
        failed = 0
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(_fetch_one_stock, code, "20200101", today_str): code for code in codes}
            for i, fut in enumerate(as_completed(futs), 1):
                _, ok, _ = fut.result()
                if ok:
                    updated += 1
                else:
                    failed += 1
                if progress_cb:
                    progress_cb({"done": i, "total": len(codes), "updated": updated, "failed": failed})

        if updated > 0:
            self.get_bundle(force_rebuild=True)
        return {"status": "completed", "updated": updated, "failed": failed, "total": len(codes), "latest_date": idx_last}


data_store = DataStore()
