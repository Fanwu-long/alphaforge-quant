"""High-speed data expansion pipeline for AlphaForge Quant v3.0:
1. Fetches 2020Q1–2026Q3 full A-share quarterly financial statements (with TRUE PIT 公告日期 & 申万/东财行业!)
2. Fetches CSI 300 (000300), CSI 500 (000905), CSI 1000 (000852) index daily bars up to latest trading day
3. Expands daily stock universe from 280 CSI300 stocks to full CSI 800 (CSI300 + CSI500, ~780 stocks)
   including `outstanding_share` (float market cap) and `turnover` (daily turnover rate)!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import time
import sys

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core import config

FIN_DIR = config.DATA_DIR / "financials"
FIN_DIR.mkdir(parents=True, exist_ok=True)


def to_sina_symbol(code: str) -> str:
    c = str(code).zfill(6)
    if c.startswith(("5", "6", "9")):
        return f"sh{c}"
    if c.startswith(("0", "1", "2", "3")):
        return f"sz{c}"
    return f"bj{c}"


def fetch_quarterly_financials(quarters: list[str] | None = None) -> dict:
    """Fetch bulk quarterly financial statements (all ~5,500 A-shares per quarter) with true PIT announce dates."""
    if quarters is None:
        quarters = []
        for yr in range(2020, 2027):
            for q in ("0331", "0630", "0930", "1231"):
                qd = f"{yr}{q}"
                if qd <= "20260930":
                    quarters.append(qd)

    saved = 0
    skipped = 0
    failed = 0
    for qd in quarters:
        out_p = FIN_DIR / f"yjbb_{qd}.parquet"
        if out_p.is_file() and out_p.stat().st_size > 50_000:
            skipped += 1
            continue
        for attempt in range(3):
            try:
                t0 = time.time()
                df = ak.stock_yjbb_em(date=qd)
                if df is not None and not df.empty:
                    df["report_period"] = f"{qd[:4]}-{qd[4:6]}-{qd[6:8]}"
                    df.to_parquet(out_p, index=False)
                    saved += 1
                    print(f"[Financials] {qd}: {len(df)} rows saved in {time.time() - t0:.1f}s", flush=True)
                    break
            except Exception as exc:
                print(f"[Financials] {qd} attempt {attempt + 1} err: {exc}", flush=True)
                time.sleep(1.5)
        else:
            failed += 1
    return {"saved": saved, "skipped": skipped, "failed": failed}


def fetch_indexes() -> None:
    """Update 5 core A-share benchmark indexes up to latest trading day."""
    idx_map = {
        "000300": "sh000300",
        "000905": "sh000905",
        "000852": "sh000852",
        "399006": "sz399006",
        "000688": "sh000688",
    }
    for code, sym in idx_map.items():
        try:
            df = ak.stock_zh_index_daily(symbol=sym)
            if df is not None and not df.empty:
                df = df.copy()
                df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                df = df[df["date"] >= "2019-01-01"].sort_values("date").reset_index(drop=True)
                df.to_parquet(config.INDEX_DIR / f"{code}.parquet", index=False)
                print(f"[Index] {code}: {len(df)} bars ({df['date'].iloc[0]} -> {df['date'].iloc[-1]})", flush=True)
        except Exception as exc:
            print(f"[Index] {code} failed: {exc}", flush=True)


def fetch_dividends(years: list[int] | None = None) -> dict:
    """Fetch annual PIT cash dividend announcements (`stock_fhps_em`) for genuine Dividend Yield alpha."""
    if years is None:
        years = list(range(2019, 2026))
    saved, skipped, failed = 0, 0, 0
    for yr in years:
        qd = f"{yr}1231"
        out_p = FIN_DIR / f"fhps_{qd}.parquet"
        if out_p.is_file() and out_p.stat().st_size > 20_000:
            skipped += 1
            continue
        for attempt in range(4):
            try:
                t0 = time.time()
                df = ak.stock_fhps_em(date=qd)
                if df is not None and not df.empty:
                    df = df.astype({c: str for c in df.columns if df[c].dtype == object})
                    df["report_period"] = f"{yr}-12-31"
                    df.to_parquet(out_p, index=False)
                    saved += 1
                    print(f"[Dividends] {qd}: {len(df)} rows saved in {time.time() - t0:.1f}s", flush=True)
                    time.sleep(1.5)
                    break
            except Exception as exc:
                print(f"[Dividends] {qd} attempt {attempt + 1} err: {exc}", flush=True)
                time.sleep(4 * (attempt + 1))
        else:
            failed += 1
    return {"saved": saved, "skipped": skipped, "failed": failed}


def _fetch_one_stock(code: str, start_date: str, end_date: str) -> tuple[str, bool, str]:
    p = config.DAILY_DIR / f"{code}.parquet"
    sym = to_sina_symbol(code)
    for attempt in range(2):
        try:
            df = ak.stock_zh_a_daily(symbol=sym, start_date=start_date, end_date=end_date, adjust="qfq")
            if df is not None and len(df) >= 60:
                df = df.copy()
                df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                df["code"] = code
                cols = [c for c in ["date", "open", "high", "low", "close", "volume", "amount", "outstanding_share", "turnover", "code"] if c in df.columns]
                df = df[cols].sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
                df.to_parquet(p, index=False)
                return code, True, f"{len(df)} bars"
        except Exception as exc:
            if attempt == 1:
                return code, False, str(exc)
            time.sleep(0.8)
    return code, False, "empty"


def expand_universe_core(
    include_csi1000: bool = True,
    max_new_stocks: int = 1200,
    refresh_stale_before: str = "",
    refresh_existing_for_turnover: bool = False,
    workers: int = 8,
) -> dict:
    """Fetch CSI300 + CSI500 (+ CSI1000) constituent list and download missing/stale stocks via Sina."""
    all_codes: dict[str, str] = {}
    targets = ("000300", "000905", "000852") if include_csi1000 else ("000300", "000905")
    for idx_code in targets:
        try:
            cons = ak.index_stock_cons_csindex(symbol=idx_code)
            code_col = cons.columns[4]
            name_col = cons.columns[5]
            for _, row in cons.iterrows():
                c = str(row[code_col]).zfill(6)
                nm = str(row[name_col])
                if c.startswith(("688", "689", "4", "8", "92")):
                    continue
                if "ST" in nm.upper():
                    continue
                all_codes[c] = nm
        except Exception as exc:
            print(f"[Universe] {idx_code} cons err: {exc}", flush=True)

    print(f"[Universe] Target {'CSI1800' if include_csi1000 else 'CSI800'} (excl KCB/ST): {len(all_codes)} stocks", flush=True)

    # Save enriched metadata
    existing_meta_p = config.META_DIR / "universe.parquet"
    old_meta = pd.read_parquet(existing_meta_p) if existing_meta_p.is_file() else pd.DataFrame()
    old_map = {}
    if not old_meta.empty and "code" in old_meta.columns:
        old_meta["code"] = old_meta["code"].astype(str).str.zfill(6)
        old_map = old_meta.set_index("code").to_dict("index")

    meta_rows = []
    for c, nm in sorted(all_codes.items()):
        prev = old_map.get(c, {})
        meta_rows.append({
            "code": c,
            "name": nm or prev.get("name", c),
            "list_date": prev.get("list_date", "2019-01-01"),
            "is_st": "ST" in nm.upper(),
            "is_kcb": c.startswith(("688", "689")),
        })
    # Also keep any existing cached stocks not in current CSI800
    for c, prev in old_map.items():
        if c not in all_codes:
            meta_rows.append({
                "code": c,
                "name": prev.get("name", c),
                "list_date": prev.get("list_date", "2019-01-01"),
                "is_st": bool(prev.get("is_st", False)),
                "is_kcb": bool(prev.get("is_kcb", False)),
            })
    meta_df = pd.DataFrame(meta_rows).drop_duplicates("code").sort_values("code").reset_index(drop=True)
    meta_df.to_parquet(existing_meta_p, index=False)

    # Identify which stocks to fetch (missing, stale, or missing turnover)
    to_fetch: list[str] = []
    for c in sorted(all_codes.keys()):
        p = config.DAILY_DIR / f"{c}.parquet"
        if not p.is_file():
            to_fetch.append(c)
        elif refresh_stale_before:
            try:
                d_s = pd.read_parquet(p, columns=["date"])["date"]
                if d_s.empty or str(d_s.max())[:10] < refresh_stale_before:
                    to_fetch.append(c)
            except Exception:
                to_fetch.append(c)
        elif refresh_existing_for_turnover:
            try:
                import pyarrow.parquet as pq
                schema_names = pq.read_schema(p).names
                if "turnover" not in schema_names:
                    to_fetch.append(c)
            except Exception:
                to_fetch.append(c)

    to_fetch = to_fetch[:max_new_stocks]
    print(f"[Universe] Downloading {len(to_fetch)} stocks (workers={workers})...", flush=True)
    end_date = datetime.now().strftime("%Y%m%d")
    ok = 0
    fail = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one_stock, c, "20200101", end_date): c for c in to_fetch}
        for i, fut in enumerate(as_completed(futs), 1):
            c, success, msg = fut.result()
            if success:
                ok += 1
            else:
                fail += 1
            if i % 50 == 0 or i == len(to_fetch):
                print(f"[Universe] Progress {i}/{len(to_fetch)} | ok={ok} fail={fail}", flush=True)

    return {"target": len(all_codes), "downloaded": ok, "failed": fail}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--financials-only", action="store_true")
    ap.add_argument("--dividends-only", action="store_true")
    ap.add_argument("--universe-only", action="store_true")
    ap.add_argument("--indexes-only", action="store_true")
    ap.add_argument("--csi1800", action="store_true", default=True)
    ap.add_argument("--max-new", type=int, default=1200)
    ap.add_argument("--refresh-stale-before", type=str, default="2026-12-15")
    ap.add_argument("--refresh-turnover", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.indexes_only:
        fetch_indexes()
    elif args.dividends_only:
        fetch_dividends()
    elif args.financials_only:
        fetch_quarterly_financials()
    elif args.universe_only:
        fetch_indexes()
        expand_universe_core(
            include_csi1000=args.csi1800,
            max_new_stocks=args.max_new,
            refresh_stale_before=args.refresh_stale_before,
            refresh_existing_for_turnover=args.refresh_turnover,
            workers=args.workers,
        )
    else:
        fetch_indexes()
        fetch_quarterly_financials()
        fetch_dividends()
        expand_universe_core(
            include_csi1000=args.csi1800,
            max_new_stocks=args.max_new,
            refresh_stale_before=args.refresh_stale_before,
            refresh_existing_for_turnover=args.refresh_turnover,
            workers=args.workers,
        )
