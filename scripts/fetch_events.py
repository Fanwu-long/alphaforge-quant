"""Fetch structured A-share event data (PIT by 公告日期) for event-driven alpha:
  - 业绩预告 (stock_yjyg_em): preview type + expected change magnitude
  - 股东户数 (stock_zh_a_gdhs): shareholder-count change (chip concentration)
Saved under data/events/. Idempotent: skips quarters already cached.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

import akshare as ak

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.core import config  # noqa: E402

EV_DIR = config.DATA_DIR / "events"
EV_DIR.mkdir(parents=True, exist_ok=True)


def quarters(start_year: int = 2019, last: str = "20260930") -> list[str]:
    out = []
    for y in range(start_year, 2027):
        for q in ("0331", "0630", "0930", "1231"):
            d = f"{y}{q}"
            if d <= last:
                out.append(d)
    return out


def _fetch(kind: str, qd: str) -> str:
    p = EV_DIR / f"{kind}_{qd}.parquet"
    if p.is_file() and p.stat().st_size > 2000:
        return f"{kind} {qd} cached"
    err = ""
    for attempt in range(4):
        try:
            df = ak.stock_yjyg_em(date=qd) if kind == "yjyg" else ak.stock_zh_a_gdhs(symbol=qd)
            if df is not None and not df.empty:
                df = df.astype({c: str for c in df.columns if df[c].dtype == object})
                df["report_period"] = f"{qd[:4]}-{qd[4:6]}-{qd[6:]}"
                df.to_parquet(p, index=False)
                time.sleep(1.5)
                return f"{kind} {qd} rows={len(df)}"
        except Exception as exc:  # noqa: BLE001
            err = str(exc)
            time.sleep(4 * (attempt + 1))
    return f"{kind} {qd} FAILED {err}"


if __name__ == "__main__":
    kinds = sys.argv[1:] or ["yjyg"]
    jobs = [(k, q) for k in kinds for q in quarters()]
    for k, q in jobs:
        print(_fetch(k, q), flush=True)
