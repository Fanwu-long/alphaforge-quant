"""Centralized configuration and directory paths for AlphaForge Quant."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DAILY_DIR = DATA_DIR / "daily"
FUNDAMENTALS_DIR = DATA_DIR / "fundamentals" / "pe_ttm_raw"
INDEX_DIR = DATA_DIR / "index"
META_DIR = DATA_DIR / "meta"
COMPILED_DIR = DATA_DIR / "compiled"
RUNS_DIR = DATA_DIR / "runs"
FACTOR_LIBRARY_PATH = DATA_DIR / "factor_library.json"
MODELS_DIR = DATA_DIR / "models"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

for _d in (DAILY_DIR, FUNDAMENTALS_DIR, INDEX_DIR, META_DIR, COMPILED_DIR, RUNS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Default A-share trading & cost parameters (conservative personal account)
DEFAULT_INITIAL_CASH = 200_000.0
DEFAULT_TOP_K = 10
DEFAULT_MAX_SINGLE_WEIGHT = 0.15  # Strict anti-concentration cap (fixes 99.26% bug)
DEFAULT_COMMISSION_RATE = 0.00025  # 2.5 bps both sides
DEFAULT_MIN_COMMISSION = 5.0       # RMB 5 minimum per order
DEFAULT_STAMP_TAX_RATE = 0.0005    # 5 bps sell-only (current A-share standard)
DEFAULT_SLIPPAGE = 0.001           # 10 bps each side
DEFAULT_LOT_SIZE = 100
DEFAULT_MIN_AVG_AMOUNT_20D = 30_000_000.0
DEFAULT_MIN_LIST_DAYS = 60

# Research default train / OOS split
DEFAULT_TRAIN_END = "2023-12-31"
DEFAULT_OOS_START = "2024-01-01"
DEFAULT_HORIZON = 10

# Strict 3-way Train / Validation / Lockbox OOS split for autonomous factor selection
# (prevents selection-bias leakage into the 2024+ Lockbox OOS test period)
AUTO_RESEARCH_TRAIN_END = "2022-12-31"
AUTO_RESEARCH_VAL_START = "2023-01-01"
AUTO_RESEARCH_VAL_END = "2023-12-31"
AUTO_RESEARCH_LOCKBOX_START = "2024-01-01"
