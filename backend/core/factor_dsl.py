"""Safe AST-based Vectorized Alpha DSL Engine (WorldQuant / Alpha101 style).

Evaluates symbolic factor expressions directly on 2D (Date x Code) DataFrames
in milliseconds with strict operator whitelisting (zero eval() security risk).
"""
from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd

EPS = 1e-12

# Metadata for frontend formula builder & documentation
DSL_FIELDS = [
    {"name": "open", "desc": "开盘价 (前复权)"},
    {"name": "high", "desc": "最高价 (前复权)"},
    {"name": "low", "desc": "最低价 (前复权)"},
    {"name": "close", "desc": "收盘价 (前复权)"},
    {"name": "volume", "desc": "成交量"},
    {"name": "amount", "desc": "成交额 (元)"},
    {"name": "vwap", "desc": "成交量加权均价"},
    {"name": "ret1", "desc": "1日收益率"},
    {"name": "turnover", "desc": "真实每日换手率"},
    {"name": "log_mktcap", "desc": "对数流通市值 (Size)"},
    {"name": "ep_pit", "desc": "PIT盈利收益率 E/P"},
    {"name": "bp_pit", "desc": "PIT账面市值比 B/P"},
    {"name": "div_yield_pit", "desc": "PIT现金股息率 DPS/P (预案公告日+1)"},
    {"name": "roe_pit", "desc": "财报净资产收益率 ROE (公告日+1)"},
    {"name": "gross_margin_pit", "desc": "财报销售毛利率 (公告日+1)"},
    {"name": "ocf_yield_pit", "desc": "经营现金流收益率 OCF/P (公告日+1)"},
    {"name": "cash_quality_pit", "desc": "盈利现金含量 OCF/|EPS| (公告日+1)"},
    {"name": "rev_yoy_pit", "desc": "营业总收入同比增速 % (公告日+1)"},
    {"name": "rev_qoq_pit", "desc": "营业总收入环比增速 % (公告日+1)"},
    {"name": "profit_yoy_pit", "desc": "净利润同比增速 % (公告日+1)"},
    {"name": "profit_qoq_pit", "desc": "净利润环比增速 % (公告日+1)"},
    {"name": "preview_score_pit", "desc": "业绩预告事件评分 (预增+2..首亏-2.5, 公告日+1)"},
    {"name": "preview_chg_pit", "desc": "业绩预告净利润变动幅度 % (公告日+1)"},
    {"name": "holder_chg_pit", "desc": "股东户数筹码集中度 -(户数变化%, 公告日+1)"},
    {"name": "idx_close", "desc": "沪深300收盘价"},
    {"name": "idx_ret1", "desc": "沪深300日收益率"},
]

DSL_OPERATORS = [
    {"sig": "cs_rank(x)", "cat": "截面", "desc": "横截面百分位排名 [0, 1]"},
    {"sig": "cs_zscore(x)", "cat": "截面", "desc": "横截面标准化 (MAD去极值 + Z-score)"},
    {"sig": "cs_demean(x)", "cat": "截面", "desc": "横截面去均值"},
    {"sig": "ts_mean(x, d)", "cat": "时序", "desc": "过去 d 日滑动均值"},
    {"sig": "ts_std(x, d)", "cat": "时序", "desc": "过去 d 日滑动标准差"},
    {"sig": "ts_sum(x, d)", "cat": "时序", "desc": "过去 d 日滑动求和"},
    {"sig": "ts_min(x, d)", "cat": "时序", "desc": "过去 d 日最小值"},
    {"sig": "ts_max(x, d)", "cat": "时序", "desc": "过去 d 日最大值"},
    {"sig": "ts_delta(x, d)", "cat": "时序", "desc": "d 日差分: x(t) - x(t-d)"},
    {"sig": "ts_delay(x, d)", "cat": "时序", "desc": "滞后 d 日: x(t-d)"},
    {"sig": "ts_pct(x, d)", "cat": "时序", "desc": "d 日变化率: x(t)/x(t-d) - 1"},
    {"sig": "ts_rank(x, d)", "cat": "时序", "desc": "过去 d 日时序分位排名"},
    {"sig": "ts_zscore(x, d)", "cat": "时序", "desc": "过去 d 日时序 Z-score"},
    {"sig": "ts_corr(x, y, d)", "cat": "时序", "desc": "过去 d 日滚动相关系数"},
    {"sig": "ts_cov(x, y, d)", "cat": "时序", "desc": "过去 d 日滚动协方差"},
    {"sig": "ts_decay(x, d)", "cat": "时序", "desc": "过去 d 日线性加权衰减均值"},
    {"sig": "ts_skew(x, d)", "cat": "时序", "desc": "过去 d 日滚动偏度"},
    {"sig": "ts_beta(x, y, d)", "cat": "时序", "desc": "过去 d 日 x 对 y 的滚动 Beta"},
    {"sig": "log(x)", "cat": "数学", "desc": "自然对数 (保护正值)"},
    {"sig": "abs(x)", "cat": "数学", "desc": "绝对值"},
    {"sig": "sign(x)", "cat": "数学", "desc": "符号函数"},
    {"sig": "sqrt(x)", "cat": "数学", "desc": "平方根 (保护非负)"},
    {"sig": "clip(x, lo, hi)", "cat": "数学", "desc": "截断至 [lo, hi]"},
    {"sig": "max(x, y)", "cat": "数学", "desc": "逐元素最大值"},
    {"sig": "min(x, y)", "cat": "数学", "desc": "逐元素最小值"},
]


class FormulaError(ValueError):
    """Raised when an alpha formula has syntax, unknown symbol, or domain errors."""


def _as_int(val: Any, name: str, lo: int = 1, hi: int = 300) -> int:
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        n = int(val)
    elif isinstance(val, (float, np.floating)) and float(val).is_integer():
        n = int(val)
    else:
        raise FormulaError(f"{name} requires an integer window, got {type(val).__name__}")
    if n < lo or n > hi:
        raise FormulaError(f"{name} window {n} out of allowed bounds [{lo}, {hi}]")
    return n


def _ensure_df(val: Any, ref: pd.DataFrame) -> pd.DataFrame:
    if isinstance(val, pd.DataFrame):
        return val
    if isinstance(val, (int, float, np.number)):
        return pd.DataFrame(float(val), index=ref.index, columns=ref.columns)
    raise FormulaError(f"Expected matrix or scalar, got {type(val).__name__}")


def _cs_rank(x: pd.DataFrame) -> pd.DataFrame:
    return x.rank(axis=1, pct=True)


def _cs_demean(x: pd.DataFrame) -> pd.DataFrame:
    return x.sub(x.mean(axis=1), axis=0)


def _cs_zscore(x: pd.DataFrame) -> pd.DataFrame:
    med = x.median(axis=1)
    mad = x.sub(med, axis=0).abs().median(axis=1)
    bound = 1.4826 * mad * 3.0
    lo = med - bound
    hi = med + bound
    clipped = x.clip(lower=lo, upper=hi, axis=0)
    mean = clipped.mean(axis=1)
    std = clipped.std(axis=1).replace(0.0, np.nan)
    return clipped.sub(mean, axis=0).div(std, axis=0)


def _ts_mean(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_mean", 2, 300)
    return x.rolling(w, min_periods=max(2, w // 2)).mean()


def _ts_std(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_std", 2, 300)
    return x.rolling(w, min_periods=max(2, w // 2)).std()


def _ts_sum(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_sum", 2, 300)
    return x.rolling(w, min_periods=max(2, w // 2)).sum()


def _ts_min(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_min", 2, 300)
    return x.rolling(w, min_periods=max(2, w // 2)).min()


def _ts_max(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_max", 2, 300)
    return x.rolling(w, min_periods=max(2, w // 2)).max()


def _ts_delta(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_delta", 1, 300)
    return x - x.shift(w)


def _ts_delay(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_delay", 1, 300)
    return x.shift(w)


def _ts_pct(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_pct", 1, 300)
    prev = x.shift(w)
    return (x / prev.where(prev.abs() > EPS) - 1.0).replace([np.inf, -np.inf], np.nan)


def _ts_zscore(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_zscore", 3, 300)
    m = x.rolling(w, min_periods=max(3, w // 2)).mean()
    s = x.rolling(w, min_periods=max(3, w // 2)).std().replace(0.0, np.nan)
    return (x - m) / s


def _ts_rank(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_rank", 3, 120)
    arr = x.to_numpy(dtype=np.float64)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    if T < w:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    # Vectorized sliding window rank of the latest value vs window
    windows = np.lib.stride_tricks.sliding_window_view(arr, w, axis=0)  # (T-w+1, N, w)
    curr = windows[:, :, -1:]
    valid = ~np.isnan(windows)
    cnt = valid.sum(axis=2)
    less = np.sum((windows < curr) & valid, axis=2)
    eq = np.sum((windows == curr) & valid, axis=2)
    curr_nan = np.isnan(curr[:, :, 0])
    min_req = max(2, w // 2)
    ok = (~curr_nan) & (cnt >= min_req)
    with np.errstate(invalid="ignore", divide="ignore"):
        ranks = (less + 0.5 * eq) / np.where(cnt > 0, cnt, np.nan)
    out[w - 1 :] = np.where(ok, ranks, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _ts_corr(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_corr", 3, 250)
    return x.rolling(w, min_periods=max(3, w // 2)).corr(y).replace([np.inf, -np.inf], np.nan)


def _ts_cov(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_cov", 3, 250)
    return x.rolling(w, min_periods=max(3, w // 2)).cov(y).replace([np.inf, -np.inf], np.nan)


def _ts_beta(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_beta", 5, 250)
    cov = x.rolling(w, min_periods=max(5, w // 2)).cov(y)
    var = y.rolling(w, min_periods=max(5, w // 2)).var().replace(0.0, np.nan)
    return (cov / var).replace([np.inf, -np.inf], np.nan)


def _ts_decay(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_decay", 2, 120)
    weights = np.arange(1, w + 1, dtype=np.float64)
    weights = weights / weights.sum()
    arr = x.to_numpy(dtype=np.float64)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    if T < w:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    windows = np.lib.stride_tricks.sliding_window_view(arr, w, axis=0)  # (T-w+1, N, w)
    valid = ~np.isnan(windows)
    w_sum = np.tensordot(valid.astype(np.float64), weights, axes=([2], [0]))
    filled = np.where(valid, windows, 0.0)
    num = np.tensordot(filled, weights, axes=([2], [0]))
    with np.errstate(invalid="ignore", divide="ignore"):
        res = np.where(w_sum >= 0.5, num / w_sum, np.nan)
    out[w - 1 :] = res
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _ts_skew(x: pd.DataFrame, d: int) -> pd.DataFrame:
    w = _as_int(d, "ts_skew", 5, 250)
    return x.rolling(w, min_periods=max(5, w // 2)).skew().replace([np.inf, -np.inf], np.nan)


def _safe_log(x: pd.DataFrame) -> pd.DataFrame:
    return np.log(x.where(x > 0)).replace([np.inf, -np.inf], np.nan)


def _safe_sqrt(x: pd.DataFrame) -> pd.DataFrame:
    return np.sqrt(x.where(x >= 0)).replace([np.inf, -np.inf], np.nan)


def _safe_abs(x: pd.DataFrame) -> pd.DataFrame:
    return x.abs()


def _safe_sign(x: pd.DataFrame) -> pd.DataFrame:
    return np.sign(x)


def _safe_clip(x: pd.DataFrame, lo: Any, hi: Any) -> pd.DataFrame:
    return x.clip(lower=float(lo), upper=float(hi))


def _safe_max(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    return np.maximum(x, y)


def _safe_min(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    return np.minimum(x, y)


def _safe_power(x: pd.DataFrame, p: Any) -> pd.DataFrame:
    pf = float(p)
    return (np.sign(x) * (x.abs() ** pf)).replace([np.inf, -np.inf], np.nan)


FUNCS: dict[str, tuple[Any, int]] = {
    "cs_rank": (_cs_rank, 1),
    "cs_zscore": (_cs_zscore, 1),
    "cs_demean": (_cs_demean, 1),
    "ts_mean": (_ts_mean, 2),
    "ts_std": (_ts_std, 2),
    "ts_sum": (_ts_sum, 2),
    "ts_min": (_ts_min, 2),
    "ts_max": (_ts_max, 2),
    "ts_delta": (_ts_delta, 2),
    "ts_delay": (_ts_delay, 2),
    "ts_pct": (_ts_pct, 2),
    "ts_rank": (_ts_rank, 2),
    "ts_zscore": (_ts_zscore, 2),
    "ts_corr": (_ts_corr, 3),
    "ts_cov": (_ts_cov, 3),
    "ts_beta": (_ts_beta, 3),
    "ts_decay": (_ts_decay, 2),
    "ts_skew": (_ts_skew, 2),
    "log": (_safe_log, 1),
    "abs": (_safe_abs, 1),
    "sign": (_safe_sign, 1),
    "sqrt": (_safe_sqrt, 1),
    "clip": (_safe_clip, 3),
    "max": (_safe_max, 2),
    "min": (_safe_min, 2),
    "power": (_safe_power, 2),
}


def evaluate_formula(formula: str, fields: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Safely parse and evaluate an alpha expression over 2D market matrices."""
    expr = (formula or "").strip()
    if not expr:
        raise FormulaError("Formula cannot be empty")
    if len(expr) > 600:
        raise FormulaError("Formula exceeds maximum length (600 chars)")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Syntax error in formula: {exc.msg}") from exc

    ref = fields["close"]

    def _eval(node: ast.AST, depth: int = 0) -> Any:
        if depth > 25:
            raise FormulaError("Formula nesting too deep (max 25)")

        if isinstance(node, ast.Expression):
            return _eval(node.body, depth + 1)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise FormulaError(f"Unsupported constant type: {type(node.value).__name__}")

        if isinstance(node, ast.Name):
            if node.id not in fields:
                raise FormulaError(f"Unknown field '{node.id}'. Available: {', '.join(sorted(fields))}")
            return fields[node.id]

        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand, depth + 1)
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.UAdd):
                return operand
            raise FormulaError(f"Unsupported unary operator: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left = _eval(node.left, depth + 1)
            right = _eval(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if isinstance(right, pd.DataFrame):
                    return (left / right.where(right.abs() > EPS)).replace([np.inf, -np.inf], np.nan)
                if abs(float(right)) <= EPS:
                    raise FormulaError("Division by zero")
                return left / right
            if isinstance(node.op, ast.Pow):
                if isinstance(left, pd.DataFrame):
                    return _safe_power(left, right)
                return float(left) ** float(right)
            raise FormulaError(f"Unsupported binary operator: {type(node.op).__name__}")

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise FormulaError("Only named DSL functions are allowed")
            fname = node.func.id
            if fname not in FUNCS:
                raise FormulaError(f"Unknown function '{fname}'")
            if node.keywords:
                raise FormulaError(f"Keyword arguments not supported in '{fname}'")
            fn, arity = FUNCS[fname]
            if len(node.args) != arity:
                raise FormulaError(f"'{fname}' expects {arity} argument(s), got {len(node.args)}")
            args = [_eval(a, depth + 1) for a in node.args]
            # Convert first arg(s) to DataFrame when operator expects DataFrame
            if fname in ("ts_corr", "ts_cov", "ts_beta", "max", "min"):
                args[0] = _ensure_df(args[0], ref)
                args[1] = _ensure_df(args[1], ref)
            elif fname not in ():
                args[0] = _ensure_df(args[0], ref)
            return fn(*args)

        raise FormulaError(f"Disallowed AST node: {type(node).__name__}")

    result = _eval(tree)
    df = _ensure_df(result, ref)
    return df.replace([np.inf, -np.inf], np.nan)
