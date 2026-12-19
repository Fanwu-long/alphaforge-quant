"""Curated 34-Factor Institutional A-Share Zoo (Technical + PIT Financials + Turnover)."""
from __future__ import annotations

from datetime import datetime
import json
import threading
from typing import Any

import pandas as pd

from backend.core import config
from backend.core.data_store import MarketBundle
from backend.core.factor_dsl import evaluate_formula
from backend.core.factor_eval import evaluate_factor_matrix

BUILTIN_FACTORS: list[dict[str, Any]] = [
    # --- True PIT Financial Statement & Fundamental Factors (公告日+1交易日生效) ---
    {
        "id": "fin_roe_pit",
        "name": "净资产收益率 ROE (PIT)",
        "category": "Fundamental",
        "formula": "roe_pit",
        "description": "季度财报ROE，严格按最新公告日+1交易日生效，核心盈利质量因子。",
        "source": "builtin",
    },
    {
        "id": "fin_gross_margin_pit",
        "name": "销售毛利率 (PIT)",
        "category": "Fundamental",
        "formula": "gross_margin_pit",
        "description": "高毛利代表护城河与定价权（Novy-Marx 盈利质量核心维度）。",
        "source": "builtin",
    },
    {
        "id": "fin_ocf_yield_pit",
        "name": "经营现金流收益率 OCF/P",
        "category": "Fundamental",
        "formula": "ocf_yield_pit",
        "description": "每股经营现金流 / 股价，防财务粉饰的机构级真金白银价值因子。",
        "source": "builtin",
    },
    {
        "id": "fin_cash_quality_pit",
        "name": "盈利现金含量 OCF/|EPS|",
        "category": "Fundamental",
        "formula": "cash_quality_pit",
        "description": "经营现金流相对净利润覆盖度，识别低应计/高质量盈利标的。",
        "source": "builtin",
    },
    {
        "id": "fin_rev_yoy_pit",
        "name": "营收同比增长率 (PIT)",
        "category": "Fundamental",
        "formula": "rev_yoy_pit",
        "description": "季度营业总收入同比增速，核心成长维度。",
        "source": "builtin",
    },
    {
        "id": "fin_profit_yoy_pit",
        "name": "净利润同比增长率 (PIT)",
        "category": "Fundamental",
        "formula": "profit_yoy_pit",
        "description": "季度归母净利润同比增速。",
        "source": "builtin",
    },
    {
        "id": "fin_profit_qoq_pit",
        "name": "净利润环比加速度 (PIT)",
        "category": "Fundamental",
        "formula": "profit_qoq_pit",
        "description": "单季净利润环比增速，捕捉业绩边际拐点与超预期。",
        "source": "builtin",
    },
    {
        "id": "fin_pb_roe_value",
        "name": "PB-ROE 质量价值共振",
        "category": "Fundamental",
        "formula": "0.5 * cs_rank(bp_pit) + 0.5 * cs_rank(roe_pit)",
        "description": "A股机构经典 PB-ROE 框架：买便宜且高ROE的好公司。",
        "source": "builtin",
    },
    {
        "id": "fin_garp_combo",
        "name": "GARP 合理估值成长复合",
        "category": "Fundamental",
        "formula": "0.4 * cs_rank(ep_pit) + 0.3 * cs_rank(profit_yoy_pit) + 0.3 * cs_rank(ocf_yield_pit)",
        "description": "估值 + 净利成长 + 现金流收益率三因子正交复合。",
        "source": "builtin",
    },
    {
        "id": "fin_quality_lowvol",
        "name": "质量防御 (ROE+现金流+低波)",
        "category": "Fundamental",
        "formula": "0.35 * cs_rank(roe_pit) + 0.35 * cs_rank(ocf_yield_pit) + 0.30 * cs_rank(-ts_std(ret1, 20))",
        "description": "穿越牛熊的机构防御型高质量低波动组合因子。",
        "source": "builtin",
    },
    {
        "id": "val_div_yield_pit",
        "name": "现金股息率红利因子 (PIT)",
        "category": "Valuation",
        "formula": "div_yield_pit",
        "description": "严格按分红预案公告日次日生效的真实每股现金分红/收盘价股息率，A股中长期核心红利Alpha。",
        "source": "builtin",
    },
    {
        "id": "fin_div_quality_combo",
        "name": "红利质量共振 (股息率+ROE+低波)",
        "category": "Fundamental",
        "formula": "0.4 * cs_rank(div_yield_pit) + 0.35 * cs_rank(roe_pit) + 0.25 * cs_rank(-ts_std(ret1, 20))",
        "description": "红利低波质量复合因子：兼顾真实现金分红回报、盈利质量与波动防守。",
        "source": "builtin",
    },
    # --- Event-Driven & Chip Concentration Factors (公告日+1严格PIT) ---
    {
        "id": "evt_preview_score",
        "name": "业绩预告事件超预期 (PIT)",
        "category": "Event",
        "formula": "preview_score_pit",
        "description": "东方财富业绩预告类型打分（预增/扭亏正向、首亏/预减负向），公告日次日生效并60日衰减。",
        "source": "builtin",
    },
    {
        "id": "evt_preview_chg",
        "name": "业绩预告净利变动幅度 (PIT)",
        "category": "Event",
        "formula": "preview_chg_pit",
        "description": "业绩预告披露的净利润预计同比变动幅度，捕捉业绩超预期事件驱动。",
        "source": "builtin",
    },
    {
        "id": "evt_holder_conc",
        "name": "股东户数筹码集中度 (PIT)",
        "category": "Event",
        "formula": "holder_chg_pit",
        "description": "股东户数环比减少比例（户数下降=主力筹码向机构集中），严格滞后公告日生效。",
        "source": "builtin",
    },
    # --- Valuation (PIT) ---
    {
        "id": "val_ep_lag1",
        "name": "盈利收益率 EP (PIT)",
        "category": "Valuation",
        "formula": "ep_pit",
        "description": "E/P 盈利收益率，严格滞后无前视。",
        "source": "builtin",
    },
    {
        "id": "val_bp_lag1",
        "name": "账面市值比 BP (PIT)",
        "category": "Valuation",
        "formula": "bp_pit",
        "description": "B/P 账面市值比，大中盘价值锚。",
        "source": "builtin",
    },
    {
        "id": "val_ep_bp_combo",
        "name": "复合估值 EP+BP",
        "category": "Valuation",
        "formula": "0.5 * cs_rank(ep_pit) + 0.5 * cs_rank(bp_pit)",
        "description": "EP 与 BP 等权秩复合估值。",
        "source": "builtin",
    },
    {
        "id": "val_bp_ts_z60",
        "name": "BP 60日自身估值分位",
        "category": "Valuation",
        "formula": "ts_zscore(bp_pit, 60)",
        "description": "衡量当前BP相对过去60日自身区间的便宜程度。",
        "source": "builtin",
    },
    # --- Turnover & Liquidity (A-share #1 Alpha Family!) ---
    {
        "id": "liq_low_turnover_20",
        "name": "20日低换手率异象",
        "category": "Liquidity",
        "formula": "-ts_mean(turnover, 20)",
        "description": "A股历史最稳健异象之一：规避散户过度博弈的高换手标的。",
        "source": "builtin",
    },
    {
        "id": "liq_turnover_stab_20",
        "name": "20日换手率稳定性 (低换手波动)",
        "category": "Liquidity",
        "formula": "-ts_std(turnover, 20)",
        "description": "筹码锁定度指标：换手率越平稳，机构控盘度越高。",
        "source": "builtin",
    },
    {
        "id": "liq_vp_corr_20",
        "name": "20日量价背离 (负相关)",
        "category": "Liquidity",
        "formula": "-ts_corr(close, log(volume + 1.0), 20)",
        "description": "缩量上涨/放量滞涨捕捉，经典高频转日频量价Alpha。",
        "source": "builtin",
    },
    {
        "id": "liq_ret_vol_corr_20",
        "name": "20日收益成交额相关性",
        "category": "Liquidity",
        "formula": "-ts_corr(ret1, log(amount + 1.0), 20)",
        "description": "量价相关性变体，惩罚放量追高与情绪过热。",
        "source": "builtin",
    },
    {
        "id": "liq_amihud_20",
        "name": "20日Amihud非流动性",
        "category": "Liquidity",
        "formula": "-ts_mean(abs(ret1) / (log(amount + 1.0) + 1.0), 20)",
        "description": "单位成交额价格冲击度取反。",
        "source": "builtin",
    },
    {
        "id": "liq_amount_shock",
        "name": "成交额异常缩量",
        "category": "Liquidity",
        "formula": "-log(ts_mean(amount, 5) / (ts_mean(amount, 60) + 1.0))",
        "description": "短期成交额相对季度均值显著放量往往预示见顶。",
        "source": "builtin",
    },
    {
        "id": "liq_vwap_rev_5",
        "name": "5日VWAP偏离反转",
        "category": "Liquidity",
        "formula": "-ts_mean(close / vwap - 1.0, 5)",
        "description": "尾盘相对日内均价拉升的短期均值回复。",
        "source": "builtin",
    },
    # --- Reversal & Microstructure ---
    {
        "id": "rev_5d",
        "name": "5日短期反转",
        "category": "Reversal",
        "formula": "-ts_pct(close, 5)",
        "description": "A股周度均值回复效应。",
        "source": "builtin",
    },
    {
        "id": "rev_20d",
        "name": "20日月度反转",
        "category": "Reversal",
        "formula": "-ts_pct(close, 20)",
        "description": "月度超涨回落/超跌反弹效应。",
        "source": "builtin",
    },
    {
        "id": "rev_intraday_20",
        "name": "20日日内收益反转",
        "category": "Reversal",
        "formula": "-ts_mean(close / open - 1.0, 20)",
        "description": "剥离隔夜跳空后的纯日内情绪反转。",
        "source": "builtin",
    },
    {
        "id": "mom_overnight_20",
        "name": "20日隔夜动量",
        "category": "Momentum",
        "formula": "ts_mean(open / ts_delay(close, 1) - 1.0, 20)",
        "description": "机构/信息驱动的隔夜跳空收益持续性因子。",
        "source": "builtin",
    },
    {
        "id": "micro_overnight_minus_intraday",
        "name": "隔夜减日内剪刀差 (20D)",
        "category": "Reversal",
        "formula": "ts_mean((open / ts_delay(close, 1) - 1.0) - (close / open - 1.0), 20)",
        "description": "A股顶流微观结构因子：做多隔夜强+日内回踩，规避日内散户拉升。",
        "source": "builtin",
    },
    # --- Momentum & Trend ---
    {
        "id": "mom_12_skip1",
        "name": "12个月跳月动量",
        "category": "Momentum",
        "formula": "ts_delay(close, 21) / ts_delay(close, 252) - 1.0",
        "description": "Jegadeesh-Titman 中长期动量，剔除近1月短期反转。",
        "source": "builtin",
    },
    {
        "id": "mom_60_skip5",
        "name": "60日跳周动量",
        "category": "Momentum",
        "formula": "ts_delay(close, 5) / ts_delay(close, 65) - 1.0",
        "description": "季度动量剔除近5日反转。",
        "source": "builtin",
    },
    {
        "id": "mom_vol_adj_60",
        "name": "波动率调整60日动量",
        "category": "Momentum",
        "formula": "ts_pct(close, 60) / (ts_std(ret1, 60) + 0.005)",
        "description": "类夏普动量，奖励稳健上涨、惩罚高波暴涨。",
        "source": "builtin",
    },
    {
        "id": "trend_ma_20_60",
        "name": "均线趋势强度 MA20/MA60",
        "category": "Momentum",
        "formula": "ts_mean(close, 20) / ts_mean(close, 60) - 1.0",
        "description": "连续化双均线趋势发散度。",
        "source": "builtin",
    },
    # --- Volatility & Risk ---
    {
        "id": "vol_low_20",
        "name": "20日低波动异象",
        "category": "Volatility",
        "formula": "-ts_std(ret1, 20)",
        "description": "经典低波动率防御异象。",
        "source": "builtin",
    },
    {
        "id": "vol_low_60",
        "name": "60日低波动异象",
        "category": "Volatility",
        "formula": "-ts_std(ret1, 60)",
        "description": "中长期稳健低波因子。",
        "source": "builtin",
    },
    {
        "id": "vol_hl_range_20",
        "name": "20日低振幅因子",
        "category": "Volatility",
        "formula": "-ts_mean((high - low) / close, 20)",
        "description": "日内振幅均值取反。",
        "source": "builtin",
    },
    {
        "id": "vol_low_beta_60",
        "name": "60日低Beta (BAB)",
        "category": "Volatility",
        "formula": "-ts_beta(ret1, idx_ret1, 60)",
        "description": "Betting Against Beta 低贝塔异象。",
        "source": "builtin",
    },
    {
        "id": "vol_skew_20",
        "name": "20日负偏度 (规避彩票股)",
        "category": "Volatility",
        "formula": "-ts_skew(ret1, 20)",
        "description": "惩罚正偏度彩票股。",
        "source": "builtin",
    },
]


class FactorLibrary:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._matrix_cache: dict[str, pd.DataFrame] = {}
        self._cache_bundle_sig: tuple[int, str, int, int] | None = None
        self._ensure_initialized()

    def _sync_bundle_cache(self, bundle: MarketBundle) -> None:
        sig = (id(bundle), str(bundle.compiled_at), len(bundle.dates), len(bundle.codes))
        if self._cache_bundle_sig != sig:
            self._matrix_cache.clear()
            self._cache_bundle_sig = sig

    def _ensure_initialized(self) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not config.FACTOR_LIBRARY_PATH.is_file():
            self._save_raw([{**f, "created_at": now, "metrics": None} for f in BUILTIN_FACTORS])
            return
        # Merge any newly added v3.0 builtin factors without losing user custom/mined factors!
        existing = json.loads(config.FACTOR_LIBRARY_PATH.read_text(encoding="utf-8"))
        existing_map = {x["id"]: x for x in existing}
        dirty = False
        for bf in BUILTIN_FACTORS:
            if bf["id"] not in existing_map:
                existing.append({**bf, "created_at": now, "metrics": None})
                dirty = True
            else:
                # Update builtin formula if upgraded (e.g. ep_lag1 -> ep_pit)
                if existing_map[bf["id"]].get("source") == "builtin" and existing_map[bf["id"]].get("formula") != bf["formula"]:
                    existing_map[bf["id"]]["formula"] = bf["formula"]
                    existing_map[bf["id"]]["metrics"] = None
                    dirty = True
        if dirty:
            self._save_raw(existing)

    def _load_raw(self) -> list[dict[str, Any]]:
        self._ensure_initialized()
        return json.loads(config.FACTOR_LIBRARY_PATH.read_text(encoding="utf-8"))

    def _save_raw(self, items: list[dict[str, Any]]) -> None:
        config.FACTOR_LIBRARY_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    def clear_cache(self) -> None:
        with self._lock:
            self._matrix_cache.clear()

    def list_factors(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._load_raw()

    def get_factor(self, factor_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self._load_raw():
                if item["id"] == factor_id:
                    return item
        return None

    def upsert_factor(self, item: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            items = self._load_raw()
            fid = item["id"]
            self._matrix_cache.pop(fid, None)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            item = {**item, "updated_at": now}
            if "created_at" not in item:
                item["created_at"] = now
            replaced = False
            for i, existing in enumerate(items):
                if existing["id"] == fid:
                    items[i] = item
                    replaced = True
                    break
            if not replaced:
                items.append(item)
            self._save_raw(items)
            return item

    def delete_factor(self, factor_id: str) -> bool:
        with self._lock:
            items = self._load_raw()
            new_items = [x for x in items if x["id"] != factor_id]
            if len(new_items) == len(items):
                return False
            self._matrix_cache.pop(factor_id, None)
            self._save_raw(new_items)
            return True

    def compute_matrix(self, factor_id: str, bundle: MarketBundle) -> pd.DataFrame:
        with self._lock:
            self._sync_bundle_cache(bundle)
            if factor_id in self._matrix_cache:
                return self._matrix_cache[factor_id]
            meta = self.get_factor(factor_id)
            if meta is None:
                raise KeyError(f"Factor '{factor_id}' not found")
            mat = evaluate_formula(meta["formula"], bundle.fields)
            self._matrix_cache[factor_id] = mat
            return mat

    def evaluate_all_missing(
        self,
        bundle: MarketBundle,
        force: bool = False,
        horizon: int = config.DEFAULT_HORIZON,
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = self._load_raw()
            dirty = False
            for item in items:
                if item.get("metrics") is not None and not force:
                    continue
                try:
                    mat = evaluate_formula(item["formula"], bundle.fields)
                    self._matrix_cache[item["id"]] = mat
                    res = evaluate_factor_matrix(mat, bundle, horizon=horizon, include_quantiles=True)
                    item["metrics"] = {
                        "grade": res["grade"],
                        "verdict": res["verdict"],
                        "direction": res["direction"],
                        "coverage": res["coverage"],
                        "train_ic": res["train"]["mean_ic"],
                        "train_icir": res["train"]["icir"],
                        "oos_ic": res["oos"]["mean_ic"],
                        "oos_icir": res["oos"]["icir"],
                        "oos_t_hac": res["oos"]["t_stat_hac"],
                        "full_ic": res["full"]["mean_ic"],
                        "full_icir": res["full"]["icir"],
                        "full_t_hac": res["full"]["t_stat_hac"],
                        "positive_years": res["positive_years"],
                        "total_years": res["total_years"],
                        "monotonicity": res["quantiles"]["monotonicity"],
                        "q5_minus_q1_ann": res["quantiles"]["q5_minus_q1_ann"],
                        "autocorr_1d": res["autocorr_1d"],
                    }
                    dirty = True
                except Exception as exc:
                    item["metrics"] = {"grade": "Error", "verdict": str(exc)}
                    dirty = True
            if dirty:
                self._save_raw(items)
            return items


factor_library = FactorLibrary()
