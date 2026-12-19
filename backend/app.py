"""AlphaForge Quant v3.0 — Institutional Personal Quant FastAPI Backend."""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
import re
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.api.jobs import job_manager
from backend.core import config
from backend.core.auto_research import get_champion, load_research_history, run_autonomous_research_cycle
from backend.core.backtest_engine import (
    BacktestConfig,
    get_backtest_run,
    list_backtest_runs,
    run_portfolio_backtest,
)
from backend.core.data_doctor import run_data_doctor
from backend.core.data_store import data_store
from backend.core.ensemble_engine import train_triple_ensemble
from backend.core.factor_dsl import DSL_FIELDS, DSL_OPERATORS, FormulaError, evaluate_formula
from backend.core.factor_eval import evaluate_factor_matrix, pairwise_factor_correlation
from backend.core.factor_miner import run_factor_mining
from backend.core.factor_zoo import factor_library
from backend.core.gpu_engine import get_gpu_status, gpu_mine_factors, gpu_train_alphanet
from backend.core.logging_setup import get_recent_logs, log
from backend.core.ml_engine import delete_model, list_models, load_model_scores, train_multifactor_model
from backend.core.paper_engine import paper_engine
from backend.core.risk_guard import export_orders_csv
from backend.core.risk_radar import scan_portfolio_risk_radar
from backend.core.scheduler import daily_scheduler


@asynccontextmanager
async def lifespan(_app: FastAPI):
    daily_scheduler.start()
    yield
    daily_scheduler.stop()


app = FastAPI(
    title="AlphaForge Quant Terminal v4.5",
    description="GPU-Accelerated A-Share Factor Mining, PIT Fundamental & Event Research, Backtesting & Paper Trading Terminal",
    version="4.5.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request Schemas ---

class FactorEvalRequest(BaseModel):
    formula: str = Field(..., min_length=1, max_length=600)
    horizon: int = Field(default=10, ge=1, le=20)
    train_end: str = Field(default=config.DEFAULT_TRAIN_END)
    oos_start: str = Field(default=config.DEFAULT_OOS_START)
    neutralize_liq: bool = True
    label_mode: str = Field(default="open", pattern="^(open|close)$")


class FactorSaveRequest(BaseModel):
    id: str | None = None
    name: str = Field(..., min_length=1, max_length=120)
    category: str = Field(default="Custom", max_length=40)
    formula: str = Field(..., min_length=1, max_length=600)
    description: str = Field(default="", max_length=500)
    source: str = Field(default="custom")


class FactorMineRequest(BaseModel):
    mode: str = Field(default="gpu_cuda", pattern="^(gpu_cuda|gp|template|hybrid)$")
    n_candidates: int = Field(default=320, ge=40, le=2000)
    population_size: int = Field(default=32, ge=10, le=120)
    generations: int = Field(default=4, ge=1, le=12)
    horizon: int = Field(default=10, ge=1, le=20)
    train_end: str = Field(default=config.DEFAULT_TRAIN_END)
    oos_start: str = Field(default=config.DEFAULT_OOS_START)
    min_train_icir: float = Field(default=0.08, ge=0.01, le=0.5)
    max_corr: float = Field(default=0.70, ge=0.3, le=0.98)
    top_n: int = Field(default=12, ge=3, le=30)
    seed: int = Field(default=42, ge=0, le=999999)


class CorrelationRequest(BaseModel):
    factor_ids: list[str] = Field(..., min_length=2, max_length=35)


class TrainModelRequest(BaseModel):
    factor_ids: list[str] = Field(..., min_length=1, max_length=40)
    method: str = Field(default="triple_ensemble", pattern="^(triple_ensemble|gpu_alphanet|equal_weight|icir_weight|ridge|lightgbm)$")
    model_name: str | None = None
    horizon: int = Field(default=10, ge=1, le=20)
    neutralize_liq: bool = True
    embargo_days: int = Field(default=12, ge=5, le=40)
    ridge_alpha: float = Field(default=100.0, ge=0.1, le=10000.0)
    epochs: int = Field(default=28, ge=8, le=80)


class AutoResearchRequest(BaseModel):
    n_candidates: int = Field(default=320, ge=80, le=2000)
    min_train_icir: float = Field(default=0.09, ge=0.02, le=0.4)
    max_corr: float = Field(default=0.68, ge=0.3, le=0.95)
    min_oos_ic: float = Field(default=0.018, ge=0.005, le=0.1)
    min_oos_icir: float = Field(default=0.14, ge=0.05, le=0.5)
    retrain_challenger: bool = True
    auto_bind_champion: bool = False
    seed: int | None = None


class BacktestRequest(BaseModel):
    strategy_type: str = Field(default="alpha_model", pattern="^(alpha_model|single_factor|dual_ma)$")
    source_id: str = Field(default="")
    start_date: str = Field(default="2022-01-01")
    end_date: str = Field(default="2026-12-31")
    initial_cash: float = Field(default=config.DEFAULT_INITIAL_CASH, ge=10_000, le=100_000_000)
    top_k: int = Field(default=config.DEFAULT_TOP_K, ge=1, le=50)
    max_single_weight: float = Field(default=config.DEFAULT_MAX_SINGLE_WEIGHT, ge=0.03, le=0.5)
    max_industry_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    vol_target: float = Field(default=0.0, ge=0.0, le=0.6)
    stop_loss_pct: float = Field(default=0.14, ge=0.0, le=0.5)
    weighting: str = Field(default="inv_vol", pattern="^(equal|inv_vol)$")
    rebalance_freq: str = Field(default="monthly", pattern="^(daily|weekly|biweekly|monthly)$")
    score_smoothing: int = Field(default=10, ge=0, le=60)
    sell_rank_buffer: int = Field(default=48, ge=1, le=200)
    min_hold_days: int = Field(default=10, ge=1, le=60)
    max_turnover_names: int = Field(default=3, ge=0, le=30)
    execution_price: str = Field(default="next_open", pattern="^(next_open|close)$")
    commission_rate: float = Field(default=config.DEFAULT_COMMISSION_RATE, ge=0.0, le=0.01)
    stamp_tax_rate: float = Field(default=config.DEFAULT_STAMP_TAX_RATE, ge=0.0, le=0.01)
    slippage: float = Field(default=config.DEFAULT_SLIPPAGE, ge=0.0, le=0.02)
    index_gate: bool = False
    index_ma_weeks: int = Field(default=48, ge=10, le=100)
    dd_halt: float = Field(default=0.20, ge=0.0, le=0.6)
    dd_resume: float = Field(default=0.10, ge=0.0, le=0.5)
    benchmark: str = Field(default="000300", pattern="^(000300|000905|000852|399006|000688)$")
    ma_fast: int = Field(default=20, ge=3, le=120)
    ma_slow: int = Field(default=60, ge=10, le=250)


class PaperOrderRequest(BaseModel):
    code: str
    side: str = Field(..., pattern="^(BUY|SELL|buy|sell)$")
    shares: int = Field(..., ge=100, le=10_000_000)
    reason: str = "手动模拟委托"


class PaperRebalanceRequest(BaseModel):
    model_id: str | None = None
    dry_run: bool = False


class PaperSettingsRequest(BaseModel):
    active_model_id: str | None = None
    top_k: int | None = None
    max_single_weight: float | None = None
    sell_rank_buffer: int | None = None
    benchmark: str | None = None


class PaperResetRequest(BaseModel):
    initial_cash: float = Field(default=200_000.0, ge=10_000, le=100_000_000)
    active_model_id: str = ""
    top_k: int = 10


class SchedulerConfigRequest(BaseModel):
    enabled: bool | None = None
    run_time: str | None = None
    sync_data: bool | None = None
    sync_max_stocks: int | None = None
    auto_rebalance: bool | None = None
    dry_run: bool | None = None
    weekly_auto_mine: bool | None = None
    webhook_url: str | None = None


class DataSyncRequest(BaseModel):
    max_stocks: int = Field(default=0, ge=0, le=3000)


class UniverseExpandRequest(BaseModel):
    target: str = Field(default="csi500", pattern="^(csi500|csi1000|financials)$")
    max_new: int = Field(default=100, ge=10, le=1000)


# --- Health, GPU & Overview ---

@app.get("/api/health")
def api_health() -> dict[str, Any]:
    bundle = data_store.get_bundle()
    return {"status": "ok", "gpu": get_gpu_status(), "data": bundle.summary()}


@app.get("/api/gpu/status")
def api_gpu_status() -> dict[str, Any]:
    return get_gpu_status()


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    bundle = data_store.get_bundle()
    factors = factor_library.evaluate_all_missing(bundle)
    models = list_models()
    runs = list_backtest_runs(limit=12)
    paper = paper_engine.get_state(bundle)
    sched = daily_scheduler.get_config()

    ranked_factors = [
        f for f in factors
        if isinstance(f.get("metrics"), dict) and isinstance(f["metrics"].get("oos_icir"), (int, float))
    ]
    ranked_factors.sort(key=lambda x: abs(x["metrics"]["oos_icir"]), reverse=True)

    grade_counts = {"A": 0, "B": 0, "C": 0, "Reject": 0}
    for f in ranked_factors:
        g = f["metrics"].get("grade", "Reject")
        if g in grade_counts:
            grade_counts[g] += 1

    champion = get_champion()
    latest_run = None
    if champion and champion.get("run_id"):
        try:
            latest_run = get_backtest_run(champion["run_id"])
        except Exception:
            latest_run = None
    if latest_run is None and runs:
        try:
            latest_run = get_backtest_run(runs[0]["run_id"])
        except Exception:
            latest_run = None

    baseline_run = None
    for r in runs:
        if latest_run and r["run_id"] == latest_run.get("run_id"):
            continue
        if r.get("strategy_type") == "dual_ma" or (latest_run and r.get("source_id") != latest_run.get("config", {}).get("source_id")):
            try:
                baseline_run = get_backtest_run(r["run_id"])
                break
            except Exception:
                continue

    pos_codes = [p["code"] for p in paper.get("positions", [])]
    quick_radar = scan_portfolio_risk_radar(bundle, pos_codes, fetch_live_news=False) if pos_codes else {
        "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "live_news_enabled": False,
        "summary": {"red": 0, "amber": 0, "green": 0, "total": 0},
        "items": [],
    }

    # 120-day normalized 5-index style rotation curves (base = 0%)
    idx_compare_dates: list[str] = []
    idx_compare_series: dict[str, dict[str, Any]] = {}
    name_map = {"000300": "沪深300", "000905": "中证500", "000852": "中证1000", "399006": "创业板指", "000688": "科创50"}
    if "000300" in bundle.index_data:
        ref_dates = list(bundle.index_data["000300"].index[-120:])
        idx_compare_dates = [str(d) for d in ref_dates]
        for ic in ("000300", "000905", "000852", "399006", "000688"):
            df_i = bundle.index_data.get(ic)
            if df_i is not None and not df_i.empty:
                s_i = df_i["close"].reindex(ref_dates).ffill().bfill()
                base = float(s_i.iloc[0]) if len(s_i) and s_i.iloc[0] else 1.0
                idx_compare_series[ic] = {
                    "name": name_map.get(ic, ic),
                    "values": [round((float(v) / base - 1.0) * 100.0, 2) for v in s_i.to_numpy()],
                }

    return {
        "data": bundle.summary(),
        "market_pulse": data_store.get_market_pulse(),
        "index_compare": {"dates": idx_compare_dates, "series": idx_compare_series},
        "gpu": get_gpu_status(),
        "champion": champion,
        "doctor_score": run_data_doctor(bundle)["health_score"],
        "risk_radar": quick_radar,
        "paper": {
            "equity": paper["equity"],
            "cash": paper["cash"],
            "gross_exposure": paper.get("gross_exposure", 0.0),
            "total_return": paper["total_return"],
            "total_pnl": paper["total_pnl"],
            "positions_count": len(paper["positions"]),
            "active_model_id": paper["account"].get("active_model_id"),
            "positions": paper.get("positions", [])[:15],
            "equity_curve": paper.get("equity_curve", [])[-90:],
        },
        "scheduler": sched,
        "stats": {
            "total_factors": len(factors),
            "grade_counts": grade_counts,
            "total_models": len(models),
            "total_backtests": len(runs),
        },
        "top_factors": ranked_factors[:10],
        "recent_models": models[:6],
        "recent_runs": runs[:8],
        "latest_backtest": latest_run,
        "baseline_backtest": baseline_run,
        "dsl_reference": {"fields": DSL_FIELDS, "operators": DSL_OPERATORS},
    }


# --- Market Explorer & Individual Stock K-Line / Financials ---

@app.get("/api/market/pulse")
def api_market_pulse() -> dict[str, Any]:
    return {"pulse": data_store.get_market_pulse()}


@app.get("/api/market/stocks")
def api_market_stocks(q: str = "", industry: str = "", limit: int = 80) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    close_last = bundle.fields["close"].iloc[-1]
    ret_last = bundle.fields["ret1"].iloc[-1]
    amt_last = bundle.fields["amount"].iloc[-1]
    to_last = bundle.fields["turnover"].iloc[-1]
    roe_last = bundle.fields["roe_pit"].iloc[-1]
    rev_last = bundle.fields["rev_yoy_pit"].iloc[-1]
    prof_last = bundle.fields["profit_yoy_pit"].iloc[-1]
    ep_last = bundle.fields["ep_pit"].iloc[-1]
    bp_last = bundle.fields["bp_pit"].iloc[-1]

    ql = q.strip().lower()
    rows = []
    for code in bundle.codes:
        m_row = bundle.meta.loc[code] if code in bundle.meta.index else None
        name = str(m_row["name"]) if m_row is not None else str(code)
        ind = str(m_row["industry"]) if (m_row is not None and "industry" in m_row.index) else "未知"
        if industry and industry != "ALL" and ind != industry:
            continue
        if ql and (ql not in code.lower() and ql not in name.lower() and ql not in ind.lower()):
            continue
        c_v = close_last[code]
        r_v = ret_last[code]
        a_v = amt_last[code]
        rows.append({
            "code": str(code),
            "name": name,
            "industry": ind,
            "close": round(float(c_v), 2) if c_v == c_v else None,
            "ret1": round(float(r_v), 4) if r_v == r_v else None,
            "amount_m": round(float(a_v) / 1e6, 1) if a_v == a_v else 0.0,
            "turnover": round(float(to_last[code]), 4) if to_last[code] == to_last[code] else None,
            "roe_pit": round(float(roe_last[code]), 2) if roe_last[code] == roe_last[code] else None,
            "rev_yoy": round(float(rev_last[code]), 1) if rev_last[code] == rev_last[code] else None,
            "profit_yoy": round(float(prof_last[code]), 1) if prof_last[code] == prof_last[code] else None,
            "ep_pit": round(float(ep_last[code]), 4) if ep_last[code] == ep_last[code] else None,
            "bp_pit": round(float(bp_last[code]), 4) if bp_last[code] == bp_last[code] else None,
        })
    rows.sort(key=lambda x: x["amount_m"] or 0.0, reverse=True)
    industries = sorted(bundle.meta["industry"].dropna().unique().tolist()) if "industry" in bundle.meta.columns else []
    return {"total": len(rows), "industries": industries, "stocks": rows[:limit]}


@app.get("/api/market/stock/{code}")
def api_stock_detail(code: str, bars: int = 300) -> dict[str, Any]:
    try:
        return data_store.get_stock_detail(code, limit_bars=bars)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- Factor DSL, Library & Mining ---

@app.get("/api/dsl/reference")
def api_dsl_reference() -> dict[str, Any]:
    return {"fields": DSL_FIELDS, "operators": DSL_OPERATORS}


@app.get("/api/factors")
def api_list_factors(refresh: bool = False) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    factors = factor_library.evaluate_all_missing(bundle, force=refresh)
    return {"factors": factors}


@app.get("/api/factors/{factor_id}/evaluate")
def api_evaluate_saved_factor(
    factor_id: str,
    horizon: int = 10,
    neutralize_liq: bool = True,
    label_mode: str = "open",
) -> dict[str, Any]:
    meta = factor_library.get_factor(factor_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Factor '{factor_id}' not found")
    bundle = data_store.get_bundle()
    try:
        mat = evaluate_formula(meta["formula"], bundle.fields)
        res = evaluate_factor_matrix(mat, bundle, horizon=horizon, neutralize_liq=neutralize_liq, label_mode=label_mode)
        return {"factor": meta, "evaluation": res}
    except FormulaError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/factors/evaluate")
def api_evaluate_formula(req: FactorEvalRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    try:
        mat = evaluate_formula(req.formula, bundle.fields)
        res = evaluate_factor_matrix(
            mat, bundle, horizon=req.horizon, train_end=req.train_end, oos_start=req.oos_start,
            neutralize_liq=req.neutralize_liq, label_mode=req.label_mode,
        )
        return {"formula": req.formula, "evaluation": res}
    except FormulaError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/factors")
def api_save_factor(req: FactorSaveRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    try:
        mat = evaluate_formula(req.formula, bundle.fields)
        res = evaluate_factor_matrix(mat, bundle, include_quantiles=True)
    except FormulaError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    fid = req.id
    if not fid:
        slug = re.sub(r"[^a-zA-Z0-9_]+", "_", req.name.lower()).strip("_")[:24] or "alpha"
        fid = f"custom_{slug}_{datetime.now().strftime('%H%M%S')}"

    saved = factor_library.upsert_factor({
        "id": fid,
        "name": req.name,
        "category": req.category,
        "formula": req.formula,
        "description": req.description,
        "source": req.source,
        "metrics": {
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
        },
    })
    return {"factor": saved, "evaluation": res}


@app.delete("/api/factors/{factor_id}")
def api_delete_factor(factor_id: str) -> dict[str, Any]:
    if not factor_library.delete_factor(factor_id):
        raise HTTPException(status_code=404, detail="Factor not found")
    return {"deleted": factor_id}


@app.post("/api/factors/correlation")
def api_factor_correlation(req: CorrelationRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    mats = {fid: factor_library.compute_matrix(fid, bundle) for fid in req.factor_ids}
    return pairwise_factor_correlation(mats)


@app.post("/api/mining/start")
def api_start_mining(req: FactorMineRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    existing_mats = []
    for f in factor_library.list_factors():
        try:
            existing_mats.append(factor_library.compute_matrix(f["id"], bundle))
        except Exception:
            continue

    def _task(progress_cb):
        if req.mode == "gpu_cuda":
            return gpu_mine_factors(
                bundle=bundle,
                n_candidates=req.n_candidates,
                horizon=req.horizon,
                train_end=req.train_end,
                oos_start=req.oos_start,
                min_train_icir=req.min_train_icir,
                max_corr=req.max_corr,
                top_n=req.top_n,
                seed=req.seed,
                existing_matrices=existing_mats,
                progress_cb=progress_cb,
            )
        return run_factor_mining(
            bundle=bundle,
            mode=req.mode,
            population_size=req.population_size,
            generations=req.generations,
            horizon=req.horizon,
            train_end=req.train_end,
            oos_start=req.oos_start,
            min_train_icir=req.min_train_icir,
            max_corr=req.max_corr,
            top_n=req.top_n,
            seed=req.seed,
            existing_matrices=existing_mats,
            progress_cb=progress_cb,
        )

    job = job_manager.submit("mining", _task)
    return {"job": job}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict[str, Any]:
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job": job}


# --- Multi-Factor & GPU AlphaNet Studio ---

@app.get("/api/models")
def api_list_models() -> dict[str, Any]:
    return {"models": list_models()}


@app.post("/api/models/train")
def api_train_model(req: TrainModelRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    try:
        if req.method == "triple_ensemble":
            meta = train_triple_ensemble(
                bundle=bundle,
                factor_ids=req.factor_ids,
                model_name=req.model_name,
                horizon=req.horizon,
                neutralize_ind_size=req.neutralize_liq,
                embargo_days=req.embargo_days,
            )
        elif req.method == "gpu_alphanet":
            meta = gpu_train_alphanet(
                bundle=bundle,
                factor_ids=req.factor_ids,
                model_name=req.model_name,
                horizon=req.horizon,
                neutralize_ind_size=req.neutralize_liq,
                embargo_days=req.embargo_days,
                epochs=req.epochs,
            )
        else:
            meta = train_multifactor_model(
                bundle=bundle,
                factor_ids=req.factor_ids,
                method=req.method,
                model_name=req.model_name,
                horizon=req.horizon,
                neutralize_liq=req.neutralize_liq,
                embargo_days=req.embargo_days,
                ridge_alpha=req.ridge_alpha,
            )
        return {"model": meta}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Autonomous Factor Mining & Champion/Challenger Pipeline ---

@app.get("/api/auto-research/status")
def api_auto_research_status() -> dict[str, Any]:
    return {"champion": get_champion(), "history": load_research_history(limit=15)}


@app.post("/api/auto-research/run")
def api_auto_research_run(req: AutoResearchRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()

    def _task(progress_cb):
        return run_autonomous_research_cycle(
            bundle=bundle,
            n_candidates=req.n_candidates,
            min_train_icir=req.min_train_icir,
            max_corr=req.max_corr,
            min_oos_ic=req.min_oos_ic,
            min_oos_icir=req.min_oos_icir,
            retrain_challenger=req.retrain_challenger,
            auto_bind_champion=req.auto_bind_champion,
            seed=req.seed,
            progress_cb=progress_cb,
        )

    job = job_manager.submit("auto_research", _task)
    return {"job": job}


@app.delete("/api/models/{model_id}")
def api_delete_model(model_id: str) -> dict[str, Any]:
    if not delete_model(model_id):
        raise HTTPException(status_code=404, detail="Model not found")
    return {"deleted": model_id}


# --- Portfolio Backtest ---

@app.post("/api/backtest/run")
def api_run_backtest(req: BacktestRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    score_mat = None
    if req.strategy_type == "alpha_model":
        if not req.source_id:
            raise HTTPException(status_code=400, detail="source_id (model_id) is required")
        try:
            score_mat = load_model_scores(req.source_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    elif req.strategy_type == "single_factor":
        if not req.source_id:
            raise HTTPException(status_code=400, detail="source_id (factor_id) is required")
        try:
            score_mat = factor_library.compute_matrix(req.source_id, bundle)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    cfg = BacktestConfig(
        strategy_type=req.strategy_type,
        source_id=req.source_id,
        start_date=req.start_date,
        end_date=req.end_date,
        initial_cash=req.initial_cash,
        top_k=req.top_k,
        max_single_weight=req.max_single_weight,
        max_industry_weight=req.max_industry_weight,
        vol_target=req.vol_target,
        stop_loss_pct=req.stop_loss_pct,
        weighting=req.weighting,
        rebalance_freq=req.rebalance_freq,
        score_smoothing=req.score_smoothing,
        sell_rank_buffer=req.sell_rank_buffer,
        min_hold_days=req.min_hold_days,
        max_turnover_names=req.max_turnover_names,
        execution_price=req.execution_price,
        commission_rate=req.commission_rate,
        stamp_tax_rate=req.stamp_tax_rate,
        slippage=req.slippage,
        index_gate=req.index_gate,
        index_ma_weeks=req.index_ma_weeks,
        dd_halt=req.dd_halt,
        dd_resume=req.dd_resume,
        benchmark=req.benchmark,
        ma_fast=req.ma_fast,
        ma_slow=req.ma_slow,
    )
    try:
        res = run_portfolio_backtest(bundle, score_mat, cfg, save_run=True)
        return {"backtest": res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/backtest/runs")
def api_list_backtest_runs() -> dict[str, Any]:
    return {"runs": list_backtest_runs(limit=25)}


@app.get("/api/backtest/runs/{run_id}")
def api_get_backtest_run(run_id: str) -> dict[str, Any]:
    try:
        return {"backtest": get_backtest_run(run_id)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- Persistent Paper Trading & Daily Scheduler ---

@app.get("/api/paper/state")
def api_paper_state() -> dict[str, Any]:
    bundle = data_store.get_bundle()
    return {"paper": paper_engine.mark_to_market(bundle)}


@app.post("/api/paper/precheck")
def api_paper_precheck(req: PaperOrderRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    return {"check": paper_engine.precheck_order(bundle, req.code, req.side, req.shares)}


@app.get("/api/paper/export-orders")
def api_paper_export_orders(fmt: str = "qmt"):
    bundle = data_store.get_bundle()
    try:
        reb = paper_engine.auto_rebalance(bundle, dry_run=True)
        orders = reb["planned_sells"] + reb["planned_buys"]
        csv_body = export_orders_csv(orders, fmt=fmt)
        return PlainTextResponse(
            content="\ufeff" + csv_body,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="alphaforge_orders_{fmt}.csv"'},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/system/doctor")
def api_system_doctor() -> dict[str, Any]:
    bundle = data_store.get_bundle()
    return {"doctor": run_data_doctor(bundle), "gpu": get_gpu_status(), "champion": get_champion()}


@app.get("/api/system/logs")
def api_system_logs(limit: int = 120, level: str = "ALL") -> dict[str, Any]:
    return {"logs": get_recent_logs(limit=limit, level=level)}


@app.get("/api/risk-radar/scan")
def api_risk_radar_scan(live_news: bool = True, codes: str = "") -> dict[str, Any]:
    bundle = data_store.get_bundle()
    target_codes: list[str] = []
    if codes.strip():
        target_codes = [c.strip().zfill(6) for c in codes.split(",") if c.strip()]
    else:
        paper = paper_engine.get_state(bundle)
        target_codes = [p["code"] for p in paper.get("positions", [])]
        if not target_codes:
            champ = get_champion()
            mid = (champ or {}).get("model_id") or paper["account"].get("active_model_id")
            if mid:
                try:
                    sc = load_model_scores(mid).iloc[-1].dropna().sort_values(ascending=False)
                    target_codes = list(sc.index[:12])
                except Exception:
                    target_codes = []
    return {"radar": scan_portfolio_risk_radar(bundle, target_codes, fetch_live_news=live_news)}


@app.post("/api/paper/order")
def api_paper_order(req: PaperOrderRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    try:
        order = paper_engine.place_order(bundle, req.code, req.side, req.shares, source="MANUAL", reason=req.reason)
        return {"order": order, "paper": paper_engine.get_state(bundle)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/paper/rebalance")
def api_paper_rebalance(req: PaperRebalanceRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    try:
        res = paper_engine.auto_rebalance(bundle, model_id=req.model_id, dry_run=req.dry_run)
        return {"rebalance": res, "paper": paper_engine.get_state(bundle)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/paper/settings")
def api_paper_settings(req: PaperSettingsRequest) -> dict[str, Any]:
    acc = paper_engine.update_settings(
        active_model_id=req.active_model_id,
        top_k=req.top_k,
        max_single_weight=req.max_single_weight,
        sell_rank_buffer=req.sell_rank_buffer,
        benchmark=req.benchmark,
    )
    return {"account": acc}


@app.post("/api/paper/reset")
def api_paper_reset(req: PaperResetRequest) -> dict[str, Any]:
    bundle = data_store.get_bundle()
    paper_engine.reset_account(initial_cash=req.initial_cash, active_model_id=req.active_model_id, top_k=req.top_k)
    return {"paper": paper_engine.mark_to_market(bundle)}


@app.get("/api/scheduler/config")
def api_scheduler_get() -> dict[str, Any]:
    return {"scheduler": daily_scheduler.get_config()}


@app.post("/api/scheduler/config")
def api_scheduler_update(req: SchedulerConfigRequest) -> dict[str, Any]:
    return {"scheduler": daily_scheduler.update_config(req.model_dump())}


@app.post("/api/scheduler/run-now")
def api_scheduler_run_now(sync_data: bool = False) -> dict[str, Any]:
    def _task(_cb):
        return daily_scheduler.run_pipeline_now(trigger_type="MANUAL", override_sync=sync_data)

    job = job_manager.submit("daily_pipeline", _task)
    return {"job": job}


# --- Data Center & Universe Expansion ---

@app.get("/api/data/status")
def api_data_status() -> dict[str, Any]:
    bundle = data_store.get_bundle()
    return {"summary": bundle.summary(), "last_date": str(bundle.dates[-1])}


@app.post("/api/data/sync")
def api_sync_data(req: DataSyncRequest) -> dict[str, Any]:
    def _task(progress_cb):
        return data_store.sync_incremental_akshare(max_stocks=req.max_stocks, progress_cb=progress_cb)

    job = job_manager.submit("data_sync", _task)
    return {"job": job}


@app.post("/api/data/rebuild-cache")
def api_rebuild_cache() -> dict[str, Any]:
    factor_library.clear_cache()
    bundle = data_store.get_bundle(force_rebuild=True)
    return {"summary": bundle.summary()}


# --- Serve Built Frontend SPA ---

if (config.FRONTEND_DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=config.FRONTEND_DIST_DIR / "assets"), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found")
    dist_index = config.FRONTEND_DIST_DIR / "index.html"
    if dist_index.is_file():
        candidate = (config.FRONTEND_DIST_DIR / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(config.FRONTEND_DIST_DIR.resolve()):
            return FileResponse(candidate)
        return FileResponse(dist_index)
    return {"name": "AlphaForge Quant Terminal v3.0", "docs": "/docs"}
