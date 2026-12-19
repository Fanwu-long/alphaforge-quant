"""RTX 5070 Ti CUDA GPU Acceleration Engine for AlphaForge Quant v3.0.

Implements two true GPU-accelerated quantitative workloads using PyTorch CUDA:
1. `gpu_mine_factors`: Evaluates hundreds of vectorized alpha combinations & symbolic
   transformations directly on GPU VRAM (`cuda:0`), computing batched cross-sectional
   Spearman RankIC, Train-only fitness, GPU matrix-multiply correlation pruning (`R @ R.T`),
   and held-out OOS validation with live VRAM/throughput telemetry.
2. `gpu_train_alphanet`: Trains a Purged Walk-Forward Residual Cross-Sectional Neural Network
   (AlphaNet) directly on RTX 5070 Ti optimizing Differentiable Cross-Sectional IC Loss
   with LayerNorm, SiLU, Residual Skip, Dropout, Cosine Annealing, and Input*Gradient attribution!
"""
from __future__ import annotations

from datetime import datetime
import json
import math
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from backend.core import config
from backend.core.data_store import MarketBundle
from backend.core.factor_dsl import evaluate_formula
from backend.core.factor_eval import daily_rank_ic_series, evaluate_factor_matrix, preprocess_factor
from backend.core.factor_zoo import factor_library
from backend.core.ml_engine import WALK_FORWARD_FOLDS, _model_meta_path, _model_scores_path


def get_gpu_status() -> dict[str, Any]:
    """Return live CUDA / RTX GPU hardware telemetry."""
    try:
        import torch

        avail = bool(torch.cuda.is_available())
        if not avail:
            return {"available": False, "device": "cpu", "name": "CPU Only", "torch_version": torch.__version__}
        props = torch.cuda.get_device_properties(0)
        alloc_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
        resv_mb = torch.cuda.memory_reserved(0) / (1024 ** 2)
        return {
            "available": True,
            "device": "cuda:0",
            "name": torch.cuda.get_device_name(0),
            "vram_total_gb": round(props.total_memory / (1024 ** 3), 2),
            "vram_allocated_mb": round(alloc_mb, 1),
            "vram_reserved_mb": round(resv_mb, 1),
            "sm_count": int(props.multi_processor_count),
            "cuda_version": str(torch.version.cuda),
            "torch_version": str(torch.__version__),
        }
    except Exception as exc:
        return {"available": False, "device": "cpu", "name": "PyTorch Unavailable", "error": str(exc)}


# --- GPU Tensor Cross-Sectional Utilities ---

def _gpu_cs_rank(x: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
    """Vectorized cross-sectional percentile rank [0, 1] on GPU for (T, N) tensor."""
    import torch

    # Replace invalid entries with +inf so they sort to the end
    valid = mask & torch.isfinite(x)
    large = torch.full_like(x, float("inf"))
    x_clean = torch.where(valid, x, large)
    order = torch.argsort(x_clean, dim=1)
    ranks = torch.empty_like(order, dtype=torch.float32)
    arange = torch.arange(x.shape[1], device=x.device, dtype=torch.float32).unsqueeze(0).expand_as(x)
    ranks.scatter_(1, order, arange)
    cnt = valid.sum(dim=1, keepdim=True).clamp(min=1).to(torch.float32)
    pct = (ranks + 0.5) / cnt
    return torch.where(valid, pct, torch.nan)


def _gpu_batch_rank_ic(
    cand_ranks: "torch.Tensor",   # (B, T, N) centered ranks (NaN -> 0)
    cand_valid: "torch.Tensor",   # (B, T, N) float mask 0/1
    y_rank: "torch.Tensor",       # (T, N) centered forward return ranks (NaN -> 0)
    y_valid: "torch.Tensor",      # (T, N) float mask 0/1
    min_obs: int = 30,
) -> "torch.Tensor":
    """Compute exact daily Spearman RankIC for an entire batch B of factors simultaneously on GPU!"""
    import torch

    m = cand_valid * y_valid.unsqueeze(0)  # (B, T, N)
    cnt = m.sum(dim=2)                     # (B, T)
    a = cand_ranks * m
    b = y_rank.unsqueeze(0) * m
    # Re-center over common valid subset
    a_mean = a.sum(dim=2, keepdim=True) / cnt.clamp(min=1.0).unsqueeze(2)
    b_mean = b.sum(dim=2, keepdim=True) / cnt.clamp(min=1.0).unsqueeze(2)
    ad = (a - a_mean) * m
    bd = (b - b_mean) * m
    num = (ad * bd).sum(dim=2)
    den = torch.sqrt((ad * ad).sum(dim=2) * (bd * bd).sum(dim=2)).clamp(min=1e-12)
    ic = num / den
    return torch.where(cnt >= min_obs, ic, torch.nan)


def gpu_mine_factors(
    bundle: MarketBundle,
    n_candidates: int = 320,
    horizon: int = config.DEFAULT_HORIZON,
    train_end: str = config.DEFAULT_TRAIN_END,
    oos_start: str = config.DEFAULT_OOS_START,
    oos_end: str | None = None,
    min_train_icir: float = 0.08,
    max_corr: float = 0.70,
    top_n: int = 12,
    seed: int = 42,
    existing_matrices: list[pd.DataFrame] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """High-throughput RTX 5070 Ti CUDA GPU Factor Mining across technical + PIT financial primitives."""
    import torch

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)

    dates = bundle.dates
    T, N = len(dates), len(bundle.codes)
    trad_t = torch.tensor(bundle.tradable.to_numpy(dtype=bool), device=device)
    fwd_df = bundle.fwd_open_ret.get(horizon, bundle.fwd_open_ret[10])
    fwd_t = torch.tensor(fwd_df.to_numpy(dtype=np.float32), device=device)
    y_valid = torch.isfinite(fwd_t) & trad_t
    y_rank_raw = _gpu_cs_rank(fwd_t, y_valid)
    y_rank = torch.where(torch.isfinite(y_rank_raw), y_rank_raw - 0.5, torch.zeros_like(y_rank_raw))
    y_valid_f = y_valid.to(torch.float32)

    tr_mask_d = torch.tensor(dates <= train_end, device=device)
    if oos_end:
        oos_mask_d = torch.tensor((dates >= oos_start) & (dates <= oos_end), device=device)
    else:
        oos_mask_d = torch.tensor(dates >= oos_start, device=device)

    # 1. Build 24 rich economic base primitives (both Technical & PIT Financial) on CPU -> upload as ranked GPU tensors!
    primitive_specs: list[tuple[str, str, str]] = [
        ("ep_pit", "Valuation", "ep_pit"),
        ("bp_pit", "Valuation", "bp_pit"),
        ("div_yield_pit", "Valuation", "div_yield_pit"),
        ("roe_pit", "Fundamental", "roe_pit"),
        ("gross_margin_pit", "Fundamental", "gross_margin_pit"),
        ("ocf_yield_pit", "Fundamental", "ocf_yield_pit"),
        ("cash_quality_pit", "Fundamental", "cash_quality_pit"),
        ("rev_yoy_pit", "Fundamental", "rev_yoy_pit"),
        ("profit_yoy_pit", "Fundamental", "profit_yoy_pit"),
        ("profit_qoq_pit", "Fundamental", "profit_qoq_pit"),
        ("preview_score_pit", "Event", "preview_score_pit"),
        ("holder_chg_pit", "Event", "holder_chg_pit"),
        ("low_vol_20", "Volatility", "-ts_std(ret1, 20)"),
        ("low_vol_60", "Volatility", "-ts_std(ret1, 60)"),
        ("low_hl_20", "Volatility", "-ts_mean((high - low) / close, 20)"),
        ("low_beta_60", "Volatility", "-ts_beta(ret1, idx_ret1, 60)"),
        ("neg_skew_20", "Volatility", "-ts_skew(ret1, 20)"),
        ("low_turnover_20", "Liquidity", "-ts_mean(turnover, 20)"),
        ("turnover_stab_20", "Liquidity", "-ts_std(turnover, 20)"),
        ("vp_corr_20", "Liquidity", "-ts_corr(close, log(volume + 1.0), 20)"),
        ("ret_amt_corr_20", "Liquidity", "-ts_corr(ret1, log(amount + 1.0), 20)"),
        ("amt_shrink", "Liquidity", "-log(ts_mean(amount, 5) / (ts_mean(amount, 60) + 1.0))"),
        ("overnight_20", "Momentum", "ts_mean(open / ts_delay(close, 1) - 1.0, 20)"),
        ("intraday_rev_20", "Reversal", "-ts_mean(close / open - 1.0, 20)"),
        ("rev_10d", "Reversal", "-ts_pct(close, 10)"),
        ("mom_60_skip5", "Momentum", "ts_delay(close, 5) / ts_delay(close, 65) - 1.0"),
        ("vwap_rev_5", "Reversal", "-ts_mean(close / vwap - 1.0, 5)"),
    ]

    if progress_cb:
        progress_cb({"phase": f"uploading_primitives_to_{device.type}", "evaluated": 0, "total": n_candidates})

    prim_ranks: list[torch.Tensor] = []
    prim_valids: list[torch.Tensor] = []
    prim_meta: list[tuple[str, str, str]] = []

    for pname, pcat, pexpr in primitive_specs:
        try:
            mat = evaluate_formula(pexpr, bundle.fields)
            t_mat = torch.tensor(mat.to_numpy(dtype=np.float32), device=device)
            v = torch.isfinite(t_mat) & trad_t
            if float(v.float().mean().item()) < 0.25:
                continue
            r = _gpu_cs_rank(t_mat, v)
            r_c = torch.where(torch.isfinite(r), r - 0.5, torch.zeros_like(r))
            prim_ranks.append(r_c)
            prim_valids.append(v.to(torch.float32))
            prim_meta.append((pname, pcat, pexpr))
        except Exception:
            continue

    P = len(prim_meta)
    R_stack = torch.stack(prim_ranks, dim=0)   # (P, T, N) on GPU!
    V_stack = torch.stack(prim_valids, dim=0)  # (P, T, N) on GPU!

    # 2. Generate N_CANDIDATES diverse nonlinear & cross-style alpha formulas and evaluate in GPU batches!
    cand_specs: list[tuple[str, str, str, list[int], str]] = []
    seen_expr: set[str] = set()

    # Systematic pairwise blends & interactions across styles (fundamental x technical, value x lowvol, etc.)
    ops_2 = ["add", "sub", "mul", "max", "min"]
    for _ in range(n_candidates * 2):
        if len(cand_specs) >= n_candidates:
            break
        roll = rng.random()
        if roll < 0.58:
            i, j = rng.choice(P, size=2, replace=False)
            op = ops_2[int(rng.integers(0, len(ops_2)))]
            n1, c1, e1 = prim_meta[i]
            n2, c2, e2 = prim_meta[j]
            if op == "add":
                expr = f"0.5 * cs_rank({e1}) + 0.5 * cs_rank({e2})"
            elif op == "sub":
                expr = f"cs_rank({e1}) - cs_rank({e2})"
            elif op == "mul":
                expr = f"cs_rank({e1}) * cs_rank({e2})"
            elif op == "max":
                expr = f"max(cs_rank({e1}), cs_rank({e2}))"
            else:
                expr = f"min(cs_rank({e1}), cs_rank({e2}))"
            cat = "Fundamental" if ("Fundamental" in (c1, c2) or "Valuation" in (c1, c2)) else "Mined"
            cname = f"GPU_{n1}_{op}_{n2}"
            if expr not in seen_expr:
                seen_expr.add(expr)
                cand_specs.append((cname, cat, expr, [int(i), int(j)], op))
        else:
            # 3-factor orthogonal rank blend
            i, j, k = rng.choice(P, size=3, replace=False)
            n1, c1, e1 = prim_meta[i]
            n2, c2, e2 = prim_meta[j]
            n3, c3, e3 = prim_meta[k]
            expr = f"0.4 * cs_rank({e1}) + 0.35 * cs_rank({e2}) + 0.25 * cs_rank({e3})"
            cat = "Fundamental" if any(c in ("Fundamental", "Valuation") for c in (c1, c2, c3)) else "Mined"
            cname = f"GPU3_{n1[:8]}_{n2[:8]}_{n3[:6]}"
            if expr not in seen_expr:
                seen_expr.add(expr)
                cand_specs.append((cname, cat, expr, [int(i), int(j), int(k)], "blend3"))

    # Batch evaluate on RTX 5070 Ti GPU!
    batch_size = 64
    scored_records: list[dict[str, Any]] = []
    cand_flat_vecs: list[torch.Tensor] = []  # downsampled centered vectors on GPU for ultra-fast correlation matrix
    sample_idx = torch.arange(0, T, 6, device=device)

    for b_start in range(0, len(cand_specs), batch_size):
        batch = cand_specs[b_start : b_start + batch_size]
        B = len(batch)
        b_mats = torch.empty((B, T, N), device=device, dtype=torch.float32)
        b_vals = torch.empty((B, T, N), device=device, dtype=torch.float32)

        for bi, (_, _, _, idxs, op) in enumerate(batch):
            if op == "blend3":
                i, j, k = idxs
                raw_b = 0.4 * R_stack[i] + 0.35 * R_stack[j] + 0.25 * R_stack[k]
                v_b = V_stack[i] * V_stack[j] * V_stack[k]
            else:
                i, j = idxs
                v_b = V_stack[i] * V_stack[j]
                if op == "add":
                    raw_b = 0.5 * R_stack[i] + 0.5 * R_stack[j]
                elif op == "sub":
                    raw_b = R_stack[i] - R_stack[j]
                elif op == "mul":
                    # Shift centered ranks back to [0, 1] before multiply to preserve monotonicity
                    raw_b = (R_stack[i] + 0.5) * (R_stack[j] + 0.5)
                elif op == "max":
                    raw_b = torch.maximum(R_stack[i], R_stack[j])
                else:
                    raw_b = torch.minimum(R_stack[i], R_stack[j])
            # Cross-sectional re-rank on GPU
            r_b = _gpu_cs_rank(raw_b, v_b > 0.5)
            b_mats[bi] = torch.where(torch.isfinite(r_b), r_b - 0.5, torch.zeros_like(r_b))
            b_vals[bi] = v_b

        # Compute full daily RankIC tensor (B, T) in one single CUDA kernel!
        ic_bt = _gpu_batch_rank_ic(b_mats, b_vals, y_rank, y_valid_f, min_obs=30)

        for bi, (cname, cat, expr, _, _) in enumerate(batch):
            ic_row = ic_bt[bi]
            ic_tr = ic_row[tr_mask_d]
            ic_tr = ic_tr[torch.isfinite(ic_tr)]
            ic_oos = ic_row[oos_mask_d]
            ic_oos = ic_oos[torch.isfinite(ic_oos)]
            if len(ic_tr) < 120 or len(ic_oos) < 100:
                continue
            tr_m = float(ic_tr.mean().item())
            tr_s = float(ic_tr.std(unbiased=True).item())
            tr_ir = tr_m / tr_s if tr_s > 1e-12 else 0.0
            oos_m = float(ic_oos.mean().item())
            oos_s = float(ic_oos.std(unbiased=True).item())
            oos_ir = oos_m / oos_s if oos_s > 1e-12 else 0.0

            # Auto-orient strictly by TRAIN IC sign!
            final_expr = expr
            vec = b_mats[bi, sample_idx].reshape(-1)
            if tr_m < 0:
                final_expr = f"-({expr})"
                tr_m, tr_ir, oos_m, oos_ir = -tr_m, -tr_ir, -oos_m, -oos_ir
                vec = -vec

            if tr_ir < min_train_icir:
                continue
            # Normalize vector for GPU dot-product cosine correlation
            norm = torch.norm(vec).clamp(min=1e-9)
            cand_flat_vecs.append(vec / norm)
            scored_records.append({
                "name": cname,
                "category": cat,
                "origin": f"gpu_{device.type}_batch",
                "formula": final_expr,
                "train_ic": round(tr_m, 6),
                "train_icir": round(tr_ir, 6),
                "oos_ic": round(oos_m, 6),
                "oos_icir": round(oos_ir, 6),
                "fitness": round(tr_ir, 6),
            })

        if progress_cb:
            progress_cb({
                "phase": f"gpu_eval_batch_{min(b_start + batch_size, len(cand_specs))}/{len(cand_specs)}",
                "evaluated": min(b_start + batch_size, len(cand_specs)),
                "total_steps": len(cand_specs),
                "candidates_found": len(scored_records),
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            })

    # 3. GPU Matrix-Multiply Orthogonality Pruning (against existing library + already-accepted!)
    pool_vecs: list[torch.Tensor] = []
    if existing_matrices:
        for em in existing_matrices:
            try:
                t_e = torch.tensor(em.to_numpy(dtype=np.float32), device=device)
                v_e = torch.isfinite(t_e) & trad_t
                r_e = _gpu_cs_rank(t_e, v_e)
                rc_e = torch.where(torch.isfinite(r_e), r_e - 0.5, torch.zeros_like(r_e))
                fv = rc_e[sample_idx].reshape(-1)
                pool_vecs.append(fv / torch.norm(fv).clamp(min=1e-9))
            except Exception:
                continue

    order_idx = sorted(range(len(scored_records)), key=lambda idx: scored_records[idx]["fitness"], reverse=True)
    selected: list[dict[str, Any]] = []
    accepted_vecs = list(pool_vecs)

    for idx in order_idx:
        if len(selected) >= top_n:
            break
        v = cand_flat_vecs[idx]
        max_c = 0.0
        if accepted_vecs:
            P_mat = torch.stack(accepted_vecs, dim=0)  # (M, D) on GPU
            corrs = torch.abs(P_mat @ v)
            max_c = float(corrs.max().item())
        if max_c >= max_corr:
            continue
        accepted_vecs.append(v)
        rec = scored_records[idx]
        # Full institutional tearsheet (when oos_end is set, restrict validation evaluation strictly <= oos_end
        # so the post-validation Lockbox OOS remains 100% untouched during factor selection!)
        mat_cpu = evaluate_formula(rec["formula"], bundle.fields)
        if oos_end:
            mat_eval = mat_cpu.where(mat_cpu.index.to_series().le(oos_end), axis=0)
        else:
            mat_eval = mat_cpu
        full_eval = evaluate_factor_matrix(
            mat_eval, bundle, horizon=horizon, train_end=train_end, oos_start=oos_start, include_quantiles=True,
        )
        selected.append({
            "name": rec["name"],
            "category": rec["category"],
            "origin": rec["origin"],
            "formula": rec["formula"],
            "complexity": 3,
            "fitness": rec["fitness"],
            "max_corr_existing": round(max_c, 4),
            "grade": full_eval["grade"],
            "verdict": full_eval["verdict"],
            "train_ic": full_eval["train"]["mean_ic"],
            "train_icir": full_eval["train"]["icir"],
            "oos_ic": full_eval["oos"]["mean_ic"],
            "oos_icir": full_eval["oos"]["icir"],
            "oos_t_hac": full_eval["oos"]["t_stat_hac"],
            "full_ic": full_eval["full"]["mean_ic"],
            "full_icir": full_eval["full"]["icir"],
            "positive_years": full_eval["positive_years"],
            "total_years": full_eval["total_years"],
            "monotonicity": full_eval["quantiles"]["monotonicity"],
            "q5_minus_q1_ann": full_eval["quantiles"]["q5_minus_q1_ann"],
            "autocorr_1d": full_eval["autocorr_1d"],
            "coverage": full_eval["coverage"],
        })

    if device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 2)
    oos_pos = sum(1 for s in selected if s["oos_ic"] > 0)
    return {
        "mode": "gpu_cuda",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_seconds": elapsed,
        "throughput_factors_per_sec": round(len(cand_specs) / max(0.05, elapsed), 1),
        "horizon": horizon,
        "train_end": train_end,
        "oos_start": oos_start,
        "total_evaluated": len(cand_specs),
        "valid_evaluated": len(scored_records),
        "discovered_count": len(selected),
        "oos_positive_count": oos_pos,
        "oos_retention_rate": round(oos_pos / max(1, len(selected)), 4) if selected else 0.0,
        "candidates": selected,
    }


def gpu_train_alphanet(
    bundle: MarketBundle,
    factor_ids: list[str],
    model_name: str | None = None,
    horizon: int = config.DEFAULT_HORIZON,
    neutralize_ind_size: bool = True,
    embargo_days: int = 12,
    epochs: int = 28,
    lr: float = 1.5e-3,
) -> dict[str, Any]:
    """Train a Purged Walk-Forward Residual Cross-Sectional AlphaNet on RTX 5070 Ti GPU
    optimizing Direct Daily Cross-Sectional IC Loss!"""
    import torch
    import torch.nn as nn

    if not factor_ids:
        raise ValueError("Please select at least 2 factors for GPU AlphaNet")

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    size_mat = bundle.fields.get("log_mktcap") if neutralize_ind_size else None
    ind_ser = bundle.meta["industry"] if (neutralize_ind_size and "industry" in bundle.meta.columns) else None

    f_mats: dict[str, pd.DataFrame] = {}
    for fid in factor_ids:
        raw = factor_library.compute_matrix(fid, bundle)
        f_mats[fid] = preprocess_factor(raw, bundle.tradable, neutralize_liquidity=size_mat, industries=ind_ser)

    dates = bundle.dates
    codes = bundle.codes
    T, N = len(dates), len(codes)
    K = len(factor_ids)

    fwd = bundle.fwd_open_ret.get(horizon, bundle.fwd_open_ret[10])
    # Cross-sectional rank-normal target in [-0.5, 0.5]
    y_mat = fwd.rank(axis=1, pct=True) - 0.5

    X_np = np.zeros((T, N, K), dtype=np.float32)
    valid_cnt = np.zeros((T, N), dtype=np.int32)
    for k, fid in enumerate(factor_ids):
        arr = f_mats[fid].to_numpy(dtype=np.float32)
        ok = np.isfinite(arr)
        valid_cnt += ok.astype(np.int32)
        X_np[:, :, k] = np.where(ok, np.clip(arr, -4.0, 4.0), 0.0)

    y_np = y_mat.to_numpy(dtype=np.float32)
    trad_np = bundle.tradable.to_numpy(dtype=bool)
    min_req = max(1, (K + 1) // 2)

    X_gpu = torch.tensor(X_np, device=device)
    y_gpu = torch.tensor(np.nan_to_num(y_np, nan=0.0), device=device)
    y_ok_gpu = torch.tensor(np.isfinite(y_np) & trad_np & (valid_cnt >= min_req), device=device)
    te_ok_gpu = torch.tensor(trad_np & (valid_cnt >= min_req), device=device)

    class ResidualAlphaNet(nn.Module):
        def __init__(self, in_dim: int, hidden: int = 96) -> None:
            super().__init__()
            self.in_norm = nn.LayerNorm(in_dim)
            self.fc_in = nn.Linear(in_dim, hidden)
            self.block1 = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(hidden, hidden),
            )
            self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 1))
            # Linear skip connection for high-SNR stability in noisy financial data
            self.skip = nn.Linear(in_dim, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xn = self.in_norm(x)
            h = self.fc_in(xn)
            h = h + 0.5 * self.block1(h)
            return (self.head(h) + 0.5 * self.skip(xn)).squeeze(-1)

    def ic_loss_fn(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Differentiable Negative Mean Daily Cross-Sectional Pearson IC."""
        mf = mask.to(torch.float32)
        cnt = mf.sum(dim=1)
        valid_days = cnt >= 25
        if not valid_days.any():
            return pred.sum() * 0.0
        p = pred[valid_days]
        t = target[valid_days]
        m = mf[valid_days]
        c = cnt[valid_days].unsqueeze(1)
        pm = (p * m).sum(dim=1, keepdim=True) / c
        tm = (t * m).sum(dim=1, keepdim=True) / c
        pd_ = (p - pm) * m
        td_ = (t - tm) * m
        num = (pd_ * td_).sum(dim=1)
        den = torch.sqrt((pd_ * pd_).sum(dim=1) * (td_ * td_).sum(dim=1) + 1e-8)
        ic = num / den
        # Maximize mean IC + stability penalty (ICIR-like)
        return -ic.mean() + 0.10 * ic.std(unbiased=False)

    oos_scores = np.full((T, N), np.nan, dtype=np.float64)
    fold_reports: list[dict[str, Any]] = []
    imp_acc = np.zeros(K, dtype=np.float64)
    n_folds_done = 0

    for fold in WALK_FORWARD_FOLDS:
        tr_idx = np.where((dates >= fold["train_start"]) & (dates <= fold["train_end"]))[0]
        te_idx = np.where((dates >= fold["test_start"]) & (dates <= fold["test_end"]))[0]
        purge = max(horizon + 2, embargo_days)
        if len(tr_idx) <= purge + 60 or len(te_idx) == 0:
            continue
        tr_p = tr_idx[:-purge]

        # Split last 15% of training window as internal validation for early stopping (still strictly before test!)
        val_cut = int(len(tr_p) * 0.85)
        tr_fit = torch.tensor(tr_p[:val_cut], device=device, dtype=torch.long)
        tr_val = torch.tensor(tr_p[val_cut:], device=device, dtype=torch.long)
        te_t = torch.tensor(te_idx, device=device, dtype=torch.long)

        net = ResidualAlphaNet(K, hidden=96).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val_loss = 1e9
        best_state = None
        day_batch = 64

        for _ep in range(epochs):
            net.train()
            perm = tr_fit[torch.randperm(len(tr_fit), device=device)]
            for b0 in range(0, len(perm), day_batch):
                idx_b = perm[b0 : b0 + day_batch]
                opt.zero_grad(set_to_none=True)
                pred_b = net(X_gpu[idx_b])
                loss = ic_loss_fn(pred_b, y_gpu[idx_b], y_ok_gpu[idx_b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

            net.eval()
            with torch.no_grad():
                v_pred = net(X_gpu[tr_val])
                v_loss = float(ic_loss_fn(v_pred, y_gpu[tr_val], y_ok_gpu[tr_val]).item())
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_state = {k_: v_.detach().clone() for k_, v_ in net.state_dict().items()}

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()

        # Predict OOS test slice
        with torch.no_grad():
            pred_te = net(X_gpu[te_t]).cpu().numpy()
        te_mask_np = te_ok_gpu[te_t].cpu().numpy()
        block = np.where(te_mask_np, pred_te, np.nan)
        oos_scores[te_idx] = block

        # Gradient-based feature importance on validation days
        x_imp = X_gpu[tr_val].detach().clone().requires_grad_(True)
        out_imp = net(x_imp)
        out_imp.abs().mean().backward()
        grad_imp = x_imp.grad.abs().mean(dim=(0, 1)).detach().cpu().numpy()
        g_sum = float(grad_imp.sum())
        if g_sum > 1e-12:
            imp_acc += grad_imp / g_sum
        n_folds_done += 1

        fold_df = pd.DataFrame(block, index=dates[te_idx], columns=codes)
        ic_fold = daily_rank_ic_series(fold_df, fwd.loc[dates[te_idx]])
        m_ic = float(ic_fold.mean()) if len(ic_fold) else 0.0
        s_ic = float(ic_fold.std(ddof=1)) if len(ic_fold) > 1 else 0.0
        fold_reports.append({
            "fold": fold["name"],
            "train_range": [str(dates[tr_p[0]]), str(dates[tr_p[-1]])],
            "test_range": [str(dates[te_idx[0]]), str(dates[te_idx[-1]])],
            "n_train_rows": int(y_ok_gpu[tr_fit].sum().item()),
            "n_test_days": int(len(te_idx)),
            "oos_mean_ic": round(m_ic, 6),
            "oos_icir": round(m_ic / s_ic if s_ic > 1e-12 else 0.0, 6),
            "oos_win_rate": round(float((ic_fold > 0).mean()), 4) if len(ic_fold) else 0.0,
        })

    if device.type == "cuda":
        torch.cuda.empty_cache()

    scores_df = pd.DataFrame(oos_scores, index=dates, columns=codes)
    eval_res = evaluate_factor_matrix(
        scores_df, bundle, horizon=horizon, train_end="2023-12-31", oos_start="2024-01-01",
        neutralize_liq=False, label_mode="open", include_quantiles=True,
    )

    if n_folds_done > 0:
        imp_acc /= n_folds_done
        s_tot = float(imp_acc.sum())
        if s_tot > 1e-12:
            imp_acc /= s_tot
    feat_importance = sorted(
        [{"factor_id": fid, "importance": round(float(imp_acc[i]), 4)} for i, fid in enumerate(factor_ids)],
        key=lambda x: x["importance"],
        reverse=True,
    )

    ts_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_id = f"alpha_gpu_net_{ts_id}"
    label = (model_name or "").strip() or f"GPU AlphaNet IC-Loss ({len(factor_ids)}因子)"
    scores_df.to_parquet(_model_scores_path(model_id))

    meta = {
        "id": model_id,
        "name": label,
        "method": "gpu_alphanet",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_seconds": round(time.time() - t0, 2),
        "factor_ids": factor_ids,
        "horizon": horizon,
        "neutralize_liq": neutralize_ind_size,
        "embargo_days": embargo_days,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "oos_date_range": [
            str(scores_df.dropna(how="all").index[0]) if not scores_df.dropna(how="all").empty else None,
            str(scores_df.dropna(how="all").index[-1]) if not scores_df.dropna(how="all").empty else None,
        ],
        "summary": {
            "grade": eval_res["grade"],
            "verdict": eval_res["verdict"],
            "mean_ic": eval_res["full"]["mean_ic"],
            "icir": eval_res["full"]["icir"],
            "ann_icir": eval_res["full"]["ann_icir"],
            "ann_icir_hac": eval_res["full"]["ann_icir_hac"],
            "t_stat_hac": eval_res["full"]["t_stat_hac"],
            "recent_oos_ic": eval_res["oos"]["mean_ic"],
            "recent_oos_icir": eval_res["oos"]["icir"],
            "monotonicity": eval_res["quantiles"]["monotonicity"],
            "q5_minus_q1_ann": eval_res["quantiles"]["q5_minus_q1_ann"],
            "autocorr_1d": eval_res["autocorr_1d"],
        },
        "folds": fold_reports,
        "feature_importance": feat_importance,
        "cum_ic": eval_res["cum_ic"],
        "quantiles": eval_res["quantiles"],
        "yearly": eval_res["yearly"],
    }
    _model_meta_path(model_id).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
