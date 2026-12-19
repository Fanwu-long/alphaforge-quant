"""Independent Automated Factor Mining Engine.

Supports two complementary alpha discovery algorithms:
1. Evolutionary Genetic Programming (GP) Symbolic Tree Discovery:
   Evolves novel Alpha DSL expression trees via tournament selection, subtree crossover,
   and mutation. Fitness is strictly computed ONLY on the Train split (with parsimony penalty
   and pairwise correlation pruning against existing library factors) — then independently
   verified on the held-out OOS split!
2. Systematic Multi-Family Template Sweep:
   Explores structured economic alpha templates (volume-price divergence, volatility-scaled
   momentum, valuation-momentum interactions, microstructure overnight/intraday spreads)
   across multiple lookback windows with strict Train/OOS separation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Callable

import numpy as np
import pandas as pd

from backend.core import config
from backend.core.data_store import MarketBundle
from backend.core.factor_dsl import evaluate_formula
from backend.core.factor_eval import evaluate_factor_matrix, fast_ic_score

# --- Symbolic Expression Tree for Genetic Programming ---

GP_TERMINALS = [
    "close", "open", "high", "low", "vwap", "ret1",
    "ep_lag1", "bp_lag1", "log(amount + 1.0)", "log(volume + 1.0)",
    "(close / open - 1.0)", "(high - low) / close", "(close / vwap - 1.0)",
]

GP_WINDOWS = [3, 5, 10, 15, 20, 30, 40, 60]
GP_UNARY_TS = ["ts_mean", "ts_std", "ts_zscore", "ts_rank", "ts_decay", "ts_delta"]
GP_UNARY_CS = ["cs_rank", "cs_zscore"]
GP_BINARY_MATH = ["+", "-", "*", "/"]
GP_BINARY_TS = ["ts_corr"]


@dataclass
class ExprNode:
    op: str
    children: list["ExprNode"]
    window: int | None = None

    def to_formula(self) -> str:
        if not self.children:
            return self.op
        if self.op in ("+", "-", "*", "/"):
            return f"({self.children[0].to_formula()} {self.op} {self.children[1].to_formula()})"
        if self.op == "neg":
            return f"(-{self.children[0].to_formula()})"
        if self.op in GP_UNARY_CS:
            return f"{self.op}({self.children[0].to_formula()})"
        if self.op in GP_UNARY_TS:
            return f"{self.op}({self.children[0].to_formula()}, {self.window})"
        if self.op in GP_BINARY_TS:
            return f"{self.op}({self.children[0].to_formula()}, {self.children[1].to_formula()}, {self.window})"
        return self.op

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def clone(self) -> "ExprNode":
        return ExprNode(self.op, [c.clone() for c in self.children], self.window)


def _random_tree(rng: random.Random, max_depth: int = 3, depth: int = 0) -> ExprNode:
    if depth >= max_depth or (depth >= 1 and rng.random() < 0.35):
        return ExprNode(rng.choice(GP_TERMINALS), [])

    roll = rng.random()
    if roll < 0.35:
        op = rng.choice(GP_UNARY_TS)
        return ExprNode(op, [_random_tree(rng, max_depth, depth + 1)], window=rng.choice(GP_WINDOWS))
    if roll < 0.55:
        op = rng.choice(GP_UNARY_CS)
        return ExprNode(op, [_random_tree(rng, max_depth, depth + 1)])
    if roll < 0.72:
        # Cross-sectional rank math blend (keeps scale safe!)
        op = rng.choice(["+", "-", "*"])
        left = ExprNode("cs_rank", [_random_tree(rng, max_depth, depth + 1)])
        right = ExprNode("cs_rank", [_random_tree(rng, max_depth, depth + 1)])
        return ExprNode(op, [left, right])
    if roll < 0.90:
        return ExprNode(
            "ts_corr",
            [_random_tree(rng, max_depth, depth + 1), _random_tree(rng, max_depth, depth + 1)],
            window=rng.choice([10, 15, 20, 30, 40]),
        )
    return ExprNode("neg", [_random_tree(rng, max_depth, depth + 1)])


def _collect_nodes(root: ExprNode) -> list[tuple[ExprNode | None, int, ExprNode]]:
    nodes: list[tuple[ExprNode | None, int, ExprNode]] = [(None, -1, root)]
    stack = [root]
    while stack:
        cur = stack.pop()
        for idx, ch in enumerate(cur.children):
            nodes.append((cur, idx, ch))
            stack.append(ch)
    return nodes


def _mutate(tree: ExprNode, rng: random.Random) -> ExprNode:
    t = tree.clone()
    nodes = _collect_nodes(t)
    parent, idx, target = rng.choice(nodes)
    # Sometimes tweak window only
    if target.window is not None and rng.random() < 0.5:
        target.window = rng.choice(GP_WINDOWS)
        return t
    new_sub = _random_tree(rng, max_depth=2)
    if parent is None:
        return new_sub
    parent.children[idx] = new_sub
    return t


def _crossover(a: ExprNode, b: ExprNode, rng: random.Random) -> ExprNode:
    ca = a.clone()
    cb = b.clone()
    na = _collect_nodes(ca)
    nb = _collect_nodes(cb)
    pa, ia, _ = rng.choice(na)
    _, _, sub_b = rng.choice(nb)
    if pa is None:
        return sub_b.clone()
    pa.children[ia] = sub_b.clone()
    return ca


# --- Systematic Alpha Template Families ---

def _generate_template_candidates() -> list[tuple[str, str, str]]:
    """Structured economic alpha templates (name, category, formula)."""
    cands: list[tuple[str, str, str]] = []
    # 1. Volume-Price divergence family
    for w in (5, 10, 20, 30, 40):
        cands.append((f"量价秩相关_{w}d", "Liquidity", f"-ts_corr(cs_rank(close), cs_rank(volume), {w})"))
        cands.append((f"收益换手背离_{w}d", "Liquidity", f"-ts_corr(ret1, log(amount + 1.0), {w})"))
        cands.append((f"高频振幅成交相关_{w}d", "Liquidity", f"-ts_corr((high - low) / close, log(amount + 1.0), {w})"))
    # 2. Microstructure: Overnight vs Intraday spread
    for w in (5, 10, 20, 40):
        cands.append((
            f"隔夜减日内差_{w}d",
            "Reversal",
            f"ts_mean((open / ts_delay(close, 1) - 1.0) - (close / open - 1.0), {w})",
        ))
        cands.append((
            f"尾盘VWAP反转_{w}d",
            "Reversal",
            f"-ts_decay(close / vwap - 1.0, {w})",
        ))
    # 3. Volatility-scaled & Risk-adjusted momentum/reversal
    for w in (10, 20, 40, 60):
        cands.append((
            f"低波加权反转_{w}d",
            "Volatility",
            f"cs_rank(-ts_pct(close, {w})) * cs_rank(-ts_std(ret1, {w}))",
        ))
        cands.append((
            f"下行振幅压缩_{w}d",
            "Volatility",
            f"-ts_std((high - low) / close, {w})",
        ))
        cands.append((
            f"上影线抛压反转_{w}d",
            "Reversal",
            f"-ts_mean((high - max(open, close)) / (high - low + 0.001), {w})",
        ))
    # 4. Valuation + Quality/LowVol/Liquidity interaction
    for w in (10, 20, 60):
        cands.append((
            f"价值低波复合_BP_{w}d",
            "Valuation",
            f"0.5 * cs_rank(bp_lag1) + 0.5 * cs_rank(-ts_std(ret1, {w}))",
        ))
        cands.append((
            f"价值量价复合_EP_{w}d",
            "Valuation",
            f"0.5 * cs_rank(ep_lag1) + 0.5 * cs_rank(-ts_corr(close, log(volume + 1.0), {w}))",
        ))
        cands.append((
            f"估值动量共振_BP_{w}d",
            "Valuation",
            f"cs_rank(bp_lag1) * cs_rank(-ts_pct(close, {w}))",
        ))
        cands.append((
            f"低波量能收缩_{w}d",
            "Liquidity",
            f"0.5 * cs_rank(-ts_std(ret1, {w})) + 0.5 * cs_rank(-log(ts_mean(amount, 5) / (ts_mean(amount, {w}) + 1.0)))",
        ))
    # 5. Relative strength & residual momentum
    for w in (10, 20, 40):
        cands.append((
            f"超额收益反转_{w}d",
            "Reversal",
            f"-ts_sum(ret1 - idx_ret1, {w})",
        ))
        cands.append((
            f"波动率比值压缩_{w}d",
            "Volatility",
            f"-ts_std(ret1, 5) / (ts_std(ret1, {w}) + 0.005)",
        ))
    return cands


def _max_abs_corr_against_pool(
    mat: pd.DataFrame,
    pool_vectors: list[np.ndarray],
    sample_step: int = 8,
) -> tuple[float, np.ndarray]:
    """Compute max |corr| against existing pool matrices using fast rank vector dot product."""
    sub = mat.iloc[::sample_step]
    r = sub.rank(axis=1, pct=True)
    r = r.sub(r.mean(axis=1), axis=0)
    vec = r.to_numpy(dtype=np.float64).ravel()
    max_c = 0.0
    for pv in pool_vectors:
        m = np.isfinite(vec) & np.isfinite(pv)
        if m.sum() < 200:
            continue
        a = vec[m]
        b = pv[m]
        den = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
        if den > 1e-12:
            c = abs(float(np.dot(a, b) / den))
            if c > max_c:
                max_c = c
    return max_c, vec


def run_factor_mining(
    bundle: MarketBundle,
    mode: str = "hybrid",  # 'gp' | 'template' | 'hybrid'
    population_size: int = 36,
    generations: int = 4,
    horizon: int = config.DEFAULT_HORIZON,
    train_end: str = config.DEFAULT_TRAIN_END,
    oos_start: str = config.DEFAULT_OOS_START,
    min_train_icir: float = 0.08,
    max_corr: float = 0.72,
    top_n: int = 12,
    seed: int = 42,
    existing_matrices: list[pd.DataFrame] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run independent factor discovery with strict Train/OOS separation & correlation pruning."""
    rng = random.Random(seed)
    fwd = bundle.fwd_open_ret.get(horizon, bundle.fwd_open_ret[10])

    # Precompute rank vectors of existing library factors for orthogonality filtering
    pool_vectors: list[np.ndarray] = []
    if existing_matrices:
        for em in existing_matrices:
            _, v = _max_abs_corr_against_pool(em, [], sample_step=8)
            pool_vectors.append(v)

    seen_formulas: set[str] = set()
    evaluated_records: list[dict[str, Any]] = []
    total_evaluated = 0

    def _eval_candidate(
        formula: str,
        name: str,
        category: str,
        origin: str,
        complexity: int,
    ) -> dict[str, Any] | None:
        nonlocal total_evaluated
        f_clean = formula.strip()
        if f_clean in seen_formulas:
            return None
        seen_formulas.add(f_clean)
        total_evaluated += 1
        try:
            mat = evaluate_formula(f_clean, bundle.fields)
            # Reject near-constant matrices
            if float(mat.std(axis=1).median()) <= 1e-10:
                return None
            sc = fast_ic_score(mat, bundle.tradable, fwd, train_end=train_end, oos_start=oos_start)
            if not sc.get("valid"):
                return None
            # Auto-orient sign strictly using TRAIN IC (never OOS!)
            oriented_formula = f_clean
            oriented_mat = mat
            sign = 1
            if sc["train_ic"] < 0:
                sign = -1
                oriented_formula = f"-({f_clean})" if not f_clean.startswith("-") else f_clean[1:].strip()
                oriented_mat = -mat
                sc = {
                    **sc,
                    "train_ic": -sc["train_ic"],
                    "train_icir": -sc["train_icir"],
                    "oos_ic": -sc["oos_ic"],
                    "oos_icir": -sc["oos_icir"],
                    "full_ic": -sc["full_ic"],
                    "full_icir": -sc["full_icir"],
                }
            # Fitness strictly uses Train ICIR + Train yearly consistency - complexity penalty
            fitness = sc["train_icir"] * (0.6 + 0.4 * sc["train_yr_consistency"]) - 0.004 * max(0, complexity - 4)
            return {
                "name": name,
                "category": category,
                "origin": origin,
                "formula": oriented_formula,
                "sign_flipped": sign < 0,
                "complexity": complexity,
                "fitness": round(fitness, 6),
                "metrics": sc,
                "_mat": oriented_mat,
            }
        except Exception:
            return None

    # Phase 1: Systematic Template Sweep
    if mode in ("template", "hybrid"):
        templates = _generate_template_candidates()
        for idx, (t_name, t_cat, t_formula) in enumerate(templates):
            rec = _eval_candidate(t_formula, t_name, t_cat, "template_sweep", complexity=3)
            if rec is not None:
                evaluated_records.append(rec)
            if progress_cb and (idx % 5 == 0 or idx == len(templates) - 1):
                progress_cb({
                    "phase": "template_sweep",
                    "step": idx + 1,
                    "total_steps": len(templates),
                    "evaluated": total_evaluated,
                    "candidates_found": len(evaluated_records),
                })

    # Phase 2: Evolutionary Genetic Programming
    if mode in ("gp", "hybrid"):
        pop_trees = [_random_tree(rng, max_depth=3) for _ in range(population_size)]
        pop_scored: list[tuple[ExprNode, dict[str, Any]]] = []

        for gen in range(generations):
            gen_new: list[tuple[ExprNode, dict[str, Any]]] = []
            for tree in pop_trees:
                f_str = tree.to_formula()
                rec = _eval_candidate(
                    f_str,
                    f"GP_Alpha_G{gen + 1}_{total_evaluated + 1}",
                    "Mined",
                    f"gp_gen_{gen + 1}",
                    complexity=tree.size(),
                )
                if rec is not None:
                    evaluated_records.append(rec)
                    gen_new.append((tree, rec))

            pop_scored.extend(gen_new)
            pop_scored.sort(key=lambda x: x[1]["fitness"], reverse=True)
            elites = pop_scored[: max(6, population_size // 3)]

            if progress_cb:
                best_tr = elites[0][1]["metrics"]["train_icir"] if elites else 0.0
                best_oos = elites[0][1]["metrics"]["oos_icir"] if elites else 0.0
                progress_cb({
                    "phase": f"gp_generation_{gen + 1}/{generations}",
                    "step": gen + 1,
                    "total_steps": generations,
                    "evaluated": total_evaluated,
                    "candidates_found": len(evaluated_records),
                    "best_train_icir": round(best_tr, 4),
                    "best_oos_icir": round(best_oos, 4),
                })

            if gen + 1 < generations and elites:
                next_trees: list[ExprNode] = []
                for _ in range(population_size):
                    roll = rng.random()
                    if roll < 0.50 and len(elites) >= 2:
                        p1 = rng.choice(elites)[0]
                        p2 = rng.choice(elites)[0]
                        next_trees.append(_crossover(p1, p2, rng))
                    elif roll < 0.85:
                        p1 = rng.choice(elites)[0]
                        next_trees.append(_mutate(p1, rng))
                    else:
                        next_trees.append(_random_tree(rng, max_depth=3))
                pop_trees = next_trees

    # Phase 3: Strict Train filtering + Correlation Pruning + Full OOS Tearsheet
    evaluated_records.sort(key=lambda r: r["fitness"], reverse=True)
    selected: list[dict[str, Any]] = []
    accepted_vectors = list(pool_vectors)

    for rec in evaluated_records:
        if len(selected) >= top_n:
            break
        if rec["metrics"]["train_icir"] < min_train_icir:
            continue
        max_c, vec = _max_abs_corr_against_pool(rec["_mat"], accepted_vectors, sample_step=8)
        if max_c >= max_corr:
            continue
        accepted_vectors.append(vec)
        # Full tearsheet for promoted candidate
        full_eval = evaluate_factor_matrix(
            rec["_mat"],
            bundle,
            horizon=horizon,
            train_end=train_end,
            oos_start=oos_start,
            include_quantiles=True,
        )
        selected.append({
            "name": rec["name"],
            "category": rec["category"],
            "origin": rec["origin"],
            "formula": rec["formula"],
            "complexity": rec["complexity"],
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

    # Also compute summary stats of train->oos retention (overfitting diagnostic!)
    oos_positive = sum(1 for s in selected if s["oos_ic"] > 0)
    return {
        "mode": mode,
        "horizon": horizon,
        "train_end": train_end,
        "oos_start": oos_start,
        "total_evaluated": total_evaluated,
        "valid_evaluated": len(evaluated_records),
        "discovered_count": len(selected),
        "oos_positive_count": oos_positive,
        "oos_retention_rate": round(oos_positive / max(1, len(selected)), 4) if selected else 0.0,
        "candidates": selected,
    }
