"""AlphaForge Quant v4.0 — Production Engineering CLI.

Commands:
  python cli.py doctor                          # Audit data integrity, PIT coverage & GPU health
  python cli.py mine --candidates 400           # Run RTX GPU factor mining
  python cli.py auto-research --candidates 400  # Full autonomous mining -> 3-gate promote -> Champion/Challenger
  python cli.py train-ensemble                  # Train GPU AlphaNet + LightGBM + Ridge Triple Ensemble
  python cli.py backtest --model <id>           # Run T+1 Open vol-targeted backtest
  python cli.py paper-status                    # Show SQLite paper account positions & PnL
  python cli.py export-orders --fmt qmt         # Export broker-ready QMT/PTrade rebalance CSV
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from backend.core.auto_research import get_champion, run_autonomous_research_cycle
from backend.core.backtest_engine import BacktestConfig, run_portfolio_backtest
from backend.core.data_doctor import run_data_doctor
from backend.core.data_store import data_store
from backend.core.ensemble_engine import train_triple_ensemble
from backend.core.factor_zoo import factor_library
from backend.core.gpu_engine import get_gpu_status, gpu_mine_factors
from backend.core.ml_engine import list_models, load_model_scores
from backend.core.paper_engine import paper_engine
from backend.core.risk_guard import export_orders_csv


def main() -> int:
    ap = argparse.ArgumentParser(description="AlphaForge Quant Engineering CLI v4.0")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Run data integrity & GPU hardware diagnostics")

    p_mine = sub.add_parser("mine", help="Run RTX GPU batch factor mining")
    p_mine.add_argument("--candidates", type=int, default=360)
    p_mine.add_argument("--seed", type=int, default=42)

    p_auto = sub.add_parser("auto-research", help="Run full autonomous research & champion/challenger cycle")
    p_auto.add_argument("--candidates", type=int, default=360)
    p_auto.add_argument("--no-retrain", action="store_true")
    p_auto.add_argument("--auto-bind", action="store_true")

    sub.add_parser("train-ensemble", help="Train GPU AlphaNet + LightGBM + Ridge Triple Ensemble")

    p_bt = sub.add_parser("backtest", help="Run institutional T+1 Open backtest")
    p_bt.add_argument("--model", type=str, default="")
    p_bt.add_argument("--top-k", type=int, default=12)
    p_bt.add_argument("--vol-target", type=float, default=0.16)

    sub.add_parser("paper-status", help="Inspect SQLite paper account state")

    p_exp = sub.add_parser("export-orders", help="Export broker-ready rebalance orders CSV")
    p_exp.add_argument("--fmt", choices=["qmt", "standard"], default="qmt")
    p_exp.add_argument("--out", type=str, default="data/rebalance_orders.csv")

    args = ap.parse_args()
    bundle = data_store.get_bundle()

    if args.cmd == "doctor":
        out = {"gpu": get_gpu_status(), "data_doctor": run_data_doctor(bundle), "champion": get_champion()}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "mine":
        res = gpu_mine_factors(bundle, n_candidates=args.candidates, seed=args.seed)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "auto-research":
        res = run_autonomous_research_cycle(
            bundle=bundle,
            n_candidates=args.candidates,
            retrain_challenger=not args.no_retrain,
            auto_bind_champion=args.auto_bind,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "train-ensemble":
        factors = factor_library.evaluate_all_missing(bundle)
        ranked = sorted(
            [f for f in factors if isinstance(f.get("metrics"), dict) and isinstance(f["metrics"].get("train_icir"), (int, float))],
            key=lambda x: abs(x["metrics"]["train_icir"]),
            reverse=True,
        )
        pick = [f["id"] for f in ranked[:20]]
        meta = train_triple_ensemble(bundle, factor_ids=pick)
        print(json.dumps(meta["summary"], ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "backtest":
        mid = args.model or (get_champion() or {}).get("model_id") or (list_models()[0]["id"] if list_models() else "")
        if not mid:
            print("No trained model found.")
            return 1
        sc = load_model_scores(mid)
        bt = run_portfolio_backtest(
            bundle, sc,
            BacktestConfig(
                strategy_type="alpha_model", source_id=mid,
                top_k=args.top_k, vol_target=args.vol_target,
                max_single_weight=0.12, max_industry_weight=0.25,
                stop_loss_pct=0.14, rebalance_freq="biweekly",
                sell_rank_buffer=45, execution_price="next_open", index_gate=False,
            ),
        )
        print(json.dumps(bt["metrics"], ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "paper-status":
        st = paper_engine.mark_to_market(bundle)
        print(json.dumps({
            "equity": st["equity"], "cash": st["cash"], "total_return": st["total_return"],
            "positions_count": len(st["positions"]), "positions": st["positions"],
        }, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "export-orders":
        reb = paper_engine.auto_rebalance(bundle, dry_run=True)
        orders = reb["planned_sells"] + reb["planned_buys"]
        csv_text = export_orders_csv(orders, fmt=args.fmt)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(csv_text, encoding="utf-8-sig")
        print(f"Exported {len(orders)} orders -> {out_p.resolve()}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
