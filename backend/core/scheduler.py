"""Built-in Daily Post-Close Automation Scheduler + Webhook Notifier.

Runs a lightweight background cron loop (Mon-Fri at configured HH:MM, default 15:35 after
A-share close) that executes the full end-of-day quantitative trading pipeline:
  1. Incremental AKShare market/index sync
  2. Matrix bundle refresh
  3. Paper trading mark-to-market & auto-rebalance from the active Alpha Model
  4. Audit log persistence into SQLite + optional Webhook notification (Feishu/WeCom/DingTalk)
"""
from __future__ import annotations

from datetime import datetime
import json
import threading
import time
from typing import Any

import requests

from backend.core import config
from backend.core.data_store import data_store
from backend.core.paper_engine import paper_engine
from backend.core.risk_radar import scan_portfolio_risk_radar

SCHEDULER_CFG_PATH = config.DATA_DIR / "scheduler_config.json"

DEFAULT_SCHEDULER_CFG: dict[str, Any] = {
    "enabled": True,
    "run_time": "15:35",            # HH:MM Asia/Shanghai Mon-Fri
    "sync_data": True,
    "sync_max_stocks": 0,           # 0 = full-universe parallel sync of all stale stocks
    "auto_rebalance": True,
    "dry_run": False,
    "weekly_auto_mine": True,       # Saturday autonomous GPU factor mining & Challenger check
    "weekly_mine_day": 5,           # 5 = Saturday
    "webhook_url": "",
    "last_run_date": "",
    "last_mine_date": "",
    "last_status": "idle",
}


class DailyQuantScheduler:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._running_now = False
        self._ensure_cfg()

    def _ensure_cfg(self) -> None:
        if not SCHEDULER_CFG_PATH.is_file():
            SCHEDULER_CFG_PATH.write_text(json.dumps(DEFAULT_SCHEDULER_CFG, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_config(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_cfg()
            cfg = json.loads(SCHEDULER_CFG_PATH.read_text(encoding="utf-8"))
            return {**DEFAULT_SCHEDULER_CFG, **cfg, "running_now": self._running_now}

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cur = self.get_config()
            cur.pop("running_now", None)
            for k in ("enabled", "run_time", "sync_data", "sync_max_stocks", "auto_rebalance", "dry_run", "weekly_auto_mine", "webhook_url"):
                if k in patch and patch[k] is not None:
                    cur[k] = patch[k]
            SCHEDULER_CFG_PATH.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
            return {**cur, "running_now": self._running_now}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="AlphaForgeCron", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                cfg = self.get_config()
                now = datetime.now()
                # Mon=0 .. Fri=4 daily post-close; Sat=5 weekly autonomous GPU factor research
                if cfg.get("enabled") and now.weekday() < 5:
                    today = now.strftime("%Y-%m-%d")
                    hhmm = now.strftime("%H:%M")
                    target_hhmm = str(cfg.get("run_time", "15:35"))
                    if hhmm >= target_hhmm and cfg.get("last_run_date") != today and not self._running_now:
                        self.run_pipeline_now(trigger_type="CRON")
                elif cfg.get("enabled") and cfg.get("weekly_auto_mine") and now.weekday() == int(cfg.get("weekly_mine_day", 5)):
                    today = now.strftime("%Y-%m-%d")
                    if now.strftime("%H:%M") >= "10:00" and cfg.get("last_mine_date") != today and not self._running_now:
                        from backend.core.auto_research import run_autonomous_research_cycle
                        with self._lock:
                            self._running_now = True
                        try:
                            run_autonomous_research_cycle(data_store.get_bundle(), n_candidates=360, retrain_challenger=True)
                            cur = json.loads(SCHEDULER_CFG_PATH.read_text(encoding="utf-8"))
                            cur["last_mine_date"] = today
                            SCHEDULER_CFG_PATH.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
                        finally:
                            with self._lock:
                                self._running_now = False
            except Exception:
                pass
            self._stop.wait(25.0)

    def _send_webhook(self, url: str, summary: dict[str, Any]) -> str:
        if not url.strip():
            return "skipped"
        try:
            rr = summary.get("risk_radar") or {}
            rr_line = f"黑天鹅预警: RED={rr.get('red', 0)} / AMBER={rr.get('amber', 0)} / GREEN={rr.get('green', 0)}"
            text = (
                f"[AlphaForge 每日盘后定时任务]\n"
                f"时间: {summary.get('finished_at')}\n"
                f"状态: {summary.get('status')}\n"
                f"模拟盘权益: ¥{summary.get('equity', 0):,.2f} ({summary.get('total_return_pct', '0%')})\n"
                f"执行调仓笔数: {summary.get('orders_executed', 0)}\n"
                f"{rr_line}"
            )
            payload = {"msg_type": "text", "content": {"text": text}, "text": {"content": text}}
            r = requests.post(url.strip(), json=payload, timeout=8)
            return f"http_{r.status_code}"
        except Exception as exc:
            return f"err:{exc}"

    def run_pipeline_now(self, trigger_type: str = "MANUAL", override_sync: bool | None = None) -> dict[str, Any]:
        with self._lock:
            if self._running_now:
                return {"status": "already_running"}
            self._running_now = True

        started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cfg = self.get_config()
        summary: dict[str, Any] = {"trigger": trigger_type, "started_at": started_at, "steps": []}

        try:
            do_sync = cfg["sync_data"] if override_sync is None else override_sync
            if do_sync:
                sync_res = data_store.sync_incremental_akshare(max_stocks=int(cfg.get("sync_max_stocks", 30)))
                summary["steps"].append({"step": "sync_data", "result": sync_res})

            bundle = data_store.get_bundle()
            state = paper_engine.mark_to_market(bundle)
            summary["steps"].append({"step": "mark_to_market", "equity": state["equity"], "date": str(bundle.dates[-1])})

            orders_exec = 0
            if cfg.get("auto_rebalance") and state["account"].get("active_model_id"):
                reb = paper_engine.auto_rebalance(bundle, dry_run=bool(cfg.get("dry_run", False)))
                orders_exec = len(reb.get("executed", []))
                summary["steps"].append({
                    "step": "auto_rebalance",
                    "dry_run": reb["dry_run"],
                    "planned_sells": len(reb["planned_sells"]),
                    "planned_buys": len(reb["planned_buys"]),
                    "executed": orders_exec,
                    "errors": reb["errors"],
                })
                state = paper_engine.get_state(bundle)

            pos_codes = [p["code"] for p in state.get("positions", [])]
            if pos_codes:
                radar = scan_portfolio_risk_radar(bundle, pos_codes, fetch_live_news=(trigger_type == "CRON"))
                summary["risk_radar"] = radar["summary"]
                summary["steps"].append({"step": "risk_radar", **radar["summary"]})

            summary["status"] = "success"
            summary["equity"] = state["equity"]
            summary["total_return_pct"] = f"{state['total_return'] * 100:+.2f}%"
            summary["orders_executed"] = orders_exec
            summary["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if cfg.get("webhook_url"):
                summary["webhook"] = self._send_webhook(cfg["webhook_url"], summary)

            paper_engine.log_pipeline_run(started_at, trigger_type, "SUCCESS", summary)
            # Save last_run_date
            with self._lock:
                cur = json.loads(SCHEDULER_CFG_PATH.read_text(encoding="utf-8"))
                cur["last_run_date"] = datetime.now().strftime("%Y-%m-%d")
                cur["last_status"] = "success"
                SCHEDULER_CFG_PATH.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
            return summary
        except Exception as exc:
            summary["status"] = "failed"
            summary["error"] = str(exc)
            summary["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            paper_engine.log_pipeline_run(started_at, trigger_type, "FAILED", summary)
            return summary
        finally:
            with self._lock:
                self._running_now = False


daily_scheduler = DailyQuantScheduler()
