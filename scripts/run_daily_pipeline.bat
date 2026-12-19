@echo off
REM AlphaForge Quant v3.0 - Windows Task Scheduler Daily Post-Close Runner (15:35 Mon-Fri)
cd /d C:\Users\Lenovo\.gemini\antigravity\scratch\alphaforge-quant
.\.venv\Scripts\python.exe -c "from backend.core.scheduler import daily_scheduler; print(daily_scheduler.run_pipeline_now(trigger_type='WIN_TASK'))" >> data\daily_cron.log 2>&1
