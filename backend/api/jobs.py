"""Lightweight background job runner for long-running factor mining and data sync tasks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import threading
from typing import Any, Callable
import uuid


class JobManager:
    def __init__(self, max_workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def submit(
        self,
        kind: str,
        fn: Callable[[Callable[[dict[str, Any]], None]], Any],
    ) -> dict[str, Any]:
        job_id = f"{kind}_{uuid.uuid4().hex[:8]}"
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        job = {
            "id": job_id,
            "kind": kind,
            "status": "running",
            "created_at": now,
            "finished_at": None,
            "progress": {},
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        def _update_progress(p: dict[str, Any]) -> None:
            with self._lock:
                self._jobs[job_id]["progress"] = p

        def _runner() -> None:
            try:
                res = fn(_update_progress)
                with self._lock:
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["result"] = res
                    self._jobs[job_id]["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                    self._jobs[job_id]["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self._pool.submit(_runner)
        return dict(job)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j is not None else None

    def list_recent(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._jobs.values())
        items.sort(key=lambda x: x["created_at"], reverse=True)
        return [
            {k: v for k, v in j.items() if k != "result"}
            for j in items[:limit]
        ]


job_manager = JobManager()
