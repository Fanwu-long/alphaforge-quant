"""Production rotating logger with in-memory ring buffer for live UI diagnostics."""
from __future__ import annotations

from collections import deque
from datetime import datetime
import logging
from logging.handlers import RotatingFileHandler
import threading
from typing import Any

from backend.core import config

LOGS_DIR = config.PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOGS_DIR / "alphaforge.log"

_ring_lock = threading.Lock()
_ring_buffer: deque[dict[str, Any]] = deque(maxlen=400)


class RingBufferHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        entry = {
            "ts": datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S"),
            "level": record.levelname,
            "module": record.name,
            "msg": self.format(record),
        }
        with _ring_lock:
            _ring_buffer.append(entry)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("alphaforge")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = RotatingFileHandler(LOG_FILE, maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    rb = RingBufferHandler()
    rb.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(rb)
    return logger


def get_recent_logs(limit: int = 120, level: str = "") -> list[dict[str, Any]]:
    with _ring_lock:
        items = list(_ring_buffer)
    if level and level.upper() != "ALL":
        lv = level.upper()
        items = [x for x in items if x["level"] == lv]
    return items[-limit:][::-1]


log = setup_logging()
