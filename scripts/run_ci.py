"""Offline CI & Quant Rigor Gate for AlphaForge Quant.

Runs deterministic offline unit tests (zero-lookahead prefix invariance,
horizon-adjusted AnnICIR, open-auction limit checks, PIT T+1 alignment,
Purged Walk-Forward embargo isolation, and AST sandbox security) without
requiring external market downloads or a GPU.
"""
from __future__ import annotations

import subprocess
import sys


def main() -> int:
    cmd = [sys.executable, "-m", "pytest", "-v", "tests/test_quant_rigor_offline.py"]
    print(f"[CI] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print("[CI] FAILED")
        return proc.returncode
    print("[CI] ALL QUANT RIGOR GATES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
