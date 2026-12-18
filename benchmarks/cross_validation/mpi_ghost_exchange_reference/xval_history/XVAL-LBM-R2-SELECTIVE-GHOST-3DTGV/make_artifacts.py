#!/usr/bin/env python3
"""Compatibility command for the case-owned selective ghost exchange reporter."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = (
    ROOT / "benchmarks/cross_validation/mpi_ghost_exchange_reference/tools/r2/make_artifacts.py"
)

if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, str(TARGET), *sys.argv[1:]])
