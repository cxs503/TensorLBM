#!/usr/bin/env python
"""Compatibility command for the published compressible-flow report."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    runner = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/cross_validation/p127w2_n04_compressible_boom/run.py"
    )
    os.execv(sys.executable, [sys.executable, str(runner), *sys.argv[1:]])
