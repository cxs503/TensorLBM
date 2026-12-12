#!/usr/bin/env python3
"""Compatibility command for the published IN39-N06 gas-layer report."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RENDERER = ROOT / "benchmarks/cross_validation/in39_n06_gas_layer/render_report.py"

if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, str(RENDERER), *sys.argv[1:]])
