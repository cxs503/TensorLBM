#!/usr/bin/env python3
"""Compatibility command for the NACA0012 polar benchmark."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "benchmarks/pending/naca0012_aero_polar/analyze_naca0012_polar.py"

if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, str(TARGET), *sys.argv[1:]])
