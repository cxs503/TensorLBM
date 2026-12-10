#!/usr/bin/env python3
"""Retain the P49-N01 command used by the published wave-tank report."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    runner = Path(__file__).resolve().parents[1] / "development/audit/m5391/p49n01_wave_tank.py"
    run_path(str(runner), run_name="__main__")
