#!/usr/bin/env python3
"""Compatibility entry point for the published m31820 command."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "benchmarks/verified/cylinder/re100_dfg/recompute_m31820.py"), run_name="__main__")
