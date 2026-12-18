#!/usr/bin/env python3
"""Compatibility entry point for the machine-asserted XVAL gate."""

import sys
from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    runner = root / "benchmarks/cross_validation/xval_machine_assertion_gate/run_xval.py"
    sys.argv[1:1] = ["--out", str(Path(__file__).resolve().parent / "artifacts")]
    run_path(str(runner), run_name="__main__")
