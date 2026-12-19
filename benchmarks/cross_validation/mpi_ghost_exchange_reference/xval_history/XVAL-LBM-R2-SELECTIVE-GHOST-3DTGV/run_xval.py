#!/usr/bin/env python3
"""Compatibility command for the case-owned selective ghost exchange runner."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RUNNER = ROOT / "benchmarks/cross_validation/mpi_ghost_exchange_reference/tools/r2"

if __name__ == "__main__":
    if {"-h", "--help"}.intersection(sys.argv[1:]):
        os.execv(sys.executable, [sys.executable, str(RUNNER / "run_xval.py"), *sys.argv[1:]])
    sys.path.insert(0, str(RUNNER))
    from run_xval import main

    raise SystemExit(main(default_out=HERE / "artifacts"))
