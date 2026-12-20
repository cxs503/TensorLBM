#!/usr/bin/env python3
"""Run the existing M=5 benchmark with the opt-in co-moving-x patch."""

from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)

from co_moving_patch import install_patch  # noqa: E402

_RUN_PATH = os.path.join(REPO, "benchmarks", "LBM-MCMP-POISEUILLE-M5", "run.py")
_SPEC = importlib.util.spec_from_file_location("hard_step5_benchmark_run", _RUN_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_RUN_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _RUN_MODULE
_SPEC.loader.exec_module(_RUN_MODULE)

install_patch()

if __name__ == "__main__":
    raise SystemExit(_RUN_MODULE.main())
