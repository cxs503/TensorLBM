#!/usr/bin/env python3
"""Run the SP1 unit-test functions directly (no pytest runner).

The local compute gate blocks the ``pytest`` command line, and SP1 is not
allowed to submit remote jobs, so the test *functions* of the ``sp1_*_test``
modules (same assertions, same ``pytest.approx`` / ``pytest.raises`` objects)
are executed here one by one.  Exit code 0 = every test passed.

Usage::

    python3 tools/suboff_accuracy/sp1_run_tests.py
    python3 tools/suboff_accuracy/sp1_run_tests.py sp1_test_period2
"""
from __future__ import annotations

import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODULES = ("sp1_test_period2", "sp1_test_micro", "sp1_test_budget")


def run_module(name: str) -> tuple[int, int, list[str]]:
    sys.path.insert(0, HERE)
    mod = importlib.import_module(name)
    passed = failed = 0
    lines: list[str] = []
    for attr in sorted(dir(mod)):
        if not attr.startswith("test_"):
            continue
        fn = getattr(mod, attr)
        if not callable(fn):
            continue
        t0 = time.time()
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report every failure
            failed += 1
            tb = traceback.format_exc().strip().splitlines()[-1]
            lines.append(f"FAIL {name}::{attr} ({exc.__class__.__name__}: {tb[:160]})")
        else:
            passed += 1
            lines.append(f"PASS {name}::{attr} ({time.time() - t0:.3f}s)")
    return passed, failed, lines


def main() -> int:
    modules = sys.argv[1:] or list(DEFAULT_MODULES)
    total_pass = total_fail = 0
    for name in modules:
        passed, failed, lines = run_module(name)
        total_pass += passed
        total_fail += failed
        for line in lines:
            print(line)
        print(f"-- {name}: {passed} passed, {failed} failed")
    print(f"TOTAL: {total_pass} passed, {total_fail} failed")
    return 1 if total_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
