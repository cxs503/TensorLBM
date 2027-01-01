#!/usr/bin/env python3
"""T13-verify exit-code driver (task theme-siteadapt-0101-1952-00).

Verifies the *process* exit-code contract of the merged T13 wheel smoke
suite (``benchmarks/theme-siteadapt-0101-1820-79_wheel_smoke.py``):

    clean wheel (all pass/skip)  -> exit 0
    any item fail                -> exit 1
    harness error (exception)    -> exit 2

The merged unit test only asserts the in-process ``overall`` status; the
exit-code contract (the actual CI gate interface) was not covered.  This
driver loads the suite module, optionally injects a failure or a harness
exception, and exits with ``main()``'s return value -- which is exactly
what ``raise SystemExit(main())`` turns into an OS exit code.  The
companion test runs this driver as a real subprocess and checks
``returncode``.

Usage:
    python3 tools/theme-siteadapt-0101-1952-00_exitcode_driver.py \
        --mode clean|fail|harness --out <tmp.json>
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUITE = REPO / "benchmarks" / "theme-siteadapt-0101-1820-79_wheel_smoke.py"


def _load_suite():
    spec = importlib.util.spec_from_file_location("t13_wheel_smoke", SUITE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("clean", "fail", "harness"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    ws = _load_suite()

    if args.mode == "fail":
        # Inject a single item failure (same seam the merged test uses).
        ws._linalg_inverse_item = lambda: ("fail", "injected-by-verify-driver")
    elif args.mode == "harness":
        # Inject a harness-level exception (outside any item).
        def _boom(**_kw):
            raise RuntimeError("injected-harness-error")

        ws.run_suite = _boom

    return ws.main(["--out", args.out, "--grid", "8", "--steps", "3"])


if __name__ == "__main__":
    raise SystemExit(main())
