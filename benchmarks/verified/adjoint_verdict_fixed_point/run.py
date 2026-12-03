#!/usr/bin/env python3
"""Entry / repro for the fixed-point adjoint verdict benchmark (GAP-DIFFLBM-ADJOINT-VERDICT).

Runs the horizon-free fixed-point discrete adjoint against the converged
finite-difference reference and the frozen-field surrogate, and writes the
machine-checkable result to ``result.json`` in this directory (git-tracked, so
the maturity gate can re-verify the run artifact in the ecosystem checkout).

Repro::

    python benchmarks/verified/adjoint_verdict_fixed_point/run.py

The full benchmark lives at ``benchmarks/adjoint_verdict_fixed_point.py``; this
wrapper only pins the output location to the tracked ``result.json``.
"""

from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
BENCH = os.path.join(REPO, "benchmarks", "adjoint_verdict_fixed_point.py")
OUT = os.path.join(HERE, "result.json")


def main() -> int:
    cmd = [sys.executable, BENCH, "--mode", "quick", "--out", OUT]
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=REPO)


if __name__ == "__main__":
    raise SystemExit(main())
