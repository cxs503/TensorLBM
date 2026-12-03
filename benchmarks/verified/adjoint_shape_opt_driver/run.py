#!/usr/bin/env python3
"""Entry / repro for the adjoint shape-optimisation driver (L3 integration).

Runs the flow-response adjoint inside a real lift-maximisation loop (the
integration caller) with the frozen-field surrogate as the negative control,
and writes the machine-checkable result to ``result.json`` in this directory
(git-tracked, so the maturity gate can re-verify the run artifact in the
ecosystem checkout).

Repro::

    python benchmarks/verified/adjoint_shape_opt_driver/run.py

The driver lives at ``benchmarks/adjoint_shape_opt_driver.py``; this wrapper
pins the output to the tracked ``result.json``.
"""

from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DRIVER = os.path.join(REPO, "benchmarks", "adjoint_shape_opt_driver.py")
OUT = os.path.join(HERE, "result.json")


def main() -> int:
    cmd = [sys.executable, DRIVER, "--n-steps", "1", "--out", OUT]
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=REPO)


if __name__ == "__main__":
    raise SystemExit(main())
