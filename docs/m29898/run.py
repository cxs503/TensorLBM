#!/usr/bin/env python3
"""m29898 one-command reproduction (entry point).

Runs the Zou/He pressure-driven channel validation end-to-end and rebuilds
the machine-recheckable evidence bundle:

  1. archived channel driver -> runs/m29898/evidence/results.json (real run artifact)
  2. build_evidence.py     -> case.json / benchmark.json / verdict.json /
                              impl_manifest.json / integration_callers.json / repro_cmd

Exit code 0 = PASS (dp_max < 15% and mass_err < 1%), 1 = FAIL.

Usage (from repo root):  python3 docs/m29898/run.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

if __package__:
    from .build_evidence import ENTRY, OUT, REPO
else:
    from build_evidence import ENTRY, OUT, REPO

HERE = Path(__file__).resolve().parent


def main() -> int:
    out = OUT / "evidence"
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(REPO / "src")
    if pythonpath:
        env["PYTHONPATH"] += os.pathsep + pythonpath
    # 1) real run
    rc = subprocess.call([
        sys.executable, str(REPO / ENTRY),
        "--nx", "60", "--ny", "12", "--tau", "0.8",
        "--steps", "6000", "--d_rho", "0.004",
        "--out", str(out),
    ], env=env)
    if rc != 0:
        print(f"FAIL: driver exited {rc}", file=sys.stderr)
        return 1
    # 2) evidence bundle (zero hand-copy: all numbers from results.json)
    rc = subprocess.call([sys.executable, str(HERE / "build_evidence.py")])
    return rc


if __name__ == "__main__":
    sys.exit(main())
