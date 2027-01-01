"""T13-verify: zero-shared independent recompute of the merged T13 numerical claims.

Runs the independent recompute driver (which calls the production kernels
directly with its own measurement/step logic) as a subprocess and asserts
every recomputed quantity stays within the suite's declared tolerances.
Container-CPU runnable (grid 16, single BGK step).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "tools" / "theme-siteadapt-0101-1952-00_independent_recompute.py"


def _run_recompute(out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(DRIVER), str(out)],
        capture_output=True,
        text=True,
        timeout=180,
        env={**__import__("os").environ, "PYTHONPATH": str(REPO / "src")},
    )


def test_independent_recompute_within_tolerances(tmp_path):
    out = tmp_path / "recompute.json"
    proc = _run_recompute(out)
    assert proc.returncode == 0, (
        f"recompute driver must exit 0, got {proc.returncode}\n"
        f"stdout={proc.stdout[-400:]}\nstderr={proc.stderr[-400:]}"
    )
    r = json.loads(out.read_text())
    assert r["all_ok"] is True

    gemm = r["gemm"]
    assert gemm["small_k_rel_inf"] <= gemm["tol"]
    assert gemm["portable_rel_inf"] <= gemm["tol"]

    inv = r["inverse"]
    assert inv["residual"] <= inv["tol"]

    mass = r["bgk_mass"]
    assert mass["finite"] is True
    assert mass["mass_rel_change"] <= mass["tol"]
