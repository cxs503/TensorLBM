"""Regression test: LBM-MCMP-2LAYER-POISEUILLE (free-energy binary model, M=5).

Pins the round-2 fix (m31766) for the ``LBM-MCMP-2LAYER-POISEUILLE`` benchmark:
the round-1 arm (m31687) scored the Shan-Chen two-component (SC-MCMP)
pseudopotential model and FAILED the spurious-current gate (S/u_max = 0.08 vs
the 0.005 band) -- the residual is a *bulk* vertical motion intrinsic to the
pseudopotential class.  This test scores the **free-energy binary model**
(``FreeEnergyClosedChannel``, the R4/R5 migration target) with a
*composition-dependent* relaxation time ``tau_f(phi)`` so the two layers carry
the M=5 viscosity contrast (``tau_f_bottom = 0.8``, ``tau_f_top = 2.0``).

The free-energy model has a *consistent* pressure tensor, so the flat interface
is in mechanical equilibrium: the spurious current settles below the 0.005 gate
and the two-layer velocity profile matches the Huang-Krafcyk-Luo analytic
solution within 5% L2.

The test runs the benchmark case for a short time (6000 steps, ~15 s) and
asserts the three gates that the round-1 SC-MCMP arm failed:

1. **velocity profile** -- L2 error vs the analytic two-layer solution < 5%;
2. **interface position** -- the phi=0 crossing stays within 5% of H/2;
3. **spurious current** -- max|u_y| / max|u_x| < 0.005 (the SC-MCMP arm
   plateaued at 0.08, 16x the gate).

These are the *scored* benchmark gates (``benchmarks/LBM-MCMP-2LAYER-POISEUILLE/
case.json``); the full 30000-step run (``run.py``) writes the verdict record.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "benchmarks" / "LBM-MCMP-2LAYER-POISEUILLE" / "run.py"


def test_mcmp_2layer_poiseuille_gates(tmp_path):
    """Exercise the public CLI without importing a shared run module."""
    output = tmp_path / "mcmp_2layer_poiseuille.json"
    pythonpath = [str(REPO / "src")]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])
    subprocess.run(
        [sys.executable, str(RUNNER), "--steps", "6000", "--out", str(output)],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(pythonpath)},
        check=True,
    )
    rec = json.loads(output.read_text())
    assert rec["run"]["finite"], "simulation diverged (non-finite)"
    assert rec["verdict"] == "PASS", f"verdict={rec['verdict']}"

    # velocity profile L2 < 5% (round-1 SC-MCMP arm: 7.4%)
    assert rec["comparison"]["l2_pass"], f"L2={rec['comparison']['l2_err']:.4f} > 0.05"

    # interface at H/2 within 5% (round-1 SC-MCMP arm: 0.29% -- this gate held)
    assert rec["comparison"]["interface_pass"], (
        f"interface_err={rec['comparison']['interface_err']:.4f} > 0.05"
    )

    # spurious ratio < 0.005 (round-1 SC-MCMP arm: 0.08, 16x the gate)
    assert rec["comparison"]["spurious_pass"], (
        f"spurious_ratio={rec['comparison']['spurious_ratio']:.4e} > 0.005"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
