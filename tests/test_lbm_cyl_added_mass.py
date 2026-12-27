"""Regression test: LBM-CYL-ADDED-MASS must include the Ladd moving-wall
correction in the momentum-exchange force.

Root cause (R1 FAIL, mission m35518): the benchmark's ``link_based_force``
computed only the stationary-wall momentum flux ``2 * c_i * f_i`` and omitted
the Ladd (1994) moving-wall correction
``-6 * w_i * rho * c_i * (c_i . u_w)`` that a body with a prescribed velocity
must carry.  The measured impulse was therefore biased high by ~39%
(C_a = 1.394 against the exact doublet value 1.0).

With the correction the impulse is the physical added-mass impulse and C_a
converges to 1 within the staircase-discretisation error of the half-way
bounce-back (~5% at R=16, well inside the 15% tolerance).

This test verifies:
  1. ``run_added_mass`` (the fixed benchmark driver) recovers C_a within 15%
     of the exact doublet value 1.0 for the R=16 / L=64 / tau=1.0 case.
  2. The measured x-impulse is negative (the fluid opposes the cylinder's
     +x motion), i.e. the moving-wall correction is present and has the
     correct sign.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "benchmarks" / "LBM-CYL-ADDED-MASS" / "run.py"
SPEC = importlib.util.spec_from_file_location("lbm_cyl_added_mass_driver", DRIVER)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)
run_added_mass = bench.run_added_mass


def test_added_mass_within_tolerance():
    """C_a must be within 15% of the exact doublet value 1.0 (R=16, L=64)."""
    r = run_added_mass(R=16, L_box=64, tau=1.0, steps=500, U_0=0.001, acc_steps=50)

    assert r["converged"], "simulation did not converge"
    assert r["C_a"] is not None and math.isfinite(r["C_a"]), "C_a must be finite"

    # 15% relative tolerance on C_a vs the exact doublet value 1.0
    assert abs(r["C_a"] - 1.0) < 0.15, (
        f"C_a = {r['C_a']:.4f}, rel_error = {r['rel_error']:.4f} "
        f"> 0.15 tolerance (exact doublet value 1.0)"
    )


def test_impulse_has_correct_sign():
    """The x-impulse must be negative: the fluid opposes the cylinder's +x motion.

    This is the signature of the Ladd moving-wall correction.  Without it the
    measured impulse is positive and C_a is inflated to ~1.39 (the m35518 bug).
    """
    r = run_added_mass(R=16, L_box=64, tau=1.0, steps=500, U_0=0.001, acc_steps=50)

    assert r["impulse_x"] < 0.0, (
        f"impulse_x = {r['impulse_x']:.6f} must be negative "
        "(fluid opposes the +x motion of the cylinder)"
    )
    # The magnitude must be close to the physical added-mass impulse
    # m_added * U0 = pi*R^2 * U0 (within the 15% tolerance band).
    expected = math.pi * 16**2 * 0.001
    assert abs(abs(r["impulse_x"]) - expected) < 0.15 * expected, (
        f"|impulse_x| = {abs(r['impulse_x']):.6f}, "
        f"expected ~{expected:.6f} (added-mass impulse)"
    )


if __name__ == "__main__":
    test_added_mass_within_tolerance()
    print("PASS test_added_mass_within_tolerance")
    test_impulse_has_correct_sign()
    print("PASS test_impulse_has_correct_sign")
    print("ALL TESTS PASSED")
