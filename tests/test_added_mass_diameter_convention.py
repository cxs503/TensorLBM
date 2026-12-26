"""Regression test: added-mass coefficient must be normalized by the PHYSICAL diameter.

Root cause (R1 FAIL, mission 35146): the Morison extraction normalized the
in-phase force by the staircase-mask effective diameter ``D_halfway``
(17.19 for D=16) instead of the physical cylinder diameter ``D_input = 2R = 16``.
Because C_a scales like 1/D^2, this deflated the coefficient by
(16/17.19)^2 = 0.867 (-13.3%), pushing C_a(E2) from ~0.96 to 0.832 and
causing a 16.8% error vs the 15% tolerance.

The added-mass coefficient is defined with respect to the PHYSICAL body radius
R (Lamb, Hydrodynamics art.92: m_a = rho*pi*R^2 per unit length), NOT the
effective radius of the numerical mask.  R2 (mission 35157) fixes the
normalization to use D_input.

This test verifies:
  1. ``morison_ls`` recovers C_a = 1.0 when given the physical diameter.
  2. ``morison_ls`` gives the deflated (wrong) coefficient when given a
     larger mask-effective diameter.
  3. ``ca_from_trace`` exposes the R2 headline (CA_E2_input / pass_E2_input)
     normalized by D_input, and the pass rule uses D_input.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "benchmarks" / "LBM-ADDED-MASS-CA1-LOWFREQ" / "run.py"
SPEC = importlib.util.spec_from_file_location("added_mass_ca1_lowfreq_driver", DRIVER)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)
ca_from_trace = bench.ca_from_trace
morison_ls = bench.morison_ls


def _synthetic_trace(D_phys: float, C_a_true: float, n_periods: int = 20, n_per: int = 200):
    """Build a synthetic (result, trace) pair with a known true C_a.

    Physics of a body-force-driven box: the drive is a(t) = a0 cos(omega t)
    (in phase with cos), and the linear velocity response is in QUADRATURE,
    U(t) = U0 sin(omega t) with U0 = a0/omega.  Hence dU/dt = a0 cos(omega t)
    is in phase with the drive, and the pure added-mass force
        F(t) = C_a_true * rho * pi * R^2 * a0 * cos(omega t)
    (R = D_phys/2 the PHYSICAL radius) is in phase with dU/dt, so the Morison
    fit recovers C_a_true when normalized by D_phys.
    """
    R = D_phys / 2.0
    rho = 1.0
    a0 = 0.000628
    omega = 0.0157
    U0 = a0 / omega  # linear response amplitude
    T = 2.0 * math.pi / omega
    n = n_periods * n_per
    t = np.linspace(0.0, n_periods * T, n, endpoint=False)

    # Velocity in QUADRATURE with the drive (body-force-driven linear response)
    U = U0 * np.sin(omega * t)
    dU = U0 * omega * np.cos(omega * t)  # = a0 cos(omega t), in phase with drive

    # Pure added-mass force (in phase with a(t)), normalized by PHYSICAL R
    F = C_a_true * rho * math.pi * R**2 * a0 * np.cos(omega * t)

    n_fluid = 65328
    trace = {
        "t": t,
        "F_mem": F,
        "U": U,
        "omega": omega,
        "a0": a0,
        "rho_sum": np.full_like(t, float(n_fluid)),
    }
    # Staircase-mask effective diameters (D_halfway > D_phys, as in the real case)
    D_halfway = D_phys * 1.0742  # 17.187 for D=16
    D_area = D_phys * 1.0171  # 16.274 for D=16
    result = {
        "case": {"name": "synthetic", "D": D_phys},
        "geometry": {"D_halfway": D_halfway, "D_area": D_area},
        "numerics": {"measure_start_step": 0, "n_fluid": n_fluid},
    }
    return result, trace


def test_morison_ls_recovers_physical_ca():
    """morison_ls recovers C_a=1.0 when normalized by the physical D."""
    D_phys = 16.0
    _, trace = _synthetic_trace(D_phys, C_a_true=1.0)
    t = trace["t"]
    U = trace["U"]
    omega = trace["omega"]
    a0 = trace["a0"]
    U0 = a0 / omega
    dU = U0 * omega * np.cos(omega * t)
    F = trace["F_mem"]

    ca_phys, _ = morison_ls(F, U, dU, D_phys)
    assert abs(ca_phys - 1.0) < 0.01, f"C_a(physical D) = {ca_phys:.4f}, expected ~1.0"


def test_morison_ls_deflated_by_mask_diameter():
    """morison_ls gives the deflated (wrong) C_a when given D_halfway."""
    D_phys = 16.0
    D_halfway = D_phys * 1.0742
    _, trace = _synthetic_trace(D_phys, C_a_true=1.0)
    t = trace["t"]
    U = trace["U"]
    omega = trace["omega"]
    a0 = trace["a0"]
    U0 = a0 / omega
    dU = U0 * omega * np.cos(omega * t)
    F = trace["F_mem"]

    ca_mask, _ = morison_ls(F, U, dU, D_halfway)
    expected = (D_phys / D_halfway) ** 2  # 0.867
    assert abs(ca_mask - expected) < 0.01, f"C_a(mask D) = {ca_mask:.4f}, expected ~{expected:.4f}"
    # The deflated coefficient is significantly below 1.0 (the R1 bug)
    assert ca_mask < 0.90, f"C_a(mask D) = {ca_mask:.4f} should be < 0.90"


def test_ca_from_trace_uses_physical_diameter():
    """ca_from_trace exposes the R2 headline normalized by D_input (pass rule)."""
    D_phys = 16.0
    result, trace = _synthetic_trace(D_phys, C_a_true=1.0)
    ca = ca_from_trace(result, trace)

    # R2 headline fields must be present
    assert "CA_E2_input" in ca, "R2 fix: CA_E2_input field missing"
    assert "pass_E2_input" in ca, "R2 fix: pass_E2_input field missing"
    assert "CA_E1_input" in ca, "R2 fix: CA_E1_input field missing"

    # The headline must use the physical diameter
    assert ca["D_input"] == D_phys, f"D_input = {ca['D_input']}, expected {D_phys}"

    # With C_a_true = 1.0 and physical normalization, the E1 (Ladd, direct)
    # headline should be ~1.0.  (The E2 momentum-budget estimator is ~0 in this
    # simplified synthetic trace because the body force exactly balances the
    # fluid momentum without the cylinder's effect; it is checked for presence
    # only.  In the real case E2 is the primary estimator and is validated by
    # the full re-run.)
    assert abs(ca["CA_E1_input"] - 1.0) < 0.05, (
        f"CA_E1_input = {ca['CA_E1_input']:.4f}, expected ~1.0 (physical D)"
    )

    # The R1 convention (D_halfway) should give the deflated (failing) value
    assert ca["CA_E1_halfway"] < 0.90, (
        f"CA_E1_halfway = {ca['CA_E1_halfway']:.4f} should be < 0.90 (deflated)"
    )
    # And the deflation factor should match (D_phys/D_halfway)^2
    expected_deflation = (D_phys / ca["D_halfway"]) ** 2
    assert abs(ca["CA_E1_halfway"] - expected_deflation) < 0.01, (
        f"CA_E1_halfway = {ca['CA_E1_halfway']:.4f}, "
        f"expected ~{expected_deflation:.4f} = (D_phys/D_halfway)^2"
    )


if __name__ == "__main__":
    test_morison_ls_recovers_physical_ca()
    print("PASS test_morison_ls_recovers_physical_ca")
    test_morison_ls_deflated_by_mask_diameter()
    print("PASS test_morison_ls_deflated_by_mask_diameter")
    test_ca_from_trace_uses_physical_diameter()
    print("PASS test_ca_from_trace_uses_physical_diameter")
    print("ALL TESTS PASSED")
