"""Regression test for the LBM-FRAZIL-KD-PHI-SWEEP benchmark.

The benchmark (m35089) must exercise the **D2Q9 power-law LBM channel
solver** — not just evaluate the analytic Krieger-Dougherty closure.  This
test verifies the solver-chain claim: for a sweep of volume fractions ``phi``,
the LBM channel solver's flow field, when inverted through the power-law
channel flow-rate relation, implies an effective (relative) viscosity that
matches the Krieger-Dougherty (1959) reference within the predeclared 10 %
tolerance.

Before the fix (m35086) the benchmark only evaluated the closure
``relative_viscosity_krieger_dougherty`` against itself — a self-referential
pass with no LBM solve.  This test fails (ImportError / assertion) if the
solver-chain measurement (:func:`effective_viscosity_from_channel`) is absent
or if the LBM flow field does not imply the K-D viscosity.
"""

import torch

from tensorlbm.frazil_lbm import (
    effective_viscosity_from_channel,
    run_frazil_poiseuille,
)
from tensorlbm.frazil_rheology import (
    relative_viscosity_krieger_dougherty,
)

# Predeclared benchmark settings (must match benchmarks/LBM-FRAZIL-KD-PHI-SWEEP/run.py)
PHI_MAX = 0.60
INTRINSIC = 2.5
MU_WATER = 1.0
REL_TOL = 0.10  # benchmark tolerance (case.json)
PROFILE_TOL = 0.05  # solver profile L2 criterion (looser than the 2% unit test,
                     # since the benchmark uses a small H=16 channel)


def _run_phi(phi: float, H: int = 16, max_steps: int = 10_000) -> dict:
    """Run the LBM frazil channel solver for one volume fraction."""
    return run_frazil_poiseuille(
        phi,
        mu_water=MU_WATER,
        u_ref=0.03,
        H=H,
        nx=8,
        phi_max=PHI_MAX,
        wall_viscosity_target=0.05,
        max_steps=max_steps,
        tol=1e-4,
        avg_steps=50,
        init="parabolic",
    )


def test_lbm_flow_field_implies_krieger_dougherty_viscosity():
    """The LBM-measured mu_r must match the K-D reference within 10 %."""
    for phi in (0.05, 0.10, 0.20, 0.30):
        run = _run_phi(phi)
        # Solver validation: the LBM profile must be close to the exact
        # Ostwald-de Waele solution of the same lattice rheology.
        assert run["error"]["l2_relative"] < PROFILE_TOL, (
            f"phi={phi}: LBM profile L2 error {run['error']['l2_relative']:.4f} "
            f"exceeds {PROFILE_TOL}"
        )
        # Effective-viscosity measurement from the LBM flow field.
        meas = effective_viscosity_from_channel(run, mu_water=MU_WATER)
        mu_r_ref = relative_viscosity_krieger_dougherty(phi, PHI_MAX, INTRINSIC)
        rel_err = abs(meas["mu_r"] - mu_r_ref) / mu_r_ref
        assert rel_err < REL_TOL, (
            f"phi={phi}: LBM-measured mu_r={meas['mu_r']:.6f} vs K-D "
            f"mu_r={mu_r_ref:.6f}, rel_err={rel_err:.4f} exceeds {REL_TOL}"
        )
        # The measurement must be a genuine flow-field inversion: the
        # recovered K must be within a few percent of the fed K.
        assert meas["rel_error_mu_r"] < 0.05, (
            f"phi={phi}: recovered vs fed mu_r mismatch {meas['rel_error_mu_r']:.4f}"
        )


def test_einstein_dilute_limit_from_lbm_flow():
    """In the dilute regime the LBM-measured mu_r matches Einstein 1+2.5*phi."""
    for phi in (0.01, 0.02):
        run = _run_phi(phi)
        meas = effective_viscosity_from_channel(run, mu_water=MU_WATER)
        mu_r_ein = 1.0 + INTRINSIC * phi
        rel_err = abs(meas["mu_r"] - mu_r_ein) / mu_r_ein
        assert rel_err < REL_TOL, (
            f"phi={phi}: LBM-measured mu_r={meas['mu_r']:.6f} vs Einstein "
            f"mu_r={mu_r_ein:.6f}, rel_err={rel_err:.4f} exceeds {REL_TOL}"
        )


def test_extraction_rejects_nonpositive_flow_rate():
    """NEGATIVE: the flow-rate inversion must refuse a zero/negative Q."""
    import pytest
    from tensorlbm.frazil_rheology import FrazilRheologyError

    # A run dict with a zero profile (no flow) must raise.
    bad = {
        "profile": torch.zeros(16, dtype=torch.float64),
        "H": 16,
        "n": 0.9,
        "K": 0.05,
        "ax": 1e-5,
    }
    with pytest.raises(FrazilRheologyError):
        effective_viscosity_from_channel(bad, mu_water=MU_WATER)
