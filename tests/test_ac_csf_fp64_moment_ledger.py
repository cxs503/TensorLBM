"""Uniform periodic AC-CSF limit: pressure moment and forced momentum ledger."""

import pytest
import torch

from tensorlbm.d3q19 import C
from tensorlbm.phasefield.ac_csf_force_chain import ac_csf_step


@pytest.mark.parametrize("tau", [0.6, 0.8, 1.2])
@pytest.mark.parametrize("rho", [0.1, 1.0])
def test_ac_csf_fp64_uniform_moment_ledger(tau, rho):
    # Independent rational D3Q19 initialization (not the production equilibrium).
    c = C.to(dtype=torch.float64)
    w = torch.tensor([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12, dtype=torch.float64)
    j0 = torch.tensor([0.01, -0.005, 0.003], dtype=torch.float64)
    gravity = (1e-4, -2e-5, 3e-5)
    force = rho * torch.tensor(gravity, dtype=torch.float64)
    cu = c @ j0
    f = (w * (0.2 + 3 * cu + 4.5 * cu**2 - 1.5 * (j0 @ j0))).reshape(19, 1, 1, 1)
    f = f.expand(19, 2, 2, 2).clone()
    phi = torch.full((2, 2, 2), -1.0 if rho == 0.1 else 1.0, dtype=torch.float64)
    nu = (tau - 0.5) / 3
    for step in range(1, 101):
        f, phi, diag = ac_csf_step(
            f,
            phi,
            rho_h=1.0,
            rho_l=0.1,
            nu_h=nu,
            nu_l=nu,
            gravity=gravity,
            beta=0.001,
            kappa=0.01,
            mobility=0.005,
            advance_phase_field=True,
        )
        assert torch.isfinite(f).all()
        assert (f.sum(0) - 0.2).abs().max() < 1e-12
        j = torch.einsum("qa,qzyx->azyx", c, f)
        assert (j - (j0 + step * force).reshape(3, 1, 1, 1)).abs().max() < 1e-12
        assert (diag["u"] - (j0 + (step - 0.5) * force).reshape(3, 1, 1, 1)).abs().max() < 1e-12
        assert (phi - (-1.0 if rho == 0.1 else 1.0)).abs().max() < 1e-12
