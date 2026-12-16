"""Independent local thermal Guo impulse ledger; distinct from boussinesq.py."""

import pytest
import torch

from tensorlbm.d2q9 import equilibrium
from tensorlbm.thermal import collide_bgk_force


@pytest.mark.parametrize("tau", [0.6, 1.0, 1.8])
def test_thermal_guo_fp64_impulse(tau):
    rho = torch.full((2, 3), 1.2, dtype=torch.float64)
    f = equilibrium(rho, torch.full_like(rho, 0.02), torch.full_like(rho, -0.01))
    F = torch.stack([torch.full_like(rho, 2e-4), torch.full_like(rho, -1e-4)])
    c = torch.tensor(
        [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]],
        dtype=f.dtype,
    )

    def momentum(p):
        return torch.einsum("ia,iyx->ayx", c, p)

    j0 = momentum(f)
    m0 = f.sum(0)
    for n in range(1, 201):
        f = collide_bgk_force(f, tau, F)
        if n == 1:
            assert (momentum(f) - j0 - F).abs().max().item() < 1e-14
    assert (momentum(f) - j0 - 200 * F).abs().max().item() < 1e-12
    assert (f.sum(0) - m0).abs().max().item() < 1e-12
