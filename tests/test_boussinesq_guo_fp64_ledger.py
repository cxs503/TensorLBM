"""Regression for the FP64 Guo source quadrature (Academy #891)."""
import pytest
import torch

from tensorlbm.boussinesq import apply_guo_forcing
from tensorlbm.d2q9 import equilibrium


@pytest.mark.parametrize("tau", [0.6, 1.0, 1.8])
def test_guo_fp64_force_ledger(tau):
    rho = torch.full((2, 3), 1.2, dtype=torch.float64)
    f = equilibrium(rho, torch.full_like(rho, 0.02),
                    torch.full_like(rho, -0.01))
    force = torch.stack([torch.full_like(rho, 2e-4),
                         torch.full_like(rho, -1e-4)])
    # Independent D2Q9 moment extraction, not macroscopic() or the source formula.
    c = torch.tensor([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
                      [1, 1], [-1, 1], [-1, -1], [1, -1]],
                     dtype=f.dtype)

    def momentum(pop):
        return torch.einsum("ia,iyx->ayx", c, pop)

    j0 = momentum(f)
    m0 = f.sum(dim=0)
    first = apply_guo_forcing(f, force, tau)
    assert (momentum(first) - j0 - force).abs().max().item() < 1e-14
    for _ in range(200):
        f = apply_guo_forcing(f, force, tau)
    assert (momentum(f) - j0 - 200 * force).abs().max().item() < 1e-12
    assert (f.sum(dim=0) - m0).abs().max().item() < 1e-12
