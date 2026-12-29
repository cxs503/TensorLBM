"""External-force moment contract for single-component D2Q9 Guo collision."""

import pytest
import torch
from tensorlbm.d2q9 import C, equilibrium
from tensorlbm.multiphase import collide_sc_single_component


@pytest.mark.parametrize("shape", [(6, 8), (17, 29)])
@pytest.mark.parametrize("tau", [0.6, 0.8, 1.2])
@pytest.mark.parametrize("g", [(2e-3, -3e-3), (-0.004, 0.001)])
def test_scmp_guo_fp64_moments(shape, tau, g):
    rng = torch.Generator().manual_seed(29)
    rho = 0.7 + 0.2 * torch.rand(shape, generator=rng, dtype=torch.float64)
    ux = 0.04 * (torch.rand(shape, generator=rng, dtype=torch.float64) - 0.5)
    uy = 0.04 * (torch.rand(shape, generator=rng, dtype=torch.float64) - 0.5)
    f = equilibrium(rho, ux, uy)
    out = collide_sc_single_component(f, G=0.0, tau=tau, gx=g[0], gy=g[1], forcing="guo")
    d = out - f
    c = C.double()
    F = rho * torch.tensor(g, dtype=rho.dtype)[:, None, None]
    u = torch.stack((ux, uy))
    torch.testing.assert_close(d.sum(0), torch.zeros_like(rho), atol=1e-14, rtol=0)
    torch.testing.assert_close(torch.einsum("qa,qyx->ayx", c, d), F, atol=1e-14, rtol=0)
    expected = (
        u[:, None] * F[None, :]
        + F[:, None] * u[None, :]
        + (1 - 1 / (4 * tau)) * F[:, None] * F[None, :] / rho
    )
    torch.testing.assert_close(
        torch.einsum("qa,qb,qyx->abyx", c, c, d), expected, atol=1e-14, rtol=0
    )
