"""Independent periodic Fourier symbol for the production D3Q27 SC stencil."""

import math

import pytest
import torch

from tensorlbm.multiphase3d_d3q27 import _sc_neighbor_weighted_sum_27, sc_two_component_force_27


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("mode", [(1, 0, 0), (1, 2, 1)])
def test_sc27_fp64_fourier_symbol_and_internal_force(n, mode):
    z, y, x = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float64) for _ in range(3)), indexing="ij"
    )
    k = [2 * math.pi * m / n for m in mode]
    theta = k[0] * x + k[1] * y + k[2] * z
    psi = 1 + 0.2 * theta.cos()
    # Product of three D1Q3 Fourier symbols; independent of production table/gather.
    ref = torch.stack(
        [
            0.2
            * theta.sin()
            * math.sin(k[a])
            / 3
            * math.prod((2 + math.cos(k[b])) / 3 for b in range(3) if b != a)
            for a in range(3)
        ]
    )
    actual = torch.stack(_sc_neighbor_weighted_sum_27(psi))
    assert (actual - ref).abs().max().item() < 1e-13
    rho2 = 0.8 + 0.1 * (theta + 0.7).cos()
    forces = sc_two_component_force_27(psi, rho2, G_12=-0.9)
    total = (torch.stack(forces[:3]) + torch.stack(forces[3:])).sum(dim=(1, 2, 3))
    assert total.abs().max().item() < 1e-11
