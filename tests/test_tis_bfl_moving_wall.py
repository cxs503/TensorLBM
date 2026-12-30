"""Regression: interpolate moving-wall correction like the outgoing population."""
import pytest
import torch

from tensorlbm.bfl_d3q19 import bouzidi_bounce_back_d3q19, compute_q_cylinder_d3q19
from tensorlbm.d3q19 import C, equilibrium3d


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 2e-15), (torch.float32, 2e-7)])
def test_curved_comoving_wall_preserves_uniform_equilibrium(dtype, atol):
    shape = (1, 40, 40)
    rho = torch.ones(shape, dtype=dtype)
    ux, uy, uz = rho * 0.08, rho * 0.013, rho * 0.0
    f = equilibrium3d(rho, ux, uy, uz)
    mask, q = compute_q_cylinder_d3q19(40, 40, 1, 12.3, 20.1, 5., torch.device("cpu"))
    assert (mask & (q < 0.5)).any()
    assert (mask & (q > 0.5)).any()
    out, force = bouzidi_bounce_back_d3q19(
        f, f, mask, q, wall_velocity=(ux, uy, uz), wall_density=rho, return_force=True
    )
    torch.testing.assert_close(out, f, atol=atol, rtol=0)
    torch.testing.assert_close(out.sum(0), f.sum(0), atol=atol, rtol=0)
    # Closed curved body's uniform-pressure net force is zero.
    torch.testing.assert_close(torch.stack(force), torch.zeros(3, dtype=dtype), atol=atol*100, rtol=0)


@pytest.mark.parametrize("q_value", [0.25, 0.5, 0.75, 1.0])
def test_single_link_moving_wall_force_matches_population_exchange(q_value):
    shape = (1, 5, 5)
    rho = torch.ones(shape, dtype=torch.float64)
    ux, z = rho * 0.08, rho * 0
    f = equilibrium3d(rho, ux, z, z)
    mask = torch.zeros_like(f, dtype=torch.bool)
    q = torch.full_like(f, q_value)
    direction = 1
    mask[direction, 0, 2, 2] = True
    out, force = bouzidi_bounce_back_d3q19(
        f, f, mask, q, wall_velocity=(ux, z, z), wall_density=rho, return_force=True
    )
    torch.testing.assert_close(out, f, atol=2e-15, rtol=0)
    # Actual outgoing/incoming momentum ledger, not a reimplementation of BFL.
    from tensorlbm.d3q19 import OPPOSITE
    opposite = int(OPPOSITE[direction])
    expected = C[direction].to(f.dtype) * (f[direction,0,2,2] + out[opposite,0,2,2])
    torch.testing.assert_close(torch.stack(force), expected, atol=2e-15, rtol=0)
