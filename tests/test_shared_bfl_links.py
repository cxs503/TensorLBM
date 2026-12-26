import pytest
import torch

from tensorlbm._boundary_primitives import bfl_stationary_links
from tensorlbm.sphere_drag_bfl import SphereBFLConfig, SphereBFLSolver


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_link_branches(dtype):
    q = torch.tensor([0.25, 0.5, 0.75, 0.25, 0.75], dtype=dtype, requires_grad=True)
    a = torch.full_like(q, 2)
    b = torch.full_like(q, 4)
    c = torch.full_like(q, 8)
    solid = torch.tensor([False, False, False, True, True])
    actual = bfl_stationary_links(q, a, b, c, solid)
    torch.testing.assert_close(actual, torch.tensor([3, 2, 4, 2, 2], dtype=dtype))
    assert torch.isfinite(torch.autograd.grad(actual.sum(), q)[0]).all()


def test_sphere_actual_links():
    solver = SphereBFLSolver(SphereBFLConfig(diameter=8, re=20, device="cpu"))
    solver.collide()
    fp = solver.f_post
    x, y, z, i = solver.bx, solver.by, solver.bz, solver.bdir
    x2, y2, z2 = x - solver.bcx.long(), y - solver.bcy.long(), z - solver.bcz.long()
    a, b, c = fp[x, y, z, i], fp[x2, y2, z2, i], fp[x, y, z, solver.bdir_opp]
    q = solver.bq
    solid = solver.solid[x2, y2, z2]
    expected = torch.where(
        (q < 0.5) & ~solid,
        2 * q * a + (1 - 2 * q) * b,
        torch.where(solid, a, a / (2 * q) + (2 * q - 1) / (2 * q) * c),
    )
    solver._bounce_back()
    actual = solver.f_new[x, y, z, solver.bdir_opp]
    torch.testing.assert_close(actual, expected)
    force = torch.stack([((a + expected) * v).sum() for v in (solver.bcx, solver.bcy, solver.bcz)])
    torch.testing.assert_close(solver._force, force)
