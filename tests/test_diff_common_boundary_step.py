import pytest
import torch

from tensorlbm.d2q9 import equilibrium
from tensorlbm.diff_boundary_grad import DiffChannel2D, collide, stream


@pytest.mark.parametrize("closure", ["bb_static", "bb_moving", "penalization"])
@pytest.mark.parametrize("periodic", [False, True])
def test_common_boundary_step(closure, periodic):
    solver = DiffChannel2D(12, 20, radius=2.0, periodic_x=periodic)
    geom = solver.geometry(9.3, 5.2, closure)
    f = solver.initial(0.03, 0.0).requires_grad_()
    uw = (0.01, 0.0)
    post, rho, _, _ = collide(f, solver.tau)
    if closure == "penalization":
        zero = torch.zeros_like(rho)
        post = post + geom.eta * (
            equilibrium(torch.full_like(rho, solver.penalization_rho), zero, zero) - post
        )
    post = post + 3.0 * solver._w9 * rho.unsqueeze(0) * (solver._cx9 * 0.0001)
    vals = post[solver._opp] + solver.wall_kick(rho, uw) * geom.move9
    expected = torch.where(geom.links9, vals, stream(post)) * geom.fluid
    if not periodic:
        expected = solver._inlet_outlet(expected, 0.03, 0.0)
    actual, emitted, actual_rho = solver.step(
        f, geom, u0=0.03, alpha=0.0, closure=closure, uw=uw, body_force=0.0001
    )
    for got, want in [(actual, expected), (emitted, post), (actual_rho, rho)]:
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    a = torch.autograd.grad(actual.square().sum(), f)[0]
    b = torch.autograd.grad(expected.square().sum(), f)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
