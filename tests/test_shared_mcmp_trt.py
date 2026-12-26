import pytest
import torch

from tensorlbm.d2q9 import equilibrium, macroscopic
from tensorlbm.multiphase import collide_sc_two_component_trt


@pytest.mark.parametrize("ratio", [2.0, 10.0])
@pytest.mark.parametrize("tau2", [1.0, 0.7])
def test_conservation(ratio, tau2):
    rho = torch.ones((4, 5), dtype=torch.float64)
    u = 0.03 * rho
    v = -0.02 * rho
    f = equilibrium(ratio * rho, u, v).requires_grad_()
    g = equilibrium(rho, -u, -v).requires_grad_()
    a, b = collide_sc_two_component_trt(f, g, 1.0, tau2)
    r1, x1, y1 = macroscopic(a)
    r2, x2, y2 = macroscopic(b)
    torch.testing.assert_close(r1, ratio * rho, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(r2, rho, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(r1 * x1 + r2 * x2, (ratio - 1) * u, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(r1 * y1 + r2 * y2, (ratio - 1) * v, rtol=1e-12, atol=1e-12)
    grads = torch.autograd.grad(a.square().sum() + b.square().sum(), (f, g))
    assert all(torch.isfinite(t).all() for t in grads)
