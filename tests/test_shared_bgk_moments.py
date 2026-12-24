import pytest
import torch

from tensorlbm.d2q9 import equilibrium, macroscopic
from tensorlbm.diff_boundary_grad import collide
from tensorlbm.solver import collide_bgk, collide_bgk_with_moments


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_bgk_forward_and_grad(dtype):
    gen = torch.Generator().manual_seed(42)
    f = (torch.rand((9, 5, 7), generator=gen, dtype=dtype) + 0.1).requires_grad_()
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    rho, ux, uy = macroscopic(f)
    expected = f - (f - equilibrium(rho, ux, uy)) / tau
    actual = collide(f, tau)
    for got, want in zip(actual, (expected, rho, ux, uy)):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    torch.testing.assert_close(collide_bgk(f, tau), expected, rtol=0, atol=0)
    weights = torch.rand(f.shape, generator=gen, dtype=dtype)
    ref_grad = torch.autograd.grad((expected * weights).sum(), (f, tau))
    new_grad = torch.autograd.grad((actual[0] * weights).sum(), (f, tau))
    for got, want in zip(new_grad, ref_grad):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_shared_bgk_field():
    f = torch.full((9, 3, 4), 0.1, dtype=torch.float64)
    field = torch.full((3, 4), 0.9, dtype=f.dtype)
    rho, ux, uy = macroscopic(f)
    expected = f - (f - equilibrium(rho, ux, uy)) / field.unsqueeze(0)
    torch.testing.assert_close(collide_bgk_with_moments(f, 0.8, field)[0], expected)
