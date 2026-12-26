import pytest
import torch

from tensorlbm import les_bptt as les
from tensorlbm.d2q9 import macroscopic


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_les_equilibrium_and_grad(dtype):
    f = (
        torch.rand((2, 9, 4, 5), generator=torch.Generator().manual_seed(8), dtype=dtype) + 0.1
    ).requires_grad_()
    c = les.D2Q9_C.to(dtype)
    w = les.D2Q9_W.to(dtype)
    rho = f.sum(1, keepdim=True)
    vel = (f.unsqueeze(2) * c.view(1, 9, 2, 1, 1)).sum(1) / rho
    cu = (vel.unsqueeze(1) * c.view(1, 9, 2, 1, 1)).sum(2)
    expected = (
        w.view(1, 9, 1, 1)
        * rho
        * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * (vel * vel).sum(1, keepdim=True))
    )
    actual = les.equilibrium(*les.density_velocity(f))
    tol = 3e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    a = torch.autograd.grad(actual.square().sum(), f)[0]
    b = torch.autograd.grad(expected.square().sum(), f)[0]
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def test_density_policy():
    f = torch.zeros(1, 9, 2, 3, dtype=torch.float64)
    f[:, 1] = 1e-15
    _, vel = les.density_velocity(f)
    torch.testing.assert_close(vel[:, 0], torch.ones_like(vel[:, 0]))
    _, ux, _ = macroscopic(f)
    torch.testing.assert_close(ux, torch.full_like(ux, 1e-3))
