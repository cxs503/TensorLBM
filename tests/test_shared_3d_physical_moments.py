import pytest
import torch

from tensorlbm import d3q19, d3q27


@pytest.mark.parametrize("lat,eq", [(d3q19, d3q19.equilibrium3d), (d3q27, d3q27.equilibrium27)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_physical_moments(lat, eq, dtype):
    gen = torch.Generator().manual_seed(751)
    rho = (1 + torch.rand((2, 3, 4), generator=gen, dtype=dtype)).requires_grad_()
    u = (0.05 * torch.randn((3, 2, 3, 4), generator=gen, dtype=dtype)).requires_grad_()
    f = eq(rho, *u.unbind())
    c = lat.C.to(dtype=dtype)
    mass = f.sum(0)
    momentum = torch.einsum("qi,qzyx->izyx", c, f)
    stress = torch.einsum("qi,qj,qzyx->ijzyx", c, c, f)
    expected_stress = rho * (
        u[:, None] * u[None, :] + torch.eye(3, dtype=dtype)[:, :, None, None, None] / 3
    )
    tol = 32 * torch.finfo(dtype).eps
    for actual, expected in [(mass, rho), (momentum, rho * u), (stress, expected_stress)]:
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    w = torch.randn(u.shape, generator=gen, dtype=dtype)
    actual_grad = torch.autograd.grad((momentum * w).sum(), (rho, u))
    expected_grad = ((u * w).sum(0), rho * w)
    for actual, expected in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
