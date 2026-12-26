import pytest
import torch

from tensorlbm.d2q9 import equilibrium, macroscopic


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_d2q9(dtype):
    f = (
        torch.rand((2, 3, 9, 4, 5), generator=torch.Generator().manual_seed(3), dtype=dtype) + 0.1
    ).requires_grad_()
    rho, ux, uy = macroscopic(f)
    actual = equilibrium(rho, ux, uy)
    expected = torch.stack(
        [torch.stack([equilibrium(*macroscopic(f[i, j])) for j in range(3)]) for i in range(2)]
    )
    assert actual.shape == f.shape
    tol = 2e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    weights = torch.arange(f.numel(), dtype=dtype).reshape(f.shape) / f.numel()
    a = torch.autograd.grad((actual * weights).sum(), f)[0]
    b = torch.autograd.grad((expected * weights).sum(), f)[0]
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def test_invalid_population_axis():
    with pytest.raises(ValueError):
        macroscopic(torch.ones(2, 8, 4, 5))
