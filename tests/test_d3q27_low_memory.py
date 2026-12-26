import pytest
import torch

from tensorlbm.d3q27 import OPPOSITE, collide_bgk27, equilibrium27
from tensorlbm.d3q27_low_memory import (
    bb27_solid_scatter,
    collide27_inplace,
    correct_mass27_inplace,
    feq27_perq_into,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_low_memory_collision(dtype):
    rho = torch.ones((3, 4, 5), dtype=dtype)
    ux = torch.full_like(rho, 0.03)
    zero = torch.zeros_like(rho)
    f = torch.empty((27, *rho.shape), dtype=dtype)
    feq27_perq_into(f, rho, ux, zero, zero)
    tol = 2e-7 if dtype == torch.float32 else 1e-7
    torch.testing.assert_close(f, equilibrium27(rho, ux, zero, zero), rtol=tol, atol=tol)
    f = f + 0.001 * torch.rand(f.shape, dtype=dtype, generator=torch.Generator().manual_seed(42))
    expected = collide_bgk27(f, 0.8)
    ptr = f.data_ptr()
    assert collide27_inplace(f, 0.8).data_ptr() == ptr
    torch.testing.assert_close(f, expected, rtol=tol, atol=tol)


def test_sparse_solid_and_mass():
    f = torch.rand((27, 3, 4, 5), dtype=torch.float64)
    solid = torch.zeros((3, 4, 5), dtype=torch.bool)
    solid[1, 1, 1] = True
    expected = torch.where(solid, f[OPPOSITE], f)
    assert bb27_solid_scatter(f, solid) is f
    torch.testing.assert_close(f, expected, rtol=0, atol=0)
    target = float(f.sum()) * 1.01
    assert correct_mass27_inplace(f, target) is f
    torch.testing.assert_close(f.sum(), torch.tensor(target, dtype=f.dtype))
