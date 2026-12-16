"""Independent direction-moment regression for the direct buoyancy injection API."""

import pytest
import torch

from tensorlbm.d2q9 import equilibrium
from tensorlbm.thermal import apply_buoyancy_force


def moments(f):
    q = f.double()
    return (
        q.sum(0),
        q[1] - q[3] + q[5] - q[6] - q[7] + q[8],
        q[2] - q[4] + q[5] + q[6] - q[7] - q[8],
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("gy", [-1.0, 0.0, 1.0])
def test_direct_buoyancy_impulse(dtype, gy):
    rho = torch.tensor([[0.8, 1.0, 1.2], [1.3, 1.1, 0.9]], dtype=dtype)
    T = torch.tensor([[0.1, 0.4, 0.8], [0.9, 0.2, 0.6]], dtype=dtype)
    z = torch.zeros_like(rho)
    f = equilibrium(rho, z, z)
    m0, x0, y0 = moments(f)
    expected = -m0 * 0.0002 * (T.double() - 0.5) * gy
    single_tol = 1e-7 if dtype == torch.float32 else 1e-14
    long_tol = 1e-5 if dtype == torch.float32 else 1e-12
    for step in range(200):
        old = f
        f = apply_buoyancy_force(f, T, 0.5, 0.0002, gy)
        assert f.dtype == dtype
        if gy == 0.0:
            assert torch.equal(old, f)
        if step == 0:
            assert (moments(f)[2] - y0 - expected).abs().max() < single_tol
    m, x, y = moments(f)
    assert (m - m0).abs().max() < long_tol
    assert (x - x0).abs().max() < long_tol
    assert (y - y0 - 200 * expected).abs().max() < long_tol
