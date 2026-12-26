import pytest
import torch

from tensorlbm.sc_d2q9_interface.sc_core import collide_bgk, collide_sc


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("forced", [False, True])
def test_sc_collision(dtype, forced):
    gen = torch.Generator().manual_seed(9)
    f = torch.rand((9, 5, 7), generator=gen, dtype=dtype) + 0.2
    c = torch.tensor(
        [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)], dtype=dtype
    )
    w = torch.tensor([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=dtype).view(9, 1, 1)
    rho = f.sum(0)
    ux = (f * c[:, 0, None, None]).sum(0) / rho.clamp_min(1e-12)
    uy = (f * c[:, 1, None, None]).sum(0) / rho.clamp_min(1e-12)
    tau = 0.9
    fx = torch.full_like(rho, 0.001)
    fy = torch.full_like(rho, -0.002)
    if forced:
        ux = ux + tau * fx / rho
        uy = uy + tau * fy / rho
    cu = c[:, 0, None, None] * ux + c[:, 1, None, None] * uy
    eq = w * rho.unsqueeze(0) * (1 + 3 * cu + 4.5 * cu**2 - 1.5 * (ux**2 + uy**2).unsqueeze(0))
    expected = f - (f - eq) / tau
    actual = collide_sc(f, fx, fy, tau) if forced else collide_bgk(f, tau)
    tol = 2e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    torch.testing.assert_close(actual.sum(0), rho, rtol=tol, atol=tol)
