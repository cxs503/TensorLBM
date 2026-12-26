import pytest
import torch

from tensorlbm.d2q9 import _c_on, _w_for, equilibrium, macroscopic
from tensorlbm.two_level_amr2d import collide_bgk


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("force", [(0.0, 0.0), (0.001, -0.002)])
def test_amr_shared_bgk(dtype, force):
    device = torch.device("cpu")
    c = _c_on(device)
    w = _w_for(dtype, device)
    gen = torch.Generator().manual_seed(19)
    f = torch.rand((9, 4, 7), generator=gen, dtype=dtype) + 0.1
    rho, ux, uy = macroscopic(f)
    tau = 0.8
    source = (
        3.0
        * w.view(9, 1, 1)
        * (c[:, 0, None, None].to(dtype) * force[0] + c[:, 1, None, None].to(dtype) * force[1])
    )
    expected = f - (f - equilibrium(rho, ux, uy)) / tau + source
    actual = collide_bgk(f, tau, force, c, w)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    tol = 3e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(actual.sum(0), rho, rtol=tol, atol=tol)
    for axis in range(2):
        delta = ((actual - f) * c[:, axis, None, None]).sum(0)
        torch.testing.assert_close(delta, torch.full_like(rho, force[axis]), rtol=tol, atol=tol)
