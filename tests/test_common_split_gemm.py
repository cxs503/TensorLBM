import pytest
import torch

from tensorlbm.gemm_collision import _matrices, collide_bgk_gemm_split


@pytest.mark.parametrize("lattice,q,d", [("D2Q9", 9, 2), ("D3Q19", 19, 3), ("D3Q27", 27, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_split(lattice, q, d, dtype):
    p, a = _matrices(lattice, "cpu", dtype)
    torch.manual_seed(12)
    f = (
        (a[:, 0, None] * (1 + 0.02 * torch.rand(q, 4**d, dtype=dtype)))
        .reshape(q, *([4] * d))
        .requires_grad_()
    )
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    flat = f.reshape(q, -1)
    rho = flat.sum(0)
    c = p[1:].T
    u = (c.T @ flat) / rho.clamp_min(1e-12)
    cu = c @ u
    eq = a[:, 0, None] * rho * (1 + 3 * cu + 4.5 * cu.square() - 1.5 * u.square().sum(0))
    ref = (flat + (eq - flat) / tau).reshape_as(f)
    got = collide_bgk_gemm_split(f, tau, lattice=lattice)
    tol = 2e-6 if dtype == torch.float32 else 2e-13
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
    probe = torch.randn_like(f)
    for x, y in zip(
        torch.autograd.grad((got * probe).sum(), (f, tau)),
        torch.autograd.grad((ref * probe).sum(), (f, tau)),
    ):
        torch.testing.assert_close(x, y, rtol=tol, atol=tol)
