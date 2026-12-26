import pytest
import torch

from tensorlbm.gemm_collision import collide_bgk_gemm


@pytest.mark.parametrize("lattice,d,q", [("D2Q9", 2, 9), ("D3Q19", 3, 19), ("D3Q27", 3, 27)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gemm(lattice, d, q, dtype):
    if lattice == "D2Q9":
        from tensorlbm.d2q9 import C

        w = torch.tensor(
            [4 / 9 if n == 0 else 1 / 9 if n == 1 else 1 / 36 for n in C.square().sum(1).tolist()],
            dtype=dtype,
        )
    elif lattice == "D3Q19":
        from tensorlbm.d3q19 import W_EXACT64 as w
        from tensorlbm.d3q19 import C
    else:
        from tensorlbm.d3q27 import W_EXACT64 as w
        from tensorlbm.d3q27 import C
    torch.manual_seed(7)
    f = (
        w.to(dtype).reshape(q, *([1] * d)) * (1 + 0.02 * torch.rand((q, *([4] * d)), dtype=dtype))
    ).requires_grad_()
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    c = C.to(dtype)
    rho = f.sum(0)
    u = torch.einsum("qd,q...->d...", c, f) / rho
    cu = torch.einsum("qd,d...->q...", c, u)
    eq = (
        w.to(dtype).reshape(q, *([1] * d))
        * rho
        * (1 + 3 * cu + 4.5 * cu**2 - 1.5 * u.square().sum(0))
    )
    ref = f - (f - eq) / tau
    got = collide_bgk_gemm(f, tau, lattice=lattice)
    tol = 2e-6 if dtype == torch.float32 else 2e-13
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
    probe = torch.randn_like(f)
    for a, b in zip(
        torch.autograd.grad((got * probe).sum(), (f, tau)),
        torch.autograd.grad((ref * probe).sum(), (f, tau)),
    ):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
