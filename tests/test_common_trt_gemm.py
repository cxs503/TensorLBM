import pytest
import torch

from tensorlbm._collision_primitives import trt_relax
from tensorlbm.gemm_collision import _opposite_matrix, trt_relax_gemm


@pytest.mark.parametrize("lattice,q,d", [("D2Q9", 9, 2), ("D3Q19", 19, 3), ("D3Q27", 27, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_trt(lattice, q, d, dtype):
    torch.manual_seed(2)
    f = torch.rand(q, *([4] * d), dtype=dtype, requires_grad=True)
    eq = torch.rand_like(f)
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    lam = torch.tensor(3 / 16, dtype=dtype, requires_grad=True)
    opp = _opposite_matrix(lattice, "cpu", dtype).argmax(1)
    ref = trt_relax(f, eq, opp, tau, lam)
    got = trt_relax_gemm(f, eq, tau, lam, lattice=lattice)
    tol = 2e-6 if dtype == torch.float32 else 2e-13
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
    probe = torch.randn_like(f)
    for a, b in zip(
        torch.autograd.grad((got * probe).sum(), (f, tau, lam)),
        torch.autograd.grad((ref * probe).sum(), (f, tau, lam)),
    ):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
