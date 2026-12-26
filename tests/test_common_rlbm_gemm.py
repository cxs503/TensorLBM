import pytest
import torch

from tensorlbm._collision_primitives import regularized_relax
from tensorlbm.gemm_collision import _matrices, regularized_relax_gemm


@pytest.mark.parametrize("lattice,q,d", [("D2Q9", 9, 2), ("D3Q19", 19, 3), ("D3Q27", 27, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rlbm(lattice, q, d, dtype):
    p, a = _matrices(lattice, "cpu", dtype)
    c, w = p[1:].T, a[:, 0]
    torch.manual_seed(9)
    eq = w.reshape(q, *([1] * d)).expand(q, *([4] * d))
    f = (eq * (1 + 0.02 * torch.rand_like(eq))).requires_grad_()
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    ref = regularized_relax(f, eq, c, w, tau)
    got = regularized_relax_gemm(f, eq, tau, lattice=lattice)
    tol = 2e-6 if dtype == torch.float32 else 2e-13
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
    probe = torch.randn_like(f)
    for x, y in zip(
        torch.autograd.grad((got * probe).sum(), (f, tau)),
        torch.autograd.grad((ref * probe).sum(), (f, tau)),
    ):
        torch.testing.assert_close(x, y, rtol=tol, atol=tol)
