import pytest
import torch

from tensorlbm.gemm_collision import _matrices, collide_bgk_gemm, collide_bgk_gemm_fused


@pytest.mark.parametrize("lattice,q,d", [("D2Q9", 9, 2), ("D3Q19", 19, 3), ("D3Q27", 27, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fused(lattice, q, d, dtype):
    torch.manual_seed(4)
    p, a = _matrices(lattice, "cpu", dtype)
    f = (
        a[:, 0].reshape(q, *([1] * d)) * (1 + 0.02 * torch.rand((q, *([4] * d)), dtype=dtype))
    ).requires_grad_()
    ref = collide_bgk_gemm(f, 0.8, lattice=lattice)
    got = collide_bgk_gemm_fused(f, 0.8, lattice=lattice)
    tol = 2e-6 if dtype == torch.float32 else 2e-13
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
    torch.testing.assert_close(p @ got.reshape(q, -1), p @ f.reshape(q, -1), rtol=tol, atol=tol)
    probe = torch.randn_like(f)
    torch.testing.assert_close(
        torch.autograd.grad((got * probe).sum(), f)[0],
        torch.autograd.grad((ref * probe).sum(), f)[0],
        rtol=tol,
        atol=tol,
    )
    with pytest.raises(ValueError):
        collide_bgk_gemm_fused(f, torch.tensor(0.8), lattice=lattice)
