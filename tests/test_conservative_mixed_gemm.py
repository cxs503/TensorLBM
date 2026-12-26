import pytest
import torch

from tensorlbm.gemm_collision import _matrices, collide_bgk_gemm_mixed_conservative


@pytest.mark.parametrize("lattice,q,d", [("D2Q9", 9, 2), ("D3Q19", 19, 3), ("D3Q27", 27, 3)])
def test_conservation(lattice, q, d):
    p, a = _matrices(lattice, "cpu", torch.float32)
    torch.manual_seed(5)
    f = a[:, 0].reshape(q, *([1] * d)) * (1 + 0.02 * torch.rand(q, *([4] * d)))
    initial = p @ f.reshape(q, -1)
    for _ in range(100):
        before = p @ f.reshape(q, -1)
        f = collide_bgk_gemm_mixed_conservative(f, 0.8, lattice=lattice)
        torch.testing.assert_close(p @ f.reshape(q, -1), before, rtol=0, atol=5e-7)
    torch.testing.assert_close(p @ f.reshape(q, -1), initial, rtol=0, atol=1e-5)
    assert torch.isfinite(f).all()
    f = f.detach().requires_grad_()
    out = collide_bgk_gemm_mixed_conservative(f, 0.8, lattice=lattice)
    assert torch.isfinite(torch.autograd.grad(out.square().sum(), f)[0]).all()
