import pytest
import torch

from tensorlbm.gemm_collision import _matrices, collide_bgk_gemm, collide_bgk_gemm_mixed


@pytest.mark.parametrize("lattice,q,d", [("D2Q9", 9, 2), ("D3Q19", 19, 3), ("D3Q27", 27, 3)])
def test_mixed_contract(lattice, q, d):
    _, a = _matrices(lattice, "cpu", torch.float32)
    f = a[:, 0].reshape(q, *([1] * d)).expand(q, *([4] * d)).clone().requires_grad_()
    out = collide_bgk_gemm_mixed(f, 0.8, lattice=lattice)
    ref = collide_bgk_gemm(f, 0.8, lattice=lattice)
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    # Exploratory sanity bound, not a scientific acceptance threshold.
    assert (out - ref).abs().max() < 0.01
    assert torch.isfinite(torch.autograd.grad(out.square().sum(), f)[0]).all()
    with pytest.raises(ValueError):
        collide_bgk_gemm_mixed(f.double(), 0.8, lattice=lattice)
