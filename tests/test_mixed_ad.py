import pytest
import torch

from tensorlbm.gemm_step import collide_gemm, moment_matrices


@pytest.mark.parametrize("split", [True, False])
def test_mixed_collision(split):
    torch.manual_seed(123)
    f = (torch.rand(19, 3, 4, 5, dtype=torch.float64) + 1).requires_grad_()
    p, m = moment_matrices(0.8, dtype=torch.float64)
    g = torch.randn_like(f)
    ref = collide_gemm(f, p, m, split=split)
    actual = collide_gemm(f, p, m, split=split, backward_precision="float32")
    assert torch.equal(ref, actual)
    (dref,) = torch.autograd.grad(ref, f, g)
    (dactual,) = torch.autograd.grad(actual, f, g)
    assert dactual.dtype == torch.float64
    torch.testing.assert_close(dactual, dref, rtol=1e-5, atol=1e-6)
