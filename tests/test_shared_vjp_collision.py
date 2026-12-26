import pytest
import torch

from tensorlbm.gemm_step import collide_gemm, moment_matrices


@pytest.mark.parametrize("split", [False, True])
def test_shared_vjp_collision(monkeypatch, split):
    pytest.importorskip("tensorphysics.mixed_vjp")
    gen = torch.Generator().manual_seed(751)
    f = (
        0.05 + 0.001 * torch.rand(19, 3, 4, 5, generator=gen, dtype=torch.float64)
    ).requires_grad_()
    p, m = moment_matrices(0.8, dtype=torch.float64)
    w = torch.randn(f.shape, generator=gen, dtype=torch.float64)
    results = []
    for backend in ("local", "tensorphysics"):
        monkeypatch.setenv("TENSORLBM_VJP_BACKEND", backend)
        y = collide_gemm(f, p, m, split=split, backward_precision="float32")
        (dx,) = torch.autograd.grad(y, f, w)
        results.append((y, dx))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=1e-6, atol=1e-7)
