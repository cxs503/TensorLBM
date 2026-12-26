import pytest
import torch

from tensorlbm import d2q9, d3q19, d3q27, solver, solver3d


@pytest.mark.parametrize(
    "lat,collide,shape",
    [
        (d2q9, solver.collide_trt, (3, 5)),
        (d3q19, solver3d.collide_trt3d, (2, 3, 5)),
        (d3q27, d3q27.collide_trt27, (2, 3, 5)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_trt_conservation(lat, collide, shape, dtype):
    gen = torch.Generator().manual_seed(751)
    f = (0.5 + torch.rand((len(lat.C), *shape), dtype=dtype, generator=gen)).requires_grad_()
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    c = lat.C.to(dtype=dtype)

    def moments(v):
        return torch.cat((v.sum(0, keepdim=True), torch.einsum("qi,q...->i...", c, v)), dim=0)

    actual = moments(collide(f, tau, 3 / 16))
    expected = moments(f)
    tol = 32 * torch.finfo(dtype).eps
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    w = torch.randn(actual.shape, dtype=dtype, generator=gen)
    df, dt = torch.autograd.grad((actual * w).sum(), (f, tau))
    (ref,) = torch.autograd.grad((expected * w).sum(), f)
    torch.testing.assert_close(df, ref, rtol=tol, atol=tol)
    torch.testing.assert_close(dt, torch.zeros_like(dt), rtol=0, atol=tol * actual.numel())
