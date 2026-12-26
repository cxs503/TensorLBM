import pytest
import torch

from tensorlbm.solver import collide_bgk, stream


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("field", [False, True])
def test_batched_step(dtype, field):
    f = (
        torch.rand((2, 3, 9, 4, 5), generator=torch.Generator().manual_seed(11), dtype=dtype) + 0.1
    ).requires_grad_()
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    tf = torch.full((2, 3, 4, 5), 0.9, dtype=dtype, requires_grad=True) if field else None
    actual = stream(collide_bgk(f, tau, tf))
    expected = torch.stack(
        [
            torch.stack(
                [stream(collide_bgk(f[i, j], tau, tf[i, j] if field else None)) for j in range(3)]
            )
            for i in range(2)
        ]
    )
    tol = 3e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    weights = torch.arange(f.numel(), dtype=dtype).reshape(f.shape) / f.numel()
    inputs = (f, tf) if field else (f, tau)
    a = torch.autograd.grad((actual * weights).sum(), inputs)
    b = torch.autograd.grad((expected * weights).sum(), inputs)
    for got, want in zip(a, b):
        torch.testing.assert_close(got, want, rtol=tol, atol=tol)


def test_invalid_stream_shape():
    with pytest.raises(ValueError):
        stream(torch.ones(2, 8, 4, 5))
