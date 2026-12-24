import pytest
import torch

from tensorlbm.diff_boundary_grad import CX, CY, stream
from tensorlbm.solver import stream as canonical_stream


@pytest.mark.parametrize("shape", [(9, 5, 7), (9, 1, 4), (9, 4, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_periodic_stream_equivalence(shape, dtype):
    f = torch.arange(torch.Size(shape).numel(), dtype=dtype).reshape(shape).requires_grad_()
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    assert CX == cx and CY == cy
    expected = torch.stack([torch.roll(f[i], (cy[i], cx[i]), (-2, -1)) for i in range(9)])
    actual = stream(f)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, canonical_stream(f), rtol=0, atol=0)
    weights = torch.arange(f.numel(), dtype=dtype).reshape(shape)
    a = torch.autograd.grad((actual * weights).sum(), f)[0]
    b = torch.autograd.grad((expected * weights).sum(), f)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
