import pytest
import torch

from tensorlbm.external_geometry import apply_external_bfl


def test_external_link_gradient():
    f = torch.zeros((9, 5, 5), dtype=torch.float64)
    prev = f.clone()
    prev[1, 2, 2] = 3
    prev[1, 2, 1] = 1
    mask = torch.zeros_like(f, dtype=torch.bool)
    mask[1, 2, 2] = True
    parameter = torch.tensor(0.25, dtype=f.dtype, requires_grad=True)
    q = torch.full_like(f, float("nan")).masked_scatter(mask, parameter.reshape(1))
    out = apply_external_bfl(f, prev, mask, q)
    torch.testing.assert_close(out[3, 2, 2], torch.tensor(2.0, dtype=f.dtype))
    (gradient,) = torch.autograd.grad(out[3, 2, 2], parameter)
    torch.testing.assert_close(gradient, torch.tensor(4.0, dtype=f.dtype))


def test_external_link_rejects_wraparound():
    f = torch.zeros((9, 5, 5), dtype=torch.float64)
    mask = torch.zeros_like(f, dtype=torch.bool)
    mask[1, 2, 0] = True
    q = torch.full_like(f, 0.25)
    with pytest.raises(ValueError, match="outside"):
        apply_external_bfl(f, f, mask, q)
