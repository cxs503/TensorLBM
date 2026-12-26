"""Integration test requiring the actual TensorCAD experimental branch."""

import pytest
import torch

from tensorlbm.d2q9 import C
from tensorlbm.external_geometry import apply_external_bfl

circle = pytest.importorskip("tensorcad.neural.circle_lattice")


def test_tensorcad_circle_to_bfl():
    dtype = torch.float64
    center = torch.tensor([8.2, 8.1], dtype=dtype)
    radius = torch.tensor(3.35, dtype=dtype, requires_grad=True)
    mask, q = circle.circle_links(18, 18, C, center, radius)
    generator = torch.Generator().manual_seed(503)
    prev = torch.rand((9, 18, 18), generator=generator, dtype=dtype)
    f = prev.clone()
    out = apply_external_bfl(f, prev, mask, q)
    assert torch.isfinite(out).all()
    assert not torch.equal(out, f)
    objective = out.square().sum()
    (gradient,) = torch.autograd.grad(objective, radius)
    assert torch.isfinite(gradient)
    h = 1e-6
    mp, qp = circle.circle_links(18, 18, C, center, radius.detach() + h)
    mm, qm = circle.circle_links(18, 18, C, center, radius.detach() - h)
    assert torch.equal(mask, mp) and torch.equal(mask, mm)
    plus = apply_external_bfl(f, prev, mp, qp).square().sum()
    minus = apply_external_bfl(f, prev, mm, qm).square().sum()
    torch.testing.assert_close(gradient, (plus - minus) / (2 * h), rtol=1e-5, atol=1e-7)
