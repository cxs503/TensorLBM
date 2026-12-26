import pytest
import torch

from tensorlbm.quadtree_amr2d import build_quadtree
from tensorlbm.quadtree_remap2d import PeriodicRemap2D


@pytest.mark.parametrize("dx,dy", [(1, 0), (-1, 1), (8, 8), (0, 0)])
def test_remap(dx, dy):
    leaves = build_quadtree(4, 4, 3, lambda c: c.x == 1 and c.y == 1)
    op = PeriodicRemap2D(leaves, 4, 4, dx, dy)
    area = torch.tensor([4.0 ** (-c.level) for c in leaves], dtype=torch.float64)
    f = torch.rand(9, len(leaves), dtype=torch.float64)
    g = op.apply(f)
    torch.testing.assert_close(g @ area, f @ area, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(op.apply(torch.ones_like(f)), torch.ones_like(f), atol=0, rtol=0)
    assert bool((g >= 0).all())
