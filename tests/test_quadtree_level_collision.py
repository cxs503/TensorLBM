import pytest
import torch

from tensorlbm.gemm_collision import _matrices, collide_bgk_backend
from tensorlbm.quadtree_amr2d import build_quadtree
from tensorlbm.quadtree_collision2d import LeafCollision2D


@pytest.mark.parametrize("backend", ["direct", "gemm", "split"])
def test_level_collision(backend):
    leaves = build_quadtree(3, 3, 3, lambda c: c.x == 1 and c.y == 1)
    op = LeafCollision2D(leaves, 0.55, backend=backend)
    p, a = _matrices("D2Q9", "cpu", torch.float64)
    torch.manual_seed(7)
    f = a[:, 0, None] * (1 + 0.01 * torch.rand(9, len(leaves), dtype=torch.float64))
    for l in op.groups:
        ids, post = op.collide_level(f, l)
        ref = collide_bgk_backend(f[:, ids].unsqueeze(1), op.taus[l], lattice="D2Q9").squeeze(1)
        torch.testing.assert_close(post, ref, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(p @ post, p @ f[:, ids], atol=1e-12, rtol=1e-12)
