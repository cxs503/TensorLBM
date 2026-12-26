import torch

from tensorlbm.quadtree_reflux2d import reconcile_interface


def test_local_reflux():
    f = torch.full((9, 4), 0.1, dtype=torch.float64)
    area = torch.tensor([1.0, 0.25, 0.25, 1.0], dtype=f.dtype)
    ids = torch.tensor([0, 1, 1])
    coarse = torch.zeros(9, 3, dtype=f.dtype)
    fine = coarse.clone()
    fine[1] = torch.tensor([0.01, -0.002, 0.003], dtype=f.dtype)
    g, delta = reconcile_interface(f, ids, area, coarse, fine)
    torch.testing.assert_close((g - f) @ area, delta, atol=1e-15, rtol=1e-12)
    torch.testing.assert_close(g[:, 2:], f[:, 2:], atol=0, rtol=0)
    torch.testing.assert_close(g[1, 1], torch.tensor(0.104, dtype=f.dtype))
    h, _ = reconcile_interface(f, ids, area, coarse, coarse)
    torch.testing.assert_close(h, f, atol=0, rtol=0)
