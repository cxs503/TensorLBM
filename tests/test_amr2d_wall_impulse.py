import torch

from tensorlbm.d2q9 import C
from tensorlbm.two_level_amr2d import obstacle_force


def test_active_wall_impulse():
    solid = torch.zeros(7, 7, dtype=torch.bool)
    solid[3, 3] = True
    f = torch.zeros(9, 7, 7, dtype=torch.float64)
    q = int(((C[:, 0] == 1) & (C[:, 1] == 0)).nonzero()[0])
    f[q, 3, 2] = 2
    active = torch.ones_like(solid)
    assert obstacle_force(f, solid, C) == (4.0, 0.0)
    assert obstacle_force(f, solid, C, weight=0.25, active=active) == (1.0, 0.0)
    active[3, 2] = False
    assert obstacle_force(f, solid, C, active=active) == (0.0, 0.0)
