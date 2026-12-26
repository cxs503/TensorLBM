import pytest
import torch

from tensorlbm import d3q19, d3q27
from tensorlbm.control_volume_momentum import cv_box_force_exact


@pytest.mark.parametrize("lattice,lat", [("D3Q19", d3q19), ("D3Q27", d3q27)])
def test_control_volume_flux(lattice, lat):
    solid = torch.zeros((9, 9, 9), dtype=torch.bool)
    solid[4, 4, 4] = True
    f = torch.zeros((len(lat.C), 9, 9, 9), dtype=torch.float64)
    d = lat.C.tolist().index([1, 0, 0])
    f[d, 4, 4, 2] = 3.0
    f[d, 4, 4, 5] = 1.0
    force, box = cv_box_force_exact(f, solid, margin=1, lattice=lattice)
    assert box == (3, 5, 3, 5, 3, 5)
    assert force == [2.0, 0.0, 0.0]
    f.fill_(1.0)
    force, _ = cv_box_force_exact(f, solid, margin=1, lattice=lattice)
    assert force == [0.0, 0.0, 0.0]
