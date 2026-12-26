import pytest
import torch

from tensorlbm.material_depth import material_penetration


def test_tagged_depth():
    tag = torch.zeros((10, 12), dtype=torch.float64)
    tag[2, 9] = 2
    tag[6, 11] = 3
    tag[8, 1] = 1
    r = material_penetration(tag, surface=4, diameter=2, quantile=0.75)
    assert r["depth_quantile_D"] == 1
    assert r["submerged_mass"] == 4
    assert r["tagged_mass"] == 6
    assert material_penetration(tag, surface=4, diameter=2, quantile=1)["depth_quantile_D"] == 2
    assert material_penetration(tag, surface=9, diameter=2)["depth_quantile_D"] == 0


def test_invalid_mass():
    with pytest.raises(ValueError):
        material_penetration(torch.full((2, 2), -1.0), surface=0, diameter=1)
