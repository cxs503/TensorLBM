import torch

from tensorlbm.interface_crossing import interface_crossings


def test_crossing_contract():
    phi = torch.tensor(
        [[1.0, 1.0, 1.0], [0.75, 1.0, 0.0], [0.25, 1.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float64
    )
    h, n = interface_crossings(phi)
    assert h[0] == 1.5
    assert torch.isnan(h[1])
    assert n.tolist() == [1, 0, 3]
    solid = torch.zeros_like(phi, dtype=torch.bool)
    solid[1, 0] = True
    h, n = interface_crossings(phi, solid=solid)
    assert torch.isnan(h[0])
    assert n[0] == 0


def test_rising_3d():
    phi = torch.tensor([0.0, 0.25, 0.75, 1.0]).view(1, 4, 1).expand(2, 4, 3)
    h, n = interface_crossings(phi, direction="rising")
    torch.testing.assert_close(h, torch.full((2, 3), 1.5))
    assert (n == 1).all()
