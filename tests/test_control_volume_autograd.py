"""Test the existing kinetic force observer without reimplementing its formula."""

import pytest
import torch

from tensorlbm.control_volume_force import box_control_volume, observe_control_volume_force


@pytest.mark.parametrize("q", [19, 27])
def test_control_volume_force_gradient(q):
    dtype = torch.float64
    shape = (5, 7, 9)
    cv = box_control_volume(shape, x0=2, x1=6, y0=2, y1=5, z0=1, z1=3)
    if q == 19:
        from tensorlbm.d3q19 import C
    else:
        from tensorlbm.d3q27 import C
    direction = int(torch.where((C[:, 0] == 1) & (C[:, 1] == 0) & (C[:, 2] == 0))[0][0])
    base = torch.zeros((q, *shape), dtype=dtype)
    incoming = base.clone()
    incoming[direction, 2, 3, 1] = 1
    interior = base.clone()
    interior[direction, 2, 3, 3] = 1
    parameter = torch.tensor(0.7, dtype=dtype, requires_grad=True)

    def force(p):
        return observe_control_volume_force(base, p * interior, 2 * p * incoming, cv).force_on_body[
            0
        ]

    result = force(parameter)
    torch.testing.assert_close(result, parameter)
    (gradient,) = torch.autograd.grad(result, parameter)
    torch.testing.assert_close(gradient, torch.ones_like(parameter))
    h = 1e-6
    torch.testing.assert_close(
        gradient, (force(parameter + h) - force(parameter - h)) / (2 * h), atol=1e-9, rtol=1e-8
    )
