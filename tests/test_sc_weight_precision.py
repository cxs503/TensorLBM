"""Independent D2Q9 SC stencil precision, wall and derivative regressions."""
import math

import pytest
import torch

from tensorlbm.multiphase import _sc_neighbor_weighted_sum


def reference(field):
    result = torch.zeros((2, *field.shape), dtype=field.dtype, device=field.device)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            weight = (2 / 3 if dx == 0 else 1 / 6) * (2 / 3 if dy == 0 else 1 / 6)
            shifted = torch.roll(field, (dy, dx), (-2, -1))
            direction = field.new_tensor([dx, dy]).view(2, 1, 1)
            result = result + weight * direction * shifted
    return result


def field_at(ny, nx, k, dtype=torch.float64):
    y = torch.arange(ny, dtype=dtype)[:, None] / ny
    x = torch.arange(nx, dtype=dtype)[None, :] / nx
    return 1 + .2 * torch.cos(2 * math.pi * k * x) + .15 * torch.sin(2 * math.pi * y) + .1 * torch.cos(2 * math.pi * (x + y))


def relative_error(actual, expected):
    return (torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)).item()


@pytest.mark.parametrize('shape', [(17, 29), (32, 48), (64, 96)])
@pytest.mark.parametrize('k', [1, 3])
@pytest.mark.parametrize('square', [False, True])
def test_periodic(shape, k, square):
    a = field_at(*shape, k)
    # Alternate dtypes on the same shape to exercise the gather cache.
    a32 = a.float()
    for b in (a32, a, a32, a):
        actual = torch.stack(_sc_neighbor_weighted_sum(b, square=square))
        expected = reference(b.square() if square else b)
        assert actual.dtype == b.dtype
        assert relative_error(actual, expected) < (1e-12 if b.dtype == torch.float64 else 3e-6)
        force = actual * (-.5 if square else -b)
        assert force.mean(dim=(1, 2)).abs().max().item() < (1e-14 if b.dtype == torch.float64 else 1e-7)


@pytest.mark.parametrize('wall_kind', ['dry', 'scalar', 'field'])
@pytest.mark.parametrize('square', [False, True])
def test_mask_and_adjoint(wall_kind, square):
    a = field_at(11, 19, 2).requires_grad_()
    mask = torch.zeros_like(a, dtype=torch.bool)
    mask[0] = True
    mask[4:7, 5:9] = True
    wall = {'dry': None, 'scalar': .4, 'field': .25 + .15 * a.detach()}[wall_kind]
    if isinstance(wall, torch.Tensor):
        wall.requires_grad_()
    fill = 0. if wall is None else wall
    effective = torch.where(mask, torch.as_tensor(fill, dtype=a.dtype), a)
    actual = torch.stack(_sc_neighbor_weighted_sum(a, mask, wall, square=square))
    expected = reference(effective.square() if square else effective)
    assert relative_error(actual, expected) < 1e-12
    # Nonuniform cotangent: a constant sum would hide stencil errors.
    cotangent = torch.stack((a.detach().sin(), a.detach().cos()))
    variables = (a, wall) if isinstance(wall, torch.Tensor) else (a,)
    actual_grads = torch.autograd.grad((actual * cotangent).sum(), variables)
    reference_grads = torch.autograd.grad((expected * cotangent).sum(), variables)
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        assert relative_error(actual_grad, reference_grad) < 1e-12
    assert torch.count_nonzero(actual_grads[0][mask]).item() == 0
