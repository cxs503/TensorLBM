import pytest
import torch

from tensorlbm import les_bptt as les


@pytest.mark.parametrize("walls", [False, True])
def test_les_common_step(walls):
    f = (
        torch.rand((2, 9, 5, 7), generator=torch.Generator().manual_seed(21), dtype=torch.float64)
        + 0.1
    ).requires_grad_()
    sc = torch.tensor(0.17, dtype=f.dtype, requires_grad=True)
    boundary = torch.zeros((2, 1, 5, 7), dtype=f.dtype) if walls else None
    if walls:
        boundary[:, :, 0, :] = 1
    expected = f
    states = les.unroll(f, 4, tau0=0.8, sc=sc, boundary=boundary)
    for state in states:
        expected = les.stream(les.collide_les(expected, tau0=0.8, sc=sc, boundary=boundary)[0])
        rho, vel = les.density_velocity(expected)
        torch.testing.assert_close(state.f, expected, rtol=0, atol=0)
        torch.testing.assert_close(state.rho, rho, rtol=0, atol=0)
        torch.testing.assert_close(state.vel, vel, rtol=0, atol=0)
    a = torch.autograd.grad(states[-1].f.square().sum(), (f, sc))
    b = torch.autograd.grad(expected.square().sum(), (f, sc))
    for got, want in zip(a, b):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want, rtol=0, atol=0)
