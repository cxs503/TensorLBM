"""Independent moment and complete BGK impulse contract for CSF Guo source."""

import pytest
import torch

from tensorlbm.csf_force_model import guo_force_term


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("tau", [0.65, 0.8, 1.1])
def test_csf_guo_moment_and_collision_contract(dtype, tau):
    c = torch.tensor(
        [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]],
        dtype=dtype,
    )
    w = torch.tensor([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=dtype)[:, None, None]
    u = torch.tensor(
        [[0.0, 0.025, -0.031, 0.018], [-0.02, 0.037, 0.01, -0.01], [0.04, -0.04, 0.021, 0.0]],
        dtype=dtype,
    )
    v = torch.flip(u, [1]) * 0.7
    fx = torch.tensor(
        [[2e-4, 0.0, -1e-4, 1e-4], [0.0, 2e-4, -2e-4, 0.0], [1e-4, -1e-4, 0.0, 0.0]],
        dtype=dtype,
    )
    fy = torch.flip(fx, [1]) * (-0.75)
    rho = torch.linspace(0.8, 1.4, 12, dtype=dtype).reshape(3, 4)
    velocity, force = torch.stack((u, v)), torch.stack((fx, fy))
    raw = velocity - force / (2 * rho)

    def eq(vel):
        cu = torch.einsum("qi,iyx->qyx", c, vel)
        return w * rho * (1 + 3 * cu + 4.5 * cu.square() - 1.5 * vel.square().sum(0))

    f = eq(raw)
    source = guo_force_term(f, u, v, fx, fy, tau)
    p = 1 - 0.5 / tau
    target = p * (
        torch.einsum("iyx,jyx->ijyx", velocity, force)
        + torch.einsum("iyx,jyx->ijyx", force, velocity)
    )
    m0 = source.sum(0)
    m1 = torch.einsum("qi,qyx->iyx", c, source)
    m2 = torch.einsum("qi,qj,qyx->ijyx", c, c, source)
    post = f + (eq(velocity) - f) / tau + source
    delta = torch.einsum("qi,qyx->iyx", c, post - f)
    tol = 1e-13 if dtype == torch.float64 else 2e-7
    moment_tol = 1e-13 if dtype == torch.float64 else 1e-10
    moment_error = max(
        m0.abs().max().item(),
        (m1 - p * force).abs().max().item(),
        (m2 - target).abs().max().item(),
    )
    assert moment_error < moment_tol
    assert (delta - force).abs().max().item() < tol
    assert (post.sum(0) - f.sum(0)).abs().max().item() < tol
    cu = torch.einsum("qi,iyx->qyx", c, velocity)
    cf = torch.einsum("qi,iyx->qyx", c, force)
    old = p * w * (3 * cf + 4.5 * cu * cf - 1.5 * (velocity * force).sum(0))
    old_m2 = torch.einsum("qi,qj,qyx->ijyx", c, c, old)
    assert (old_m2 - target).abs().max().item() > 1e-7
    assert (old_m2 - target / 2).abs().max().item() < moment_tol
