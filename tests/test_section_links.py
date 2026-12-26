"""Stationary wall contract tests, including topology and geometry derivatives."""

import pytest
import torch
from tensorlbm.d2q9 import OPPOSITE, C, equilibrium

from tensorlbm.section_links import section_links


def ellipse():
    x = torch.linspace(0.0, 1.0, 257, dtype=torch.float64)
    return x, torch.sqrt(x * (1 - x)) * 0.19


def test_equilibrium_force_and_each_branch():
    x, h = ellipse()
    links = section_links(x, h, 24)
    rho = torch.ones(links.solid.shape, dtype=x.dtype)
    rest = equilibrium(rho, 0 * rho, 0 * rho)
    j, p, value, force = links.bounce(rest)
    assert (links.q < 0.5).any() and (links.q > 0.5).any()
    torch.testing.assert_close(value, rest.flatten(1)[j, p])
    torch.testing.assert_close(force, torch.zeros_like(force), rtol=0, atol=1e-13)
    assert not links.solid.flatten()[p].any()
    di = C[links.i, 0] + C[links.i, 1] * rho.shape[1]
    assert links.solid.flatten()[p + di].all()
    assert torch.equal(j, OPPOSITE[links.i])


def test_bfl_momentum_derivative():
    x, h = ellipse()

    def evaluate(a):
        links = section_links(x, h * (1 + a * (x - 0.5)), 20)
        rho = torch.ones(links.solid.shape, dtype=x.dtype)
        velocity = torch.linspace(0.01, 0.06, rho.shape[1], dtype=x.dtype).expand_as(rho)
        f = equilibrium(rho, velocity, 0 * rho)
        j, p, reflected, force = links.bounce(f)
        return torch.cat([reflected, force])

    torch.autograd.gradcheck(
        evaluate,
        torch.zeros((), dtype=x.dtype, requires_grad=True),
        eps=1.0e-6,
        atol=2.0e-7,
        rtol=1.0e-5,
        fast_mode=True,
    )


@pytest.mark.parametrize(
    "bad", ["nan", "open", "duplicate", "negative", "wrong_dtype", "shift", "node"]
)
def test_reject_invalid(bad):
    x, h = ellipse()
    if bad == "nan":
        h[3] = torch.nan
    if bad == "open":
        h[-1] = 0.002
    if bad == "duplicate":
        x[2] = x[1]
    if bad == "negative":
        h[7] = -0.01
    if bad == "wrong_dtype":
        h = h.float()
    if bad == "node":
        h[1:-1] = 0.125
    with pytest.raises(ValueError):
        section_links(x, h, 16, 0 if bad == "shift" else 0.37)


def test_half_link_and_bad_population_shape():
    x, h = ellipse()
    links = section_links(x, h, 20, shift=0.5)
    y = (links.p // links.solid.shape[1]) - 40
    axial = (y == 0) & (C[links.i, 1] == 0)
    assert int(axial.sum()) == 2
    torch.testing.assert_close(links.q[axial], torch.full_like(links.q[axial], 0.5))
    with pytest.raises(ValueError, match="post-collision"):
        links.bounce(h)
