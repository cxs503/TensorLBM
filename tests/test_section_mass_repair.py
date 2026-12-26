"""Optional stationary BFL mass repair on a curved, closed D2Q9 section."""

import pytest
import torch

from tensorlbm.d2q9 import C, equilibrium, macroscopic
from tensorlbm.section_links import section_links


def section(chord=16, edit=0.0):
    x = torch.linspace(0.0, 1.0, 257, dtype=torch.float64)
    height = 0.19 * torch.sqrt(x * (1 - x)) * (1 + edit * (x - 0.5))
    return section_links(x, height, chord)


def initial(links, speed=0.02):
    fluid = (~links.solid).double()
    ux = speed * torch.linspace(0.5, 1.5, fluid.shape[1], dtype=fluid.dtype).expand_as(fluid)
    return equilibrium(fluid, ux, torch.zeros_like(ux))


@pytest.mark.parametrize("chord", [16, 24])
def test_link_mass_recovered_without_momentum_change(chord):
    links = section(chord)
    assert (links.q < 0.5).any() and (links.q > 0.5).any()
    assert links.p.unique().numel() < links.p.numel()
    f = initial(links)
    mass = f.sum()
    for step in range(8):
        rho, ux, uy = macroscopic(f)
        post = f + (equilibrium(rho, ux, uy) - f) / 0.9
        j, p, reflected, force = links.bounce(post)
        streamed = torch.stack(
            [torch.roll(post[i], (dy, dx), (0, 1)) for i, (dx, dy) in enumerate(C.tolist())]
        )
        streamed.flatten(1)[j, p] = reflected
        streamed[:, links.solid] = 0
        repair = links.rest_correction(post, reflected)
        if step == 0:
            # Independent per-cell accumulation catches wrong signs, overwritten
            # repeated indices, and implementations that only fix the global sum.
            expected = torch.zeros_like(rho).flatten()
            for i, pos, value in zip(links.i, p, reflected, strict=True):
                expected[pos] += post.flatten(1)[i, pos] - value
            torch.testing.assert_close(repair, expected.view_as(rho), atol=1e-15, rtol=0)
            assert (streamed.sum() - mass).abs() > 1e-8
        assert (repair[links.solid] == 0).all()
        streamed[0] += repair
        assert (streamed[:, ~links.solid] > 0).all()
        torch.testing.assert_close(streamed.sum(), mass, atol=1e-10, rtol=0)
        momentum_change = (streamed - f).sum((1, 2)) @ C.double()
        torch.testing.assert_close(momentum_change, -force, atol=1e-12, rtol=0)
        f = streamed


def test_geometry_and_population_gradient():
    def evaluate(edit, speed):
        links = section(20, edit)
        post = initial(links, speed)
        _, _, reflected, _ = links.bounce(post)
        return links.rest_correction(post, reflected)

    edit = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    speed = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
    torch.autograd.gradcheck(evaluate, (edit, speed), fast_mode=True, atol=1e-8, rtol=1e-5)


def test_equilibrium_and_rejected_inputs():
    links = section()
    post = initial(links, speed=0)
    _, _, reflected, _ = links.bounce(post)
    repair = links.rest_correction(post, reflected)
    torch.testing.assert_close(repair, torch.zeros_like(post[0]), atol=1e-15, rtol=0)
    for field, values in (
        (post[1:], reflected),
        (post.float(), reflected),
        (post, reflected[:, None]),
        (post, reflected.float()),
    ):
        with pytest.raises(ValueError, match="D2Q9"):
            links.rest_correction(field, values)
    with pytest.raises(ValueError, match="nonfinite"):
        links.rest_correction(post, reflected * torch.nan)
    post.flatten(1)[links.i[0], links.p[0]] = torch.inf
    with pytest.raises(ValueError, match="nonfinite"):
        links.rest_correction(post, reflected)
