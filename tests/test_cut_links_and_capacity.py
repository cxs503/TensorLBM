import pytest
import torch

from tensorlbm.bfl_common import bfl_boundary_link_indices
from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.free_surface_lbm import (
    GAS,
    _capacity_redistribution,
    _UnfundedConversion,
    free_surface_step,
    init_flags_from_fill,
    init_mass_from_fill,
)
from tensorlbm.triangle_link_intersection import refine_bfl_q_with_triangles


def test_subnormal_capacity_returns_unfunded_donor():
    mass = torch.zeros(5, 5, 5)
    mass[2, 2, 1] = 1e-42
    excess = torch.zeros_like(mass)
    excess[2, 2, 2] = -0.05
    with pytest.raises(_UnfundedConversion, match="insufficient") as err:
        _capacity_redistribution(excess, mass, mass > 0, mass < 0)
    assert err.value.donors.tolist() == [[2, 2, 2]]


def test_competing_debits_are_locally_conservative():
    mass = torch.zeros(5, 5, 5)
    mass[2, 2, 2] = 0.6
    excess = torch.zeros_like(mass)
    excess[2, 2, 1] = -0.2
    excess[2, 2, 3] = -0.3
    change, _ = _capacity_redistribution(excess, mass, mass > 0, mass < 0)
    assert change.sum().item() == pytest.approx(-0.5)
    assert (mass + change).min() >= 0


def test_small_triangle_inside_mixed_sign_diagonal_bin():
    direction = int(torch.nonzero((C == torch.tensor([1, -1, 0])).all(1))[0])
    mask = torch.zeros(19, 5, 5, 5, dtype=torch.bool)
    mask[direction, 2, 2, 1] = True
    verts = torch.tensor([[1.4, 1.4, 1.8], [1.4, 1.9, 1.8], [1.4, 1.6, 2.2]])
    q, diag = refine_bfl_q_with_triangles(
        mask, torch.full(mask.shape, 0.5), verts, torch.tensor([[0, 1, 2]])
    )
    assert diag.resolved_links == 1
    assert float(q[mask]) == pytest.approx(0.4)


@pytest.mark.parametrize("q,upstream_wet", [(0.5, True), (0.25, False)])
def test_halfway_and_unsupported_short_links_keep_existing_reflection(q, upstream_wet):
    shape = (7, 6, 6)
    fill = torch.zeros(shape)
    fill[1:4] = 1
    fill[4] = 0.5
    solid = torch.zeros(shape, dtype=torch.bool)
    solid[[0, -1]] = True
    solid[2, 2, 3] = True
    if not upstream_wet:
        solid[2, 2, 1] = True
    fill[solid] = 0
    flags = init_flags_from_fill(fill, solid)
    mass = init_mass_from_fill(fill, flags)
    ux = torch.arange(6).float().expand(shape) * 0.002
    f = equilibrium3d(torch.ones_like(fill), ux, torch.zeros_like(fill), torch.zeros_like(fill))
    f[:, flags == GAS] = 0
    mask = torch.zeros(19, *shape, dtype=torch.bool)
    d = int(torch.nonzero((C == torch.tensor([1, 0, 0])).all(1))[0])
    mask[d, 2, 2, 2] = True
    links = bfl_boundary_link_indices(mask, torch.full(mask.shape, q))

    def step(**extra):
        return free_surface_step(
            f.clone(),
            fill.clone(),
            flags.clone(),
            solid,
            mass=mass.clone(),
            tau=0.8,
            gz=-1e-5,
            **extra,
        )

    for observed, expected in zip(step(curved_wall_links=links)[:4], step()[:4]):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)


@pytest.mark.parametrize("cs", [0.0, 0.12])
def test_regularized_collision_advances_uniform_momentum_once(cs):
    from tensorlbm.d3q19 import macroscopic3d

    fill = torch.ones(6, 5, 5)
    zero = torch.zeros_like(fill)
    solid = torch.zeros_like(fill, dtype=torch.bool)
    flags = init_flags_from_fill(fill, solid)
    ux = torch.full_like(fill, 0.04)
    f = equilibrium3d(fill, ux, zero, zero)
    gx = 1e-4
    out, _, _, _, _ = free_surface_step(
        f,
        fill,
        flags,
        solid,
        mass=fill.clone(),
        tau=0.53,
        gx=gx,
        gz=0.0,
        C_s=cs,
        collision="regularized",
    )
    density, velocity, _, _ = macroscopic3d(out)
    torch.testing.assert_close(density, fill, atol=5e-7, rtol=0)
    torch.testing.assert_close(velocity, ux + gx, atol=1e-7, rtol=0)
