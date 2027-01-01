"""Regression contract for #3476: physical xyz != population tensor zyx.

The plane-mask oracle enumerates links in physical coordinates. The second
oracle checks each half-way reflected population. The Couette experiment uses
independent BGK collision/streaming and the analytical steady linear profile;
only the boundary mask, bounce-back and wall correction are production calls.
"""

from itertools import product

import pytest
import torch

from tensorlbm import d3q19, d3q27
from tensorlbm.bfl_common import (
    bfl_bounce_back_common,
    bfl_moving_wall_correction,
    compute_q_flat_walls_common,
)

LATTICES = {"D3Q19": d3q19, "D3Q27": d3q27}
CPU = torch.device("cpu")


def _reference_links(shape_xyz, velocities, axis):
    nx, ny, nz = shape_xyz
    a = "xyz".index(axis)
    for d, c in enumerate(velocities.tolist()):
        for x, y, z in product(range(nx), range(ny), range(nz)):
            s = (x, y, z)[a]
            if (c[a] == -1 and s == 1) or (c[a] == 1 and s == shape_xyz[a] - 2):
                yield d, z, y, x


@pytest.mark.parametrize("shape_xyz", [(7, 5, 4), (4, 7, 5), (5, 4, 7)])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("lattice", list(LATTICES))
def test_plane_mask_and_halfway_reflection(lattice, axis, shape_xyz):
    lat = LATTICES[lattice]
    nx, ny, nz = shape_xyz
    mask, q = compute_q_flat_walls_common(*shape_xyz, CPU, wall_axis=axis, lattice=lattice)
    shape = (len(lat.C), nz, ny, nx)
    assert mask.shape == q.shape == shape
    assert mask.dtype == torch.bool
    assert torch.equal(q, torch.full_like(q, 0.5))
    expected_mask = torch.zeros(shape, dtype=torch.bool)
    old = torch.arange(expected_mask.numel(), dtype=torch.float64).reshape(shape) / 1024
    streamed = -old - 1.0  # distinguish untouched and reflected populations
    expected = streamed.clone()
    links = list(_reference_links(shape_xyz, lat.C, axis))
    for d, z, y, x in links:
        expected_mask[d, z, y, x] = True
        opposite = int(lat.OPPOSITE[d])
        assert torch.equal(lat.C[opposite], -lat.C[d])
        expected[opposite, z, y, x] = old[d, z, y, x]
    assert torch.equal(mask, expected_mask)
    out = bfl_bounce_back_common(streamed, old, mask, q, lattice=lattice)
    assert torch.equal(out, expected)


def couette(lattice, axis, steps=650):
    # Rotate the same rectangular channel, walls at s=0 and s=n-1,
    # tangential directions periodic. Lattice units, U/c_s ~ 0.035.
    lat = LATTICES[lattice]
    a = "xyz".index(axis)
    tangent = (a + 1) % 3
    dimensions = [4, 4, 4]
    dimensions[a] = 10
    nx, ny, nz = dimensions
    shape = (nz, ny, nx)
    speed, tau = 0.02, 0.8
    h = dimensions[a] - 2
    c = lat.C.to(torch.float64)
    w = lat.W_EXACT64.to(torch.float64)
    cv = c.view(-1, 3, 1, 1, 1)
    wv = w.view(-1, 1, 1, 1)
    zz, yy, xx = torch.meshgrid(*(torch.arange(n) for n in shape), indexing="ij")
    s = (xx, yy, zz)[a]
    fluid = (s > 0) & (s < dimensions[a] - 1)
    high = s == dimensions[a] - 2
    mask, q = compute_q_flat_walls_common(nx, ny, nz, CPU, wall_axis=axis, lattice=lattice)
    wall_velocity = [0.0] * 3
    wall_velocity[tangent] = speed
    correction = bfl_moving_wall_correction(mask, high, tuple(wall_velocity), lattice=lattice)
    # With one plane of fluid adjacent to the moving wall and no other
    # boundary, correction is applied only to the reflected populations.
    f = wv.expand(-1, *shape).clone()
    initial_mass = float(f.sum(dim=0)[fluid].sum())
    max_mass_drift = 0.0
    shifts = [tuple(int(v) for v in row.flip(0)) for row in lat.C]
    for _ in range(steps):
        rho = f.sum(dim=0)
        u = (f.unsqueeze(1) * cv).sum(dim=0) / rho
        cu = (cv * u).sum(dim=1)
        feq = wv * rho * (1.0 + 3 * cu + 4.5 * cu**2 - 1.5 * (u**2).sum(dim=0))
        previous = f + (feq - f) / tau
        streamed = torch.stack(
            [torch.roll(p, shift, (0, 1, 2)) for p, shift in zip(previous, shifts)]
        )
        f = bfl_bounce_back_common(
            streamed, previous, mask, q, lattice=lattice, wall_correction=correction
        )
        # The solid planes are not part of the fluid. Reset them so that
        # leakage through missing boundary links cannot masquerade as flow.
        f[:, ~fluid] = wv[:, 0, 0, 0].unsqueeze(1)
        mass = float(f.sum(dim=0)[fluid].sum())
        max_mass_drift = max(max_mass_drift, abs(mass / initial_mass - 1.0))
    rho = f.sum(dim=0)
    u = (f.unsqueeze(1) * cv).sum(dim=0) / rho
    profile = torch.stack([u[tangent][s == k].mean() for k in range(1, dimensions[a] - 1)])
    reference = speed * (torch.arange(1, h + 1, dtype=torch.float64) - 0.5) / h
    rel_l2 = float(
        torch.linalg.vector_norm(profile - reference) / torch.linalg.vector_norm(reference)
    )
    return {
        "profile": profile.tolist(),
        "reference": reference.tolist(),
        "relative_l2": rel_l2,
        "max_relative_mass_drift": max_mass_drift,
        "max_normal_velocity": float(u[a][fluid].abs().max()),
    }


@pytest.mark.parametrize("lattice", list(LATTICES))
def test_rotated_couette(lattice):
    results = [couette(lattice, axis) for axis in "xyz"]
    for result in results:
        assert result["relative_l2"] < 2e-4
        assert result["max_relative_mass_drift"] < 1e-10
        assert result["max_normal_velocity"] < 1e-10
    for result in results[1:]:
        torch.testing.assert_close(
            torch.tensor(result["profile"], dtype=torch.float64),
            torch.tensor(results[0]["profile"], dtype=torch.float64),
            atol=1e-10,
            rtol=0.0,
        )
