"""Regression tests for LBM-SPHERE-DRAG-SN-RE200 (mission 33017, round 2).

Root causes of the R1 FAIL (Cd = 0.53-0.57 vs Schiller-Naumann 0.806 at
Re = 200, -29..-34%): the benchmark runner built a *cell-centred* voxel sphere
(``arange + 0.5``) while ``compute_q_sphere`` defines the BFL interpolated wall
on *node-centred* coordinates, and solid cells were collided (no NoDynamics
restore) unlike the repo-verified sphere Re=100 path.  The two fixes make the
voxel mask exactly consistent with the analytic BFL wall and stop the obstacle
from colliding.

This test pins the two discriminating properties:

  1. ``test_bfl_links_consistent_with_solid_mask`` — every D3Q19 BFL boundary
     link of the runner's geometry points into a node the voxel solid mask
     calls solid.  With the R1 cell-centred mask 26% of the links (at D=24)
     pointed into "fluid" nodes (a sphere shifted by half a cell along the
     (1,1,1) diagonal relative to the BFL wall); the node-centred mask gives
     0 mismatches.
  2. ``test_solid_cells_do_not_collide`` — one ``advance_step`` call leaves the
     solid-cell populations equal to the pure bounce-back of the *pre-collision*
     distribution (NoDynamics), not a collided one.  Without the restore this
     assertion fails by O(|f - feq|/tau).
"""

from __future__ import annotations

import functools
import importlib.util
import math
from pathlib import Path

import torch

from tensorlbm.bfl_common import bfl_boundary_link_indices
from tensorlbm.boundaries3d import bounce_back_cells_3d, far_field_bc_3d
from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.interpolated_bc import compute_q_sphere
from tensorlbm.solver3d import collide_bgk3d, stream3d_roll

RUN_PY = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "LBM-SPHERE-DRAG-SN-RE200"
    / "run.py"
)


def _load_runner():
    spec = importlib.util.spec_from_file_location("sphere_sn_re200_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bfl_links_consistent_with_solid_mask():
    """Voxel solid mask and analytic BFL sphere describe the same body."""
    runner = _load_runner()
    dev = torch.device("cpu")
    for D in (8, 12, 16):
        nx, ny, nz = 8 * D, 7 * D, 7 * D
        cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0
        R = D / 2.0
        solid = runner.build_sphere_solid(nx, ny, nz, cx, cy, cz, R, dev)
        bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, dev)
        n_links = 0
        n_bad = 0
        for d in range(1, 19):
            pts = bfl_mask[d].nonzero(as_tuple=False)
            if pts.numel() == 0:
                continue
            dx, dy, dz = (int(v) for v in C[d, :3].tolist())
            zi = pts[:, 0] + dz
            yi = pts[:, 1] + dy
            xi = pts[:, 2] + dx
            n_links += int(pts.shape[0])
            n_bad += int((~solid[zi, yi, xi]).sum().item())
        assert n_links > 0
        frac = n_bad / n_links
        assert frac < 0.01, (
            f"D={D}: {n_bad}/{n_links} ({frac * 100:.1f}%) BFL links point into a "
            "node the solid mask calls fluid (mask not aligned with compute_q_sphere)"
        )


def test_solid_cells_do_not_collide():
    """NoDynamics: solid cells keep pre-collision populations through a step."""
    runner = _load_runner()
    dev = torch.device("cpu")
    nx, ny, nz = 32, 28, 28
    cx, cy, cz, R = nx / 2.0, ny / 2.0, nz / 2.0, 4.0
    solid = runner.build_sphere_solid(nx, ny, nz, cx, cy, cz, R, dev)
    solid_idx = solid.reshape(-1).nonzero(as_tuple=True)[0]
    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, dev)
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")

    # Non-equilibrium initial state so a spurious collision is detectable.
    g = torch.Generator().manual_seed(0)
    f = 0.05 + 0.02 * torch.randn(19, nz, ny, nx, generator=g, dtype=torch.float32)
    u_in, tau = 0.05, 0.56
    far_field_fn = functools.partial(
        far_field_bc_3d,
        bc_config={"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []},
    )

    f_pre_solid = f.reshape(19, -1)[:, solid_idx].clone()

    # Reference: collide -> restore solid cells to the PRE-collision state ->
    # solid bounce-back -> stream.  Solid cells then hold the streamed
    # bounce-back of pre-collision populations.
    f_ref = collide_bgk3d(f, tau=tau)
    f_ref.reshape(19, -1)[:, solid_idx] = f_pre_solid
    f_ref = bounce_back_cells_3d(f_ref, solid)
    f_ref = stream3d_roll(f_ref)
    expect = f_ref.reshape(19, -1)[:, solid_idx]

    f_out, _ = runner.advance_step(
        f.clone(),
        solid,
        solid_idx,
        lambda g_: collide_bgk3d(g_, tau=tau),
        far_field_fn,
        links,
        u_in,
    )
    got = f_out.reshape(19, -1)[:, solid_idx]
    err = (got - expect).abs().max().item()

    # Same reference WITHOUT the NoDynamics restore (the R1 behaviour).
    f_bad = collide_bgk3d(f, tau=tau)
    f_bad = bounce_back_cells_3d(f_bad, solid)
    f_bad = stream3d_roll(f_bad)
    bad_diff = (
        (f_bad.reshape(19, -1)[:, solid_idx] - expect).abs().max().item()
    )

    assert bad_diff > 1e-2, "test is not discriminating (collision inside solid is invisible)"
    assert math.isclose(err, 0.0, abs_tol=1e-6), (
        f"solid cells were collided (max |got - reference| = {err:.3e})"
    )
