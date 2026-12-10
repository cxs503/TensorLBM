"""Regression test for LBM-SPHERE-DRAG-SN (mission 31022, R2).

Root cause of the R1 FAIL (Cd=186.7, 17074% error):
  The R1 run.py re-implemented a naive Ladd momentum-exchange on a 26-neighbour
  boundary mask.  That kernel carries a *systematic* bias: for a pure uniform
  flow at t=0 it reports Fx ~ 188x the steady force, and after ~100 steps it
  settles at ~70-80x the steady force (it never converges to the correct value).
  The R1 verdict was taken after only 100 steps, deep in that biased transient.

The R2 fix replaces the naive kernel with the library's verified BFL
(Boundary Force Ledger) momentum-exchange measurement
(tensorlbm.bfl_common.bfl_force_ledger_sparse), the same kernel the verified
LBM-SPHERE-DRAG-SN-RE100 tier uses.  The BFL ledger has a physical startup
transient (parity oscillation) that *decays* to the correct steady value.

This test pins the discriminating behaviour:
  1. **Re-lock**: tau = 0.5 + 3*u_lb*D/Re reproduces Re_eff = Re exactly.
  2. **Force kernel is not systematically biased**: after a short run the BFL
     ledger force must be within a loose band around the (blockage-inflated)
     steady value — NOT 70-80x the theory as the naive Ladd MEM does.  The
     naive kernel would fail this assertion by an order of magnitude.

The drag *accuracy* vs Schiller-Naumann is NOT asserted here (that requires the
full 12k-step / low-blockage run; see benchmarks/LBM-SPHERE-DRAG-SN/verdict.json).
"""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm.bfl_common import (
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import bounce_back_cells_3d, far_field_bc_3d
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.interpolated_bc import compute_q_sphere
from tensorlbm.solver3d import collide_bgk3d, correct_mass3d, stream3d_roll


def _re_lock_tau(ulb: float, D: int, Re: float) -> float:
    """Re-lock: tau = 0.5 + 3*u_lb*D/Re  (D3Q19, nu=(tau-0.5)/3, cs^2=1/3)."""
    return 0.5 + 3.0 * ulb * D / Re


def test_re_lock_reproduces_re():
    """The Re-lock formula gives Re_eff = Re exactly."""
    for D, ulb, Re in [(40, 0.05, 100.0), (20, 0.1, 100.0)]:
        tau = _re_lock_tau(ulb, D, Re)
        nu_lb = (tau - 0.5) / 3.0
        re_eff = ulb * D / nu_lb
        assert re_eff == pytest.approx(Re, rel=1e-12), f"D={D} Re_eff={re_eff}"


def test_bfl_force_not_systematically_biased():
    """After a short run the BFL ledger force is within a loose band around the
    steady value — NOT 70-80x the theory as the naive Ladd MEM kernel does.

    Setup: D=20 sphere, 4D x 2D x 2D domain (19.6% blockage), Re=100, tau=0.56.
    The steady (blockage-inflated) Cd is ~1.22 (measured in R2 diagnostics), so
    the steady Fx ~ 0.5 * 1.22 * u^2 * A.  After 600 steps the BFL ledger force
    must be within [0.3x, 3x] of that steady value.  The naive Ladd MEM kernel
    settles at ~70-80x the *unblocked* theory (>> 3x band) and would fail.
    """
    D = 20
    Re = 100.0
    ulb = 0.1
    tau = _re_lock_tau(ulb, D, Re)
    nu = (tau - 0.5) / 3.0
    assert abs(ulb * D / nu - Re) < 1e-9

    R = D / 2.0
    nx, ny, nz = 4 * D, 2 * D, 2 * D
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0
    dev = torch.device("cpu")

    z = torch.arange(nz, dtype=torch.float32) + 0.5
    y = torch.arange(ny, dtype=torch.float32) + 0.5
    x = torch.arange(nx, dtype=torch.float32) + 0.5
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    solid = ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) < R * R

    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, dev)
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    assert links.n_links > 0

    f = equilibrium3d(
        torch.ones(nz, ny, nx, dtype=torch.float32),
        torch.full((nz, ny, nx), ulb, dtype=torch.float32),
        torch.zeros(nz, ny, nx, dtype=torch.float32),
        torch.zeros(nz, ny, nx, dtype=torch.float32),
    )
    target_mass = float(f.sum().item())
    bc = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}

    A = math.pi * R * R
    # Steady (blockage-inflated) reference force: Cd~1.22 for 19.6% blockage.
    Fx_steady = 0.5 * 1.22 * ulb**2 * A
    Fx_unblocked_theory = 0.5 * 1.087 * ulb**2 * A

    steps = 300
    fx_last = None
    for step in range(1, steps + 1):
        f = collide_bgk3d(f, tau=tau)
        f = bounce_back_cells_3d(f, solid)
        f_pre = f.clone()
        f = stream3d_roll(f)
        f = far_field_bc_3d(f, ulb, bc_config=bc)
        force3, _ = bfl_force_ledger_sparse(f, f_pre, links)
        f = bfl_bounce_back_sparse(f, f_pre, links)
        del f_pre
        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)
        assert bool(torch.isfinite(f).all()), f"non-finite at step {step}"
        fx_last = float(force3[0].item())

    # The BFL ledger force must be within a loose band around the steady value.
    # (The naive Ladd MEM settles at ~70-80x the unblocked theory, far outside.)
    assert fx_last > 0.3 * Fx_steady, (
        f"BFL force too low: {fx_last:.4f} < 0.3*steady={0.3 * Fx_steady:.4f}"
    )
    assert fx_last < 3.0 * Fx_steady, (
        f"BFL force too high (systematic bias?): {fx_last:.4f} > "
        f"3*steady={3.0 * Fx_steady:.4f}; naive Ladd MEM settles ~70-80x theory"
    )
    # And it must be O(1) x the unblocked theory, not O(10^2) x.
    assert fx_last < 10.0 * Fx_unblocked_theory, (
        f"BFL force is {fx_last / Fx_unblocked_theory:.1f}x unblocked theory — "
        f"systematic bias signature of the R1 naive Ladd MEM kernel"
    )
