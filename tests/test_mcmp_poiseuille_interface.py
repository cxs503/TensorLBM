"""Regression test: MCMP stratified Poiseuille interface preservation.

Bug (m30427 / m30458): with the upstream SC coupling ``G_12 = -2.5`` the
spurious transverse current (S/u_max ~ 1-3, a known MCMP artefact) advects
the interface into a transient collapse.  At H=32 the interface recovers
within 30000 steps, but at H>=64 the recovery time exceeds the benchmark
window and the interface stays collapsed (error ~98%).

Fix: reduce the SC coupling to ``G_12 = -1.5`` — the weakest value that
still maintains stratification (phi_contrast > 0.5) across the full
H=32/64/96 sweep while keeping the spurious current small enough that the
interface is preserved within the 5% gate.

This test runs a short (2000-step) H=64 cell and asserts that the interface
stays within 10% of its initial position (a conservative bound that is
satisfied by the fixed coupling but violated by the upstream coupling,
which collapses the interface to ~1% of H within 2000 steps).

The test is deterministic (no random numbers) and runs in <30 s on a
single core.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import (  # noqa: E402
    _init_fields,
    _interface_crossing,
    _profile,
)
from tensorlbm.boundary.boundaries import bounce_back_cells  # noqa: E402
from tensorlbm.d2q9 import macroscopic  # noqa: E402
from tensorlbm.multiphase import collide_sc_two_component  # noqa: E402
from tensorlbm.solver import stream  # noqa: E402


def _run_cell(ny: int, half: int, tau_upper: float, steps: int, G_12: float) -> tuple[float, float]:
    """Run one cell and return (final_interface_fraction, phi_contrast)."""
    torch.set_grad_enabled(False)
    nx = 4
    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0, :] = True
    wall[-1, :] = True
    f1, f2, _, _ = _init_fields(ny, nx, half, 0.7, 0.3, 3.0, False)
    H_eff = float(ny - 2)
    for _ in range(steps):
        f1, f2 = collide_sc_two_component(
            f1,
            f2,
            G_12=G_12,
            tau1=1.0,
            tau2=tau_upper,
            gx=5e-5,
            solid_mask=wall,
            u_eq="viscous",
            force_scheme="guo",
            wall_mode="dry",
            sc_form="standard",
        )
        f1, f2 = stream(f1), stream(f2)
        f1, f2 = bounce_back_cells(f1, wall), bounce_back_cells(f2, wall)
    r1, _, _ = macroscopic(f1)
    alpha = _profile((r1 - 0.3) / (0.7 - 0.3), nx).clamp(0.0, 1.0)
    ic = _interface_crossing(alpha)
    frac = (ic - 0.5) / H_eff if ic == ic else float("nan")
    phi_contrast = float(alpha[1:-1].max() - alpha[1:-1].min())
    return frac, phi_contrast


def test_interface_preserved_with_fixed_coupling():
    """With G_12=-1.5 the interface stays within 10% of its initial position."""
    # H=64, f=0.5, M=1 (tau_upper = 0.5 + 1/6)
    frac, phi_contrast = _run_cell(ny=66, half=32, tau_upper=0.5 + 1.0 / 6.0, steps=2000, G_12=-1.5)
    # Interface should be near 0.5 (within 10%)
    assert abs(frac - 0.5) < 0.05, f"interface drifted to {frac:.4f} (expected ~0.5)"
    # Stratification must be maintained
    assert phi_contrast > 0.5, f"stratification lost (phi_contrast={phi_contrast:.3f})"


def test_upstream_coupling_collapses():
    """With the upstream G_12=-2.5 the interface collapses (documents the bug).

    This test asserts the *buggy* behaviour so that a future regression to
    G_12=-2.5 is caught.  If the solver is fixed in a way that preserves the
    interface even with G_12=-2.5, this test should be updated.
    """
    frac, _ = _run_cell(ny=66, half=32, tau_upper=0.5 + 1.0 / 6.0, steps=2000, G_12=-2.5)
    # The upstream coupling collapses the interface to <10% of H within 2000 steps
    assert frac < 0.1, f"expected collapse with G_12=-2.5, got frac={frac:.4f}"
