"""Regression test: MCMP stratified Poiseuille interface preservation.

These short H=64 tests retain the original dry wall and the two coupling
values. The historical first-crossing estimator reports a near-wall crossing
at ``G_12 = -2.5``. The bulk estimator introduced in #3318 locates the physical
transition on the same profile. These tests cover the 2000-step symmetric cell;
the campaign's off-centre and longer-time gates are separate.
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


@torch.no_grad()
def _run_cell(
    ny: int, half: int, tau_upper: float, steps: int, G_12: float
) -> tuple[torch.Tensor, float]:
    """Run one cell and return its final alpha profile and bulk contrast."""
    nx = 4
    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0, :] = True
    wall[-1, :] = True
    f1, f2, _, _ = _init_fields(ny, nx, half, 0.7, 0.3, 3.0, False)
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
    phi_contrast = float(alpha[1:-1].max() - alpha[1:-1].min())
    return alpha, phi_contrast


def _first_crossing(alpha_profile: torch.Tensor) -> float:
    """Reproduce the pre-#3318 measurement as a historical negative control."""
    alpha = alpha_profile.tolist()
    for row, (lower, upper) in enumerate(zip(alpha, alpha[1:])):
        if (lower - 0.5) * (upper - 0.5) <= 0 and lower != upper:
            return row + (0.5 - lower) / (upper - lower)
    return float("nan")


def test_interface_preserved_with_fixed_coupling():
    """With G_12=-1.5 the interface stays within 10% of its initial position."""
    # H=64, f=0.5, M=1 (tau_upper = 0.5 + 1/6)
    alpha, phi_contrast = _run_cell(
        ny=66, half=32, tau_upper=0.5 + 1.0 / 6.0, steps=2000, G_12=-1.5
    )
    frac = (_interface_crossing(alpha) - 0.5) / 64.0
    # Interface should be near 0.5 (within 10%)
    assert abs(frac - 0.5) < 0.05, f"interface drifted to {frac:.4f} (expected ~0.5)"
    # Stratification must be maintained
    assert phi_contrast > 0.5, f"stratification lost (phi_contrast={phi_contrast:.3f})"


def test_first_crossing_mistakes_wall_layer_for_bulk_interface():
    alpha, phi_contrast = _run_cell(
        ny=66, half=32, tau_upper=0.5 + 1.0 / 6.0, steps=2000, G_12=-2.5
    )
    historical_frac = (_first_crossing(alpha) - 0.5) / 64.0
    bulk_frac = (_interface_crossing(alpha) - 0.5) / 64.0
    assert historical_frac < 0.1
    assert abs(bulk_frac - 0.5) < 0.05
    assert phi_contrast > 0.5
