"""Regression test for the MCMP stratified-Poiseuille interface measurement fix.

Benchmark anchor: ``BENCH-LBM-MCMP-POISEUILLE`` (R2, m30524).

Two defects were fixed in R2:

1. **``_interface_crossing`` (run_sweep.py)** -- the historical "first
   alpha=0.5 crossing" is unreliable for the SC two-component model: the SC
   wall force creates an artificial density-depletion layer on the first
   fluid row (a spurious ``alpha < 0.5`` dip next to the wall), so the first
   crossing can sit at the wall instead of at the physical interface.  The
   fix locates the *steepest* ``alpha`` transition in the fluid bulk (rows
   1..ny-2), which is the tanh centre of the physical interface.

2. **Benchmark case settings (run.py)** -- ``wall_mode="mirror"`` (neutral
   wetting, no artificial O(|G_12| rho^2) SC wall force), ``G_12=-2.5`` (the
   spec value; R1's ``-1.5`` is too weak and lets the interface collapse),
   and ``half = f*H + 0.5`` (float tanh centre so the interface is placed
   exactly at the target fraction ``f`` of the effective height ``H=ny-2``).

The first test is a pure unit test of the measurement fix (fails on the old
"first crossing" logic, passes on the steepest-bulk logic).  The second is a
short end-to-end run through the corrected benchmark path that verifies the
interface stays within the 5% gate.
"""

from __future__ import annotations

import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, REPO_ROOT)

from benchmarks.verified.mcmp_stratified_poiseuille.run_sweep import (  # noqa: E402
    _interface_crossing,
    run_case,
)
from benchmarks.verified.mcmp_stratified_poiseuille.analytic import CS2  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unit test: _interface_crossing must find the physical (bulk) interface
# ---------------------------------------------------------------------------

def _synthetic_alpha_with_wall_depletion(ny: int, iface: float) -> list[float]:
    """Alpha profile with a wall depletion dip + a physical tanh interface.

    Mimics the SC two-component steady state: the wall row carries a
    mirrored density (alpha ~0.9),875 the first fluid row is depleted by the
    SC wall force (alpha ~0.35), then alpha recovers to ~1 (heavy) before the
    physical interface at ``iface`` transitions to ~0 (light).  The depletion
    dip is a *shallow* feature (gradient ~0.2); the physical interface is the
    *steep* tanh transition (gradient ~0.5), which is what the fixed
    ``_interface_crossing`` must select.
    """
    a = []
    for j in range(ny):
        if j == 0:
            a.append(0.90)          # wall row (mirror fill)
        elif j == 1:
            a.append(0.35)          # depletion dip (SC wall force)
        elif j == 2:
            a.append(0.55)          # recovery (crosses 0.5 -> spurious)
        elif j < iface - 1:
            a.append(1.00)          # heavy bulk
        elif j < iface + 2:
            # steep tanh transition around the physical interface
            t = (j - iface) / 1.0
            a.append(max(0.0, min(1.0, 0.5 * (1.0 - t))))
        else:
            a.append(0.00)          # light bulk
    return a


@pytest.mark.unit
def test_interface_crossing_finds_bulk_not_wall_depletion():
    """The alpha=0.5 crossing must be the physical interface, not the wall dip."""
    ny = 34
    iface = 17.5  # physical interface (row units)
    prof = _synthetic_alpha_with_wall_depletion(ny, iface)
    import torch
    prof_t = torch.tensor(prof, dtype=torch.float32)

    crossing = _interface_crossing(prof_t)
    assert crossing == pytest.approx(iface, abs=0.5), (
        f"_interface_crossing returned {crossing}, expected the physical "
        f"interface at ~{iface}; the wall-depletion dip (rows 0-2) must not "
        f"be selected"
    )
    # The old "first crossing" logic would have returned ~0.5 (the wall dip);
    # the steepest-bulk fix must return the main transition.
    assert crossing > 5.0, "crossing must be in the bulk, not at the wall"


# ---------------------------------------------------------------------------
# 2. End-to-end: corrected benchmark path keeps the interface within 5%
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_corrected_benchmark_interface_stays_within_gate():
    """Short run through the corrected path: interface stays within 5%."""
    ny = 34          # H = 32
    f = 0.5
    half = f * (ny - 2) + 0.5   # 16.5: interface exactly at fraction 0.5
    tau_lower = 1.0
    M = 1
    tau_upper = 0.5 + M * CS2 * (tau_lower - 0.5)

    rec = run_case(
        ny=ny,
        nx=4,
        half=half,
        tau_lower=tau_lower,
        tau_upper=tau_upper,
        G_x=5e-5,
        steps=2000,
        G_12=-2.5,
        u_eq="viscous",
        force_scheme="guo",
        rho_heavy=0.7,
        rho_light=0.3,
        interface_width=3.0,
        mode="two_phase",
        wall_mode="mirror",
        sc_form="standard",
    )

    assert rec["finite"], "run must stay finite"
    assert rec["stratified"], "interface must stay stratified (phi_contrast > 0.5)"

    H_eff = float(ny - 2)
    final_frac = (rec["interface_crossing"] - 0.5) / H_eff
    err = abs(final_frac - f) / f
    assert err < 0.05, (
        f"interface position error {err*100:.2f}% exceeds the 5% gate "
        f"(final_frac={final_frac:.4f}, target {f})"
    )
