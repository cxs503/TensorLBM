"""Regression test: LBM-MCMP-POISEUILLE-REFINED spurious-current gate (R3, m31536).

The R2 verdict (m31523) was honest FAIL: the Shan-Chen two-component (SC-MCMP)
pseudopotential model's spurious current is 41x over the 0.005 band
(``max|u_y,mix|/max|u_x,mix| = 0.2049``) while the interface position, advection
and flow-rate gates all pass.  The R4/R5 work on the ``GAP-LBM-MCMP-POISEUILLE``
ledger (``docs/MCMP_STRATIFIED_POISEUILLE_R4.md`` \u00a76,
``R5_FREE_ENERGY_SELECTION.md``) selected the **free-energy binary model**
(Swift et al. 1996, ``tensorlbm.phasefield.free_energy_closed_channel``) as the
migration target: its pressure tensor is *consistent* with the free energy, so
the flat interface is in mechanical equilibrium and the spurious current decays
to the round-off floor (R5: 1e-9 in float64).

This test pins the R3 migration:

1. **the case is scored on the free-energy model** -- ``case.json``'s ``model``
   section must name the free-energy solver (this is the assertion that fails if
   the case is reverted to the SC-MCMP pseudopotential model);
2. **the spurious-current gate passes** -- a short (5000-step) free-energy run at
   the benchmark geometry/forcing must keep ``max|u_y|/max|u_x|`` below the
   predeclared 0.005 band (the SC-MCMP model at the same horizon is 0.29, i.e.
   58x over);
3. **the interface does not drift** -- ``y_int`` stays at the seeded fraction
   ``f = 0.5`` of the effective height (the SC-MCMP interface wanders by
   \u00b10.03 in the fraction).

The test is kept short (5000 steps, ~15 s) so it runs in CI; the full 30000-step
benchmark (``benchmake/LBM-MCMP-POISEUILLE-REFINED/run.py``) scores the tight
gates and writes the verdict JSON.
"""

from __future__ import annotations

import json
import math
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))

import torch  # noqa: E402

from tensorlbm.phasefield.free_energy_closed_channel import (  # noqa: E402
    ClosedChannelConfig,
    FreeEnergyClosedChannel,
)

CASE = os.path.join(_ROOT, "benchmarks", "LBM-MCMP-POISEUILLE-REFINED", "case.json")
NY, NX = 33, 4
H = float(NY - 2)
F = 0.5
HALF = F * H + 0.5  # 16.0
GX = 5e-5
STEPS = 5000
SPURIOUS_BAND = 0.005


def _make_channel() -> FreeEnergyClosedChannel:
    """Benchmark-configuration free-energy channel (matched interface width)."""
    tanh_10_90 = 2.0 * math.atanh(0.8)
    xi_target = 4.645 / tanh_10_90
    kappa = 0.5 * 0.1 * xi_target**2
    cfg = ClosedChannelConfig(
        ny=NY,
        nx=NX,
        A=0.1,
        kappa=kappa,
        Gamma=0.05,
        tau_f=0.875,
        tau_phi=2.0,
        G_x=GX,
        dtype=torch.float64,
    )
    ch = FreeEnergyClosedChannel(cfg)
    ch.init_stratified(y0=HALF)
    return ch


def _measure(ch: FreeEnergyClosedChannel) -> dict:
    rho, ux, uy, phi = ch.macroscopic()
    a = 0.5 * (phi + 1.0)
    a_row = a.mean(dim=1).tolist()
    best_j, best_g = None, -1.0
    for j in range(1, len(a_row) - 2):
        if (a_row[j] - 0.5) * (a_row[j + 1] - 0.5) <= 0 and a_row[j] != a_row[j + 1]:
            g = abs(a_row[j + 1] - a_row[j])
            if g > best_g:
                best_g, best_j = g, j
    y_int = (
        (best_j + (0.5 - a_row[best_j]) / (a_row[best_j + 1] - a_row[best_j]))
        if best_j is not None
        else float("nan")
    )
    f_final = (y_int - 0.5) / H
    u_max = float(ux[1:-1].abs().max())
    uy_max = float(uy[1:-1].abs().max())
    ratio = uy_max / u_max if u_max > 1e-30 else float("inf")
    finite = bool(torch.isfinite(ch.f).all() and torch.isfinite(ch.g).all())
    return dict(finite=finite, f_final=f_final, spurious_ratio=ratio, u_max=u_max)


def test_case_is_scored_on_free_energy():
    """The case.json must name the free-energy solver (R3 migration)."""
    with open(CASE) as fh:
        case = json.load(fh)
    solver = case["model"]["solver_path"]
    assert "free_energy" in solver, (
        f"case.json model.solver_path={solver!r} does not name the free-energy "
        "solver -- the R3 migration (SC-MCMP -> free-energy) has been reverted"
    )
    assert case["params"]["free_energy"]["tau_f"] == pytest.approx(0.5 + 0.375)


def test_spurious_current_gate_passes():
    """The free-energy model keeps max|u_y|/max|u_x| below the 0.005 band."""
    ch = _make_channel()
    for _ in range(STEPS):
        ch.step()
    m = _measure(ch)
    assert m["finite"], "populations diverged (non-finite)"
    assert m["spurious_ratio"] < SPURIOUS_BAND, (
        f"spurious ratio {m['spurious_ratio']:.4f} >= {SPURIOUS_BAND} -- "
        "the free-energy migration does not hold (SC-MCMP at this horizon is 0.29)"
    )


def test_interface_stays_at_seeded_fraction():
    """The interface does not drift from f = 0.5 of the effective height."""
    ch = _make_channel()
    for _ in range(STEPS):
        ch.step()
    m = _measure(ch)
    assert m["finite"], "populations diverged (non-finite)"
    assert abs(m["f_final"] - F) < 0.05 * F, (
        f"interface drifted: f_final={m['f_final']:.4f} (seeded {F})"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
