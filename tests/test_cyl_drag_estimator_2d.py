"""2-D cylinder drag-estimator regression test (LBM-CYL-DRAG-RE100 fix).

The historical failure mode (m31892, Cd = 3.99 vs ref 1.38, +189 %) had two
causes: (a) the lattice inlet velocity was too high (Ma = 0.54 > 0.3), and
(b) the case runner's primary drag estimator was the link-restricted
"ideal-reversal" (wet-node) form, which overcounts once the solid cells take
part in the collision (the main runner collides *all* cells, solid included,
so the identity ``f_opp(x_f) = f_q(x_s)`` no longer holds).

This test pins the 2-D estimator behaviour on a small cylinder so that a
regression to the overcounting estimator (or to an unstable Ma) is caught:

1. The standard Ladd sum (``compute_obstacle_forces``) and the link-restricted
   wet-node form must *differ* on a curved (staircase) body — the standard
   includes the solid->solid interior links, the wet-node does not.  On a flat
   wall they would agree, so the cylinder is the discriminating geometry.
2. The standard sum must give a positive, finite drag (the physical direction)
   and must be *smaller* than the wet-node overcount in the developing
   (pre-steady) regime, consistent with the free-stream diagnostics
   (Re=100 transient: standard 1.57 vs wet-node 2.55; Re=20: 2.37 vs 3.28).
3. The case config must keep the lattice Mach number below the LBM accuracy
   limit (Ma < 0.3); the historical Ma = 0.54 config is the instability that
   produced the +189 % Cd.

Run:  python -m pytest tests/test_cyl_drag_estimator_2d.py -q
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from tensorlbm.boundary.boundaries import (
    compute_obstacle_forces,
    far_field_bc_2d,
)
from tensorlbm.d2q9 import equilibrium
from tensorlbm.momentum_exchange import (
    fluid_solid_link_index_2d,
    momentum_exchange_wet_node_2d,
)
from tensorlbm.solver import collide_bgk, stream

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _cylinder_mask(nx: int, ny: int, cx: float, cy: float, r: float) -> torch.Tensor:
    xx = torch.arange(nx, device=DEV).view(1, -1).float()
    yy = torch.arange(ny, device=DEV).view(-1, 1).float()
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2


def _run_short(nx, ny, cx, cy, r, u_in, nu, steps):
    """Main-runner scheme: collide ALL cells (solid included) -> stream ->
    force (post-stream, pre-bounce-back) -> far_field_bc_2d (BC + bounce-back).
    Returns (fx_std, fx_wet) at the final step."""
    tau = 0.5 + 3.0 * nu
    mask = _cylinder_mask(nx, ny, cx, cy, r)
    link_index = fluid_solid_link_index_2d(mask)
    rho0 = torch.ones((ny, nx), device=DEV)
    f = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))
    f_rest = equilibrium(rho0, torch.zeros_like(rho0), torch.zeros_like(rho0))
    f = torch.where(mask.unsqueeze(0), f_rest, f)
    fx_std = fx_wet = 0.0
    for _ in range(steps):
        f = collide_bgk(f, tau)
        f = stream(f)
        sx, _ = compute_obstacle_forces(f, mask)
        wx, _ = momentum_exchange_wet_node_2d(f, mask, link_index=link_index)
        f = far_field_bc_2d(f, u_in, mask)
        fx_std, fx_wet = float(sx.item()), float(wx)
    return fx_std, fx_wet


def test_estimators_differ_on_curved_body():
    """The standard Ladd sum and the link-restricted wet-node form must differ
    on a curved (staircase) cylinder: the standard counts the solid->solid
    interior links, the wet-node does not.  (On a flat wall they would agree,
    so the cylinder is the discriminating geometry.)"""
    nx, ny, D = 96, 64, 16
    u_in, nu = 0.05, 0.008  # Re = u_in*D/nu = 100, Ma = 0.087
    fx_std, fx_wet = _run_short(nx, ny, nx * 0.25, ny / 2.0, D / 2.0, u_in, nu, 60)
    # both finite
    assert math.isfinite(fx_std) and math.isfinite(fx_wet)
    # they must differ (interior links) — a relative gap, not an absolute one
    gap = abs(fx_std - fx_wet) / max(abs(fx_wet), 1e-12)
    assert gap > 0.05, (
        f"standard ({fx_std:.4g}) and wet-node ({fx_wet:.4g}) should differ by "
        f">5 % on a curved body (interior solid->solid links), got {gap:.3g}"
    )


def test_standard_drag_positive_and_below_wet_node():
    """In the developing (pre-steady) regime the standard sum must give a
    positive, finite drag and must be *smaller* than the wet-node overcount,
    consistent with the free-stream diagnostics (Re=100 transient: standard
    1.57 vs wet-node 2.55; Re=20: 2.37 vs 3.28)."""
    nx, ny, D = 96, 64, 16
    u_in, nu = 0.05, 0.008  # Re = 100, Ma = 0.087
    fx_std, fx_wet = _run_short(nx, ny, nx * 0.25, ny / 2.0, D / 2.0, u_in, nu, 120)
    q_dyn = 0.5 * u_in * u_in * D
    cd_std = fx_std / q_dyn
    cd_wet = fx_wet / q_dyn
    assert cd_std > 0.0, f"standard drag must be positive, got {cd_std:.4g}"
    assert math.isfinite(cd_std)
    # the standard must be the smaller (less overcounting) estimator
    assert cd_std < cd_wet, (
        f"standard Cd ({cd_std:.4g}) should be below the wet-node overcount "
        f"({cd_wet:.4g}) in the developing regime"
    )


def test_case_config_mach_number_below_limit():
    """The case config must keep the lattice Mach number below the LBM
    accuracy limit (Ma < 0.3).  The historical Ma = 0.54 config (u_in=0.3125,
    nu=0.1, D=32) is the instability that produced the +189 % Cd."""
    case_path = (
        Path(__file__).resolve().parent.parent
        / "benchmarks" / "LBM-CYL-DRAG-RE100" / "case.json"
    )
    case = json.loads(case_path.read_text())
    p = case["params"]
    u_in = float(p["u_in"])
    D = int(p["D"])
    re = float(p["Re"])
    nu = u_in * D / re
    ma = u_in / math.sqrt(1.0 / 3.0)
    assert ma < 0.3, (
        f"lattice Mach number Ma = {ma:.3f} exceeds the LBM accuracy limit "
        f"(0.3); the historical Ma = 0.54 config was unstable"
    )
    # and the Reynolds number must be the target
    assert abs(re - 100.0) < 1e-9, f"Re must be 100, got {re}"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
