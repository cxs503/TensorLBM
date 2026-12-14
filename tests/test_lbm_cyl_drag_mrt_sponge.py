"""Regression test for the LBM-CYL-DRAG-RE100 MRT+sponge fix (m32166).

The historical failure mode (m31985 / m32118) was a numerical instability of
the D2Q9 BGK cylinder at Re=100 on the loong64 cluster: the full 96000-step
run went NaN at step 6162 and later aborted with a glibc heap error
(``free(): corrupted unsorted chunks``), so the benchmark could not complete.
The fix (this mission) switches the benchmark to the D2Q9 **MRT** collision
(separate relaxation rates for the non-hydrodynamic moments, more stable at
high Re) and adds a downstream **viscous sponge** (5D) that absorbs the wake
before it reaches the outlet.

This test pins the fix:

1. The case config must use MRT + sponge — a regression to the unstable
   BGK/no-sponge config is caught by the config assertion.
2. A short MRT + sponge cylinder run must stay **finite** (no NaN) and give a
   positive, physically-plausible drag — the stability the full benchmark
   relies on.

Run:  ``python -m pytest tests/test_lbm_cyl_drag_mrt_sponge.py -q``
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
    make_sponge_strength,
)
from tensorlbm.d2q9 import equilibrium
from tensorlbm.momentum_exchange import (
    fluid_solid_link_index_2d,
    momentum_exchange_wet_node_2d,
)
from tensorlbm.solver import collide_mrt, stream

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _cylinder_mask(nx: int, ny: int, cx: float, cy: float, r: float) -> torch.Tensor:
    xx = torch.arange(nx, device=DEV).view(1, -1).float()
    yy = torch.arange(ny, device=DEV).view(-1, 1).float()
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2


def _run_mrt_sponge_short(nx, ny, cx, cy, r, u_in, nu, steps, sponge_d):
    """Main-runner scheme with MRT + sponge: collide (MRT, cell-wise tau via
    the sponge) -> stream -> force (post-stream, pre-bounce-back) ->
    far_field_bc_2d (BC + bounce-back).  Returns (fx_std, finite) at the final
    step."""
    tau = 0.5 + 3.0 * nu
    mask = _cylinder_mask(nx, ny, cx, cy, r)
    link_index = fluid_solid_link_index_2d(mask)
    # downstream viscous sponge (same construction as the benchmark runner);
    # the sponge is placed at the outlet, downstream of the cylinder
    width = int(sponge_d * r * 2.0)  # sponge_d in diameters
    sigma = make_sponge_strength(ny, nx, nx - width, width, power=2.0, device=DEV)
    tau_field = tau * (1.0 + 10.0 * sigma)
    rho0 = torch.ones((ny, nx), device=DEV)
    f = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))
    f_rest = equilibrium(rho0, torch.zeros_like(rho0), torch.zeros_like(rho0))
    f = torch.where(mask.unsqueeze(0), f_rest, f)
    fx_std = 0.0
    for _ in range(steps):
        f = collide_mrt(f, tau, tau_field=tau_field)
        f = stream(f)
        sx, _ = compute_obstacle_forces(f, mask)
        f = far_field_bc_2d(f, u_in, mask)
        fx_std = float(sx.item())
        if not bool(torch.isfinite(f).all().item()):
            return fx_std, False
    return fx_std, True


def test_case_config_uses_mrt_and_sponge():
    """The benchmark case must use the MRT collision + downstream sponge (the
    fix for the BGK instability).  A regression to the unstable BGK/no-sponge
    config is caught here."""
    case_path = (
        Path(__file__).resolve().parent.parent / "benchmarks" / "LBM-CYL-DRAG-RE100" / "case.json"
    )
    case = json.loads(case_path.read_text())
    p = case["params"]
    assert str(p.get("collision", "")).lower() == "mrt", (
        f"case collision must be 'mrt' (the stability fix), got {p.get('collision')!r}"
    )
    assert float(p.get("sponge_D", 0.0)) > 0.0, (
        "case must enable the downstream viscous sponge (sponge_D > 0)"
    )
    # the physics anchor is unchanged
    assert abs(float(p["Re"]) - 100.0) < 1e-9, f"Re must be 100, got {p['Re']}"
    assert int(p["D"]) == 32, f"D must be 32, got {p['D']}"
    u_in = float(p["u_in"])
    ma = u_in / math.sqrt(1.0 / 3.0)
    assert ma < 0.3, f"lattice Mach number Ma = {ma:.3f} must stay < 0.3"


def test_mrt_sponge_cylinder_stays_finite():
    """A short MRT + sponge cylinder run (the benchmark's collision + sponge
    scheme) must stay finite (no NaN) and give a positive, physically-plausible
    drag.  This is the stability the full 96000-step benchmark relies on."""
    nx, ny, D = 96, 64, 16
    u_in, nu = 0.05, 0.008  # Re = u_in*D/nu = 100, Ma = 0.087
    # sponge_d = 1.0 (one diameter at the outlet): the small test domain
    # (6D x 4D) cannot host the benchmark's 5D sponge without it reaching
    # back to the cylinder; the mechanism (cell-wise tau via the sponge) is
    # what is being pinned here.
    fx_std, finite = _run_mrt_sponge_short(
        nx, ny, nx * 0.25, ny / 2.0, D / 2.0, u_in, nu, 120, sponge_d=1.0
    )
    assert finite, "MRT + sponge cylinder run went non-finite (NaN)"
    assert math.isfinite(fx_std), f"drag must be finite, got {fx_std}"
    q_dyn = 0.5 * u_in * u_in * D
    cd_std = fx_std / q_dyn
    assert cd_std > 0.0, f"drag must be positive, got {cd_std:.4g}"
    # physically-plausible band for the developing regime (Re=100 cylinder,
    # small 6D x 4D box with 25% blockage -> Cd is elevated vs the free-stream
    # 1.38, but must stay O(1-5))
    assert 0.5 < cd_std < 6.0, f"Cd = {cd_std:.4g} outside the plausible band"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
