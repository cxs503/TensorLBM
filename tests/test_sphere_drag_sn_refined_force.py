"""Regression test for the LBM-SPHERE-DRAG-SN-REFINED force measurement.

Root cause of the failed round (m31890): the case measured the wall force as
``2 * sum_q c_q f_q`` over ALL solid nodes (interior included).  In a
bounce-back scheme the interior solid nodes carry stale populations, so the
measured force is biased.  The fix measures the force only on the
fluid->solid boundary links (laboratory frame), which is what
``momentum_exchange_wet_node`` (and the case's ``bfl_force_ledger_sparse``)
do.

This test pins the two physical properties that the correct estimator has and
the old naive estimator lacks:

  P1  Zero on the engine's initial state (free-stream equilibrium in the
      fluid, rest equilibrium in the solid) — no spurious force on a uniform
      flow.
  P2  Insensitive to garbage in the interior solid nodes (nodes not adjacent
      to any fluid) — the force is a boundary integral, not a volume sum.

The old naive estimator (implemented inline below for contrast) violates P2:
corrupting the interior solid nodes changes its reading, which is exactly the
defect that produced the wrong Cd in m31890.

Fast and deterministic: 24^3 domain, D=8 sphere, CPU, no I/O.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from tensorlbm.d3q19 import C, equilibrium3d  # noqa: E402
from tensorlbm.momentum_exchange import momentum_exchange_wet_node  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sphere_mask(
    nx: int, ny: int, nz: int, cx: float, cy: float, cz: float, r: float
) -> torch.Tensor:
    """Boolean solid mask (nz, ny, nx): True inside the analytic sphere."""
    x = torch.arange(nx, dtype=torch.float64)
    y = torch.arange(ny, dtype=torch.float64)
    z = torch.arange(nz, dtype=torch.float64)
    xx, yy, zz = torch.meshgrid(x, y, z, indexing="ij")  # (nx, ny, nz)
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2
    solid = (dist2 <= r**2).permute(2, 1, 0).contiguous()  # -> (nz, ny, nx)
    return solid.to(torch.bool)


def _interior_solid(solid: torch.Tensor) -> torch.Tensor:
    """Solid nodes with NO fluid neighbour in any of the 26 directions."""
    nz, ny, nx = solid.shape
    interior = solid.clone()
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                # neighbour in direction (dz,dy,dx) must be solid to stay interior
                shifted = torch.roll(solid, (-dz, -dy, -dx), dims=(0, 1, 2))
                interior = interior & shifted
    return interior


def _initial_state(solid: torch.Tensor, u0: float) -> torch.Tensor:
    """Engine initial state: free-stream equilibrium in fluid, rest in solid."""
    nz, ny, nx = solid.shape
    rho = torch.ones((nz, ny, nx), dtype=torch.float64)
    ux = torch.full((nz, ny, nx), u0, dtype=torch.float64)
    uy = torch.zeros((nz, ny, nx), dtype=torch.float64)
    uz = torch.zeros((nz, ny, nx), dtype=torch.float64)
    ux[solid] = 0.0  # solid at rest
    f = equilibrium3d(rho, ux, uy, uz)
    return f.to(torch.float32)


def _naive_force_all_solid(f: torch.Tensor, solid: torch.Tensor) -> tuple[float, float, float]:
    """The OLD (defective) estimator from m31890: 2*sum_q c_q f_q over ALL solid nodes."""
    c = C.to(f.device).float()  # (19, 3)
    f_solid = f * solid.unsqueeze(0)
    fx = float((f_solid * c[:, 0].view(19, 1, 1, 1)).sum()) * 2.0
    fy = float((f_solid * c[:, 1].view(19, 1, 1, 1)).sum()) * 2.0
    fz = float((f_solid * c[:, 2].view(19, 1, 1, 1)).sum()) * 2.0
    return fx, fy, fz


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def geom():
    nx = ny = nz = 24
    r = 4.0
    solid = _sphere_mask(nx, ny, nz, (nx - 1) / 2.0, (ny - 1) / 2.0, (nz - 1) / 2.0, r)
    interior = _interior_solid(solid)
    assert int(solid.sum()) > 0, "sphere mask is empty"
    assert int(interior.sum()) > 0, "no interior solid nodes (test needs a thick sphere)"
    return {"solid": solid, "interior": interior, "u0": 0.05}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_p1_zero_force_on_initial_state(geom):
    """P1: correct estimator gives ~0 force on the engine's initial state."""
    f = _initial_state(geom["solid"], geom["u0"])
    fx, fy, fz = momentum_exchange_wet_node(f, geom["solid"])
    # No spurious force on a uniform flow (pairwise cancellation).
    assert abs(fx) < 1e-4, f"spurious fx={fx} on initial state"
    assert abs(fy) < 1e-4, f"spurious fy={fy} on initial state"
    assert abs(fz) < 1e-4, f"spurious fz={fz} on initial state"


def test_p2_insensitive_to_interior_garbage(geom):
    """P2: correct estimator is unchanged by garbage in interior solid nodes."""
    f = _initial_state(geom["solid"], geom["u0"])
    fx0, fy0, fz0 = momentum_exchange_wet_node(f, geom["solid"])

    # Corrupt the interior solid nodes with a population that carries net
    # momentum (free-stream equilibrium at U0=0.5) — the kind of stale,
    # non-isotropic field a bounce-back interior would carry.
    f_garbage = f.clone()
    nz, ny, nx = geom["solid"].shape
    feq = equilibrium3d(
        torch.ones((nz, ny, nx)),
        torch.full((nz, ny, nx), 0.5),
        torch.zeros((nz, ny, nx)),
        torch.zeros((nz, ny, nx)),
    ).to(f.dtype)
    interior = geom["interior"].unsqueeze(0)  # (1, nz, ny, nx)
    f_garbage[interior.expand_as(f_garbage)] = feq[interior.expand_as(feq)]

    fx1, fy1, fz1 = momentum_exchange_wet_node(f_garbage, geom["solid"])
    assert abs(fx1 - fx0) < 1e-4, f"fx changed by interior garbage: {fx0} -> {fx1}"
    assert abs(fy1 - fy0) < 1e-4, f"fy changed by interior garbage: {fy0} -> {fy1}"
    assert abs(fz1 - fz0) < 1e-4, f"fz changed by interior garbage: {fz0} -> {fz1}"


def test_old_naive_estimator_violates_p2(geom):
    """Contrast: the OLD naive estimator (all solid nodes) IS changed by
    interior garbage — documenting the m31890 defect."""
    f = _initial_state(geom["solid"], geom["u0"])
    fx0, fy0, fz0 = _naive_force_all_solid(f, geom["solid"])

    f_garbage = f.clone()
    nz, ny, nx = geom["solid"].shape
    feq = equilibrium3d(
        torch.ones((nz, ny, nx)),
        torch.full((nz, ny, nx), 0.5),
        torch.zeros((nz, ny, nx)),
        torch.zeros((nz, ny, nx)),
    ).to(f.dtype)
    interior = geom["interior"].unsqueeze(0)
    f_garbage[interior.expand_as(f_garbage)] = feq[interior.expand_as(feq)]

    fx1, fy1, fz1 = _naive_force_all_solid(f_garbage, geom["solid"])
    # The naive estimator sums over all solid nodes, so interior garbage leaks in.
    delta = max(abs(fx1 - fx0), abs(fy1 - fy0), abs(fz1 - fz0))
    assert delta > 1.0, (
        f"naive estimator unexpectedly insensitive to interior garbage (delta={delta}); "
        "the test's defect model no longer matches the old implementation"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
