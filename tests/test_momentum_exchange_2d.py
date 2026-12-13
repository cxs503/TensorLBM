"""Regression tests for the 2-D (D2Q9) momentum-exchange force estimators.

Background
----------
``tensorlbm.boundaries.compute_obstacle_forces`` computes the drag with the
*sum* form

    F = 2 * sum_{x_solid} sum_i c_i f_i(x_solid)

i.e. it also counts the **solid->solid ("interior") links**, whose populations
are fictitious and whose momentum exchange is internal to the body.  On a flat
wall those interior terms cancel pairwise, so the sum form is exact there; on a
*curved* staircase body (a cylinder) they do not cancel and the measured drag
is biased low -- 30-40 % low for the 2-D cylinder of
``benchmarks/LBM-CYL-DRAG-RE100`` (measured in this repository).

The link-restricted *wet-node* form

    F = 2 * sum_{fluid->solid links} c_q f_q(x_solid)

is the momentum the half-way bounce-back actually hands to the wall.  It is
the form validated against the closed-form Stokes drag of a sphere in
``benchmarks/LBM-SPHERE-CREEP-OSEEN`` (wet-node 240.3 vs the exact 240, while
the sum form gives 109.1), and it is cross-checked at steady state by the
independent *pair* estimator (the discrete momentum-budget identity).

These tests lock that behaviour in:

* the wet-node force is exactly zero on a free-stream equilibrium state with a
  body at rest (no fictitious starting impulse);
* on a cylinder at steady state the wet-node and the pair estimator agree,
  while the legacy sum estimator does not (the defect);
* the wet-node force reproduces the *analytic* wall shear of a Poiseuille
  flow (absolute accuracy of the 2-D implementation, not only consistency).
"""

from __future__ import annotations

import torch

from tensorlbm.boundaries import compute_obstacle_forces
from tensorlbm.d2q9 import equilibrium
from tensorlbm.momentum_exchange import (
    momentum_exchange_pair_2d,
    momentum_exchange_wet_node_2d,
)
from tensorlbm.solver import collide_bgk, stream

U_IN = 0.05


def _circle_mask(nx: int, ny: int, cx: float, cy: float, r: float) -> torch.Tensor:
    xx = torch.arange(nx).view(1, -1).float()
    yy = torch.arange(ny).view(-1, 1).float()
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2


def test_wet_node_zero_on_free_stream_equilibrium_with_rest_body():
    """No force may be reported before the flow starts (body at rest equilibrium)."""
    nx, ny = 24, 16
    rho = torch.ones((ny, nx))
    f = equilibrium(rho, torch.full_like(rho, U_IN), torch.zeros_like(rho))
    solid = _circle_mask(nx, ny, 8.0, 8.0, 3.0)
    f = torch.where(
        solid.unsqueeze(0), equilibrium(rho, torch.zeros_like(rho), torch.zeros_like(rho)), f
    )

    fx, fy = momentum_exchange_wet_node_2d(f, solid)
    assert fx == 0.0
    assert fy == 0.0


def test_wet_node_agrees_with_pair_estimator_on_cylinder():
    """At steady state the two independent estimators must agree on a cylinder."""
    nx, ny = 160, 80
    d, re = 8.0, 20.0
    nu = U_IN * d / re
    tau = 0.5 + 3.0 * nu
    solid = _circle_mask(nx, ny, 40.0, ny / 2.0, d / 2.0)

    rho = torch.ones((ny, nx))
    f = equilibrium(rho, torch.full_like(rho, U_IN), torch.zeros_like(rho))
    f = torch.where(
        solid.unsqueeze(0), equilibrium(rho, torch.zeros_like(rho), torch.zeros_like(rho)), f
    )

    fx_wet = fx_pair = fx_legacy = 0.0
    for _ in range(1500):
        f = collide_bgk(f, tau)
        f = stream(f)
        fx_wet, _ = momentum_exchange_wet_node_2d(f, solid)
        fx_pair, _ = momentum_exchange_pair_2d(f, solid)
        fx_legacy, _ = compute_obstacle_forces(f, solid)
        f = torch.where(solid.unsqueeze(0), f[torch.tensor([0, 3, 4, 1, 2, 7, 8, 5, 6])], f)

    assert fx_wet > 0.0, "drag must be positive (downstream) for a cylinder in a +x flow"
    rel_wet_pair = abs(fx_wet - fx_pair) / abs(fx_wet)
    assert rel_wet_pair < 0.05, (
        f"wet-node and pair estimators must agree at steady state "
        f"(wet={fx_wet:.6g}, pair={fx_pair:.6g}, rel={rel_wet_pair:.3%})"
    )
    rel_legacy = abs(fx_legacy - fx_wet) / abs(fx_wet)
    assert rel_legacy > 0.05, (
        "the legacy sum estimator is expected to be biased low on a curved body; "
        f"if it now matches the wet-node estimator (rel={rel_legacy:.3%}) the "
        "regression this test guards has been silently reverted"
    )


def test_wet_node_reproduces_analytic_poiseuille_wall_shear():
    """Absolute check: the wall shear of a Poiseuille flow is known analytically.

    A constant body force ``g`` in a channel of height ``H`` gives
    ``u_max = g H^2 / (8 nu)`` and a wall shear ``tau_w = rho g H / 2``; the
    force on the bottom wall is ``tau_w`` per unit wall length.
    """
    nx, ny = 40, 20
    h_cells = 16  # fluid rows 2..17
    g = 1.0e-5
    nu = 0.02
    tau = 0.5 + 3.0 * nu
    rho = torch.ones((ny, nx))

    bottom = torch.zeros((ny, nx), dtype=torch.bool)
    bottom[0:2, :] = True
    top = torch.zeros((ny, nx), dtype=torch.bool)
    top[ny - 2 : ny, :] = True
    solid = bottom | top

    f = equilibrium(rho, torch.zeros_like(rho), torch.zeros_like(rho))
    # Guo body force in +x: f_i += 3 w_i (F . c_i)
    w = torch.tensor([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
    cx = torch.tensor([0.0, 1.0, 0.0, -1.0, 0.0, 1.0, -1.0, -1.0, 1.0])
    forcing = (3.0 * w * (g * cx)).view(9, 1, 1)

    for _ in range(4000):
        f = collide_bgk(f, tau)
        f = f + forcing
        f = stream(f)
        f = torch.where(solid.unsqueeze(0), f[torch.tensor([0, 3, 4, 1, 2, 7, 8, 5, 6])], f)

    fx_wall, _ = momentum_exchange_wet_node_2d(f, bottom)
    tau_wall = 0.5 * g * h_cells  # rho = 1, nu cancels: mu * du/dy = rho g H / 2
    expect = tau_wall * nx
    rel = abs(fx_wall - expect) / expect
    assert rel < 0.05, f"wall shear off by {rel:.2%} (got {fx_wall:.6g}, expected {expect:.6g})"

    # the fluid must actually be in the Poiseuille regime (sanity on the driver)
    ux = (f * torch.tensor([0.0, 1, 0, -1, 0, 1, -1, -1, 1]).view(9, 1, 1)).sum(0) / f.sum(0)
    u_max = float(ux[2:18, nx // 2].max())
    u_max_expect = g * h_cells**2 / (8.0 * nu)
    assert abs(u_max - u_max_expect) / u_max_expect < 0.05, (
        f"channel did not reach the Poiseuille profile (u_max={u_max:.6g}, "
        f"expected {u_max_expect:.6g})"
    )


def test_wet_node_rejects_non_d2q9_tensor():
    f = torch.zeros(19, 4, 4, 4)
    solid = torch.zeros(4, 4, 4, dtype=torch.bool)
    try:
        momentum_exchange_wet_node_2d(f, solid)
    except ValueError as exc:
        assert "D2Q9" in str(exc)
    else:  # pragma: no cover - the call must raise
        raise AssertionError("expected a ValueError for a non-D2Q9 tensor")
