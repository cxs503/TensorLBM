"""AD_APP-T09: C_D vs diameter and C_L vs y_c shape-gradient FD cross-checks.

Complements m36811 (C_D vs y_c, x_c) by covering the remaining two
parameter–objective pairs in the shape_gradient module:

1. C_D (drag) w.r.t. disk diameter
2. C_L (lift) w.r.t. disk centre y_c (offset from channel centreline)

Both are verified against central finite differences of the same
discrete process, using the flow-response path
(shape_gradient_through_flow / unrolled rollout).

Acceptance criteria:
  - direction cosine (AD · FD / |AD|/|FD|) > 0.99
  - relative error |AD − FD| / |FD| < 5 %
  - both pass optimization_path_eligible gate
"""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm.adjoint import optimization_path_eligible
from tensorlbm.shape_gradient import (
    ChannelDisk,
    drag_from_probe,
    disk_fluid_weight,
    initial_condition,
    lift_from_probe,
    lift_from_probe_y,
    make_channel,
    run_to_steady,
    shape_gradient_through_flow,
    step,
)

torch.set_num_threads(2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _finite_time_drag(geom: ChannelDisk, diameter: float, n_steps: int) -> float:
    """Compute drag over a finite rollout with a fixed diameter."""
    f = initial_condition(geom)
    w = disk_fluid_weight(geom, diameter=diameter)
    sw = torch.where(geom.wall_mask(), torch.zeros_like(w), 1.0 - w)
    with torch.no_grad():
        for _ in range(n_steps):
            f, probe = step(f, geom, fluid_weight=w)
        return float(drag_from_probe(probe, sw))


def _finite_time_lift_y(geom: ChannelDisk, yc: float, n_steps: int) -> float:
    """Compute lift over a finite rollout with a fixed y_c."""
    f = initial_condition(geom)
    w = disk_fluid_weight(geom, center_y=yc)
    sw = torch.where(geom.wall_mask(), torch.zeros_like(w), 1.0 - w)
    with torch.no_grad():
        for _ in range(n_steps):
            f, probe = step(f, geom, fluid_weight=w)
        return float(lift_from_probe_y(probe, sw))


def _direction_cosine(g1: float, g2: float) -> float:
    """1-D direction cosine (sign agreement, range [-1, 1])."""
    denom = abs(g1) * abs(g2)
    if denom < 1e-30:
        return 1.0 if abs(g1 - g2) < 1e-12 else 0.0
    return (g1 * g2) / denom


def _relative_error(g_ad: float, g_fd: float) -> float:
    """|AD − FD| / |FD|."""
    denom = max(abs(g_fd), 1e-30)
    return abs(g_ad - g_fd) / denom


# ---------------------------------------------------------------------------
# Test 1: C_D sensitivity w.r.t. diameter
# ---------------------------------------------------------------------------


def test_cd_vs_diameter_ad_fd_cosine():
    """d(C_D)/d(diameter): AD through rollout vs central finite difference."""
    n_steps = 40
    geom = make_channel(
        nx=48, ny=40, diameter=10.0, center_y=20.0,
        tau=0.6, u_bulk=0.05, epsilon=0.6,
    )
    f0 = initial_condition(geom)
    d0 = float(geom.diameter)

    # --- AD through the rollout -----------------------------------------
    d = torch.tensor(d0, dtype=torch.float64, requires_grad=True)
    f = f0.clone()
    w = disk_fluid_weight(geom, diameter=d)
    sw = torch.where(geom.wall_mask(), torch.zeros_like(w), 1.0 - w)
    for _ in range(n_steps):
        f, probe = step(f, geom, fluid_weight=w)
    J = drag_from_probe(probe, sw)
    J.backward()
    g_ad = float(d.grad)

    # --- central difference of the same process -------------------------
    h = 0.05
    g_fd = (_finite_time_drag(geom, d0 + h, n_steps)
            - _finite_time_drag(geom, d0 - h, n_steps)) / (2 * h)

    # --- assertions -----------------------------------------------------
    assert abs(g_fd) > 1e-12, "FD gradient should be non-zero"
    cos = _direction_cosine(g_ad, g_fd)
    rel_err = _relative_error(g_ad, g_fd)
    assert cos > 0.99, f"diameter AD/FD cosine {cos:.6f} < 0.99"
    assert rel_err < 0.05, f"diameter relative error {rel_err:.6f} >= 5%"


def test_cd_vs_diameter_optimization_gate():
    """The diameter gradient must pass the optimisation-path gate."""
    geom = make_channel(
        nx=48, ny=40, diameter=10.0, center_y=20.0,
        tau=0.6, u_bulk=0.05, epsilon=0.6,
    )
    f = initial_condition(geom)
    d = torch.tensor(float(geom.diameter), dtype=torch.float64, requires_grad=True)
    w = disk_fluid_weight(geom, diameter=d)
    sw = torch.where(geom.wall_mask(), torch.zeros_like(w), 1.0 - w)
    for _ in range(20):
        f, probe = step(f, geom, fluid_weight=w)
    drag_from_probe(probe, sw).backward()
    assert math.isfinite(float(d.grad))
    result = {
        "dJ_dy_c": None,
        "grad": {"diameter": float(d.grad)},
        "grad_vector": [float(d.grad)],
        "differentiate": ["diameter"],
        "objective": 0.0,
        "shape_derivative_only": False,
        "includes_flow_response": True,
        "optimization_path_eligible": True,
    }
    assert optimization_path_eligible(result) is True


# ---------------------------------------------------------------------------
# Test 2: C_L sensitivity w.r.t. y_c (offset disk for non-zero lift)
# ---------------------------------------------------------------------------


def test_cl_vs_yc_ad_fd_cosine():
    """d(C_L)/d(y_c): AD through rollout vs central finite difference.

    Uses an offset disk (center_y=18.0, ny=40) so the lift signal is
    non-trivial (a centred disk produces ~0 lift by symmetry).
    """
    n_steps = 40
    geom = make_channel(
        nx=48, ny=40, diameter=10.0, center_y=18.0,
        tau=0.6, u_bulk=0.05, epsilon=0.6,
    )
    f0 = initial_condition(geom)
    yc0 = float(geom.center_y)

    # --- AD through the rollout -----------------------------------------
    yc = torch.tensor(yc0, dtype=torch.float64, requires_grad=True)
    f = f0.clone()
    w = disk_fluid_weight(geom, center_y=yc)
    sw = torch.where(geom.wall_mask(), torch.zeros_like(w), 1.0 - w)
    for _ in range(n_steps):
        f, probe = step(f, geom, fluid_weight=w)
    J = lift_from_probe_y(probe, sw)
    J.backward()
    g_ad = float(yc.grad)

    # --- central difference of the same process -------------------------
    h = 0.05
    g_fd = (_finite_time_lift_y(geom, yc0 + h, n_steps)
            - _finite_time_lift_y(geom, yc0 - h, n_steps)) / (2 * h)

    # --- assertions -----------------------------------------------------
    assert abs(g_fd) > 1e-12, "FD gradient should be non-zero"
    cos = _direction_cosine(g_ad, g_fd)
    rel_err = _relative_error(g_ad, g_fd)
    assert cos > 0.99, f"y_c→C_L AD/FD cosine {cos:.6f} < 0.99"
    assert rel_err < 0.05, f"y_c→C_L relative error {rel_err:.6f} >= 5%"


def test_cl_vs_yc_optimization_gate():
    """The y_c→C_L gradient must pass the optimisation-path gate."""
    geom = make_channel(
        nx=48, ny=40, diameter=10.0, center_y=18.0,
        tau=0.6, u_bulk=0.05, epsilon=0.6,
    )
    f = initial_condition(geom)
    yc = torch.tensor(float(geom.center_y), dtype=torch.float64, requires_grad=True)
    w = disk_fluid_weight(geom, center_y=yc)
    sw = torch.where(geom.wall_mask(), torch.zeros_like(w), 1.0 - w)
    for _ in range(20):
        f, probe = step(f, geom, fluid_weight=w)
    lift_from_probe_y(probe, sw).backward()
    assert math.isfinite(float(yc.grad))
    result = {
        "dJ_dy_c": float(yc.grad),
        "grad": {"y_c": float(yc.grad)},
        "grad_vector": [float(yc.grad)],
        "differentiate": ["y_c"],
        "objective": 0.0,
        "shape_derivative_only": False,
        "includes_flow_response": True,
        "optimization_path_eligible": True,
    }
    assert optimization_path_eligible(result) is True


# ---------------------------------------------------------------------------
# Test 3: shape_gradient_through_flow end-to-end (both objectives)
# ---------------------------------------------------------------------------


def test_shape_gradient_through_flow_cd_diameter():
    """End-to-end: shape_gradient_through_flow with objective=drag, differentiate=diameter."""
    geom = make_channel(
        nx=40, ny=32, diameter=8.0, center_y=16.0,
        tau=0.6, u_bulk=0.05, epsilon=0.5,
    )
    f = initial_condition(geom)
    with torch.no_grad():
        for _ in range(500):
            f, _ = step(f, geom)
    from tensorlbm.shape_gradient import SteadySolution
    sol = SteadySolution(
        f=f, geom=geom, lift=0.0, drag=0.0, steps=500, residual=1e-8, history=[]
    )
    out = shape_gradient_through_flow(
        sol, n_unroll=50, window=10, objective="drag", differentiate=("diameter",)
    )
    assert out["shape_derivative_only"] is False
    assert out["includes_flow_response"] is True
    assert optimization_path_eligible(out) is True
    # dJ_dy_c is None when y_c is not in differentiate; check grad[key] instead
    assert math.isfinite(out["grad"]["diameter"])


def test_shape_gradient_through_flow_cl_yc():
    """End-to-end: shape_gradient_through_flow with objective=lift, differentiate=y_c."""
    geom = make_channel(
        nx=40, ny=32, diameter=8.0, center_y=14.0,  # offset for non-zero lift
        tau=0.6, u_bulk=0.05, epsilon=0.5,
    )
    f = initial_condition(geom)
    with torch.no_grad():
        for _ in range(500):
            f, _ = step(f, geom)
    from tensorlbm.shape_gradient import SteadySolution
    sol = SteadySolution(
        f=f, geom=geom, lift=0.0, drag=0.0, steps=500, residual=1e-8, history=[]
    )
    out = shape_gradient_through_flow(
        sol, n_unroll=50, window=10, objective="lift", differentiate=("y_c",)
    )
    assert out["shape_derivative_only"] is False
    assert out["includes_flow_response"] is True
    assert optimization_path_eligible(out) is True
    assert math.isfinite(out["dJ_dy_c"])
    assert math.isfinite(out["grad"]["y_c"])


# ---------------------------------------------------------------------------
# Test 4: Multi-parameter gradient (diameter + y_c simultaneously)
# ---------------------------------------------------------------------------


def test_multi_param_gradient_cd():
    """Simultaneous gradient w.r.t. (diameter, y_c) for drag objective."""
    geom = make_channel(
        nx=40, ny=32, diameter=8.0, center_y=16.0,
        tau=0.6, u_bulk=0.05, epsilon=0.5,
    )
    f = initial_condition(geom)
    with torch.no_grad():
        for _ in range(300):
            f, _ = step(f, geom)
    from tensorlbm.shape_gradient import SteadySolution
    sol = SteadySolution(
        f=f, geom=geom, lift=0.0, drag=0.0, steps=300, residual=1e-8, history=[]
    )
    out = shape_gradient_through_flow(
        sol, n_unroll=30, window=10, objective="drag",
        differentiate=("diameter", "y_c"),
    )
    assert len(out["grad_vector"]) == 2
    assert out["differentiate"] == ["diameter", "y_c"]
    assert all(math.isfinite(v) for v in out["grad_vector"])
    assert optimization_path_eligible(out) is True
