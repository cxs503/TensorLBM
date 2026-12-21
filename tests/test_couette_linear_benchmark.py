"""Regression test for LBM-COUPETTE-LINEAR (Plane Couette flow, D2Q9).

R1 (mission 33583) FAILED: the hand-rolled ``apply_bounce_back_velocity_shift``
in ``benchmarks/LBM-COUPETTE-LINEAR/run.py`` had an inverted incoming/outgoing
direction map, producing an antisymmetric velocity profile (bottom negative,
top positive) instead of the linear ``u(y) = U_lid * (y - 0.5) / H``.  This
test pins the corrected pre-streaming half-way bounce-back (Ladd 1994
moving-wall injection, same scheme as the repo-validated
``benchmarks/verified/couette_2d/run.py``):

* ``test_couette_profile_is_linear`` — the corrected solver reproduces the
  linear profile to < 2 % (the predeclared benchmark tolerance);
* ``test_old_buggy_map_is_antisymmetric`` — the R1 buggy direction map is
  documented as a regression: it produces an antisymmetric profile, so a
  silent re-introduction of the swap is caught.

Run: PYTHONPATH=src pytest -q tests/test_couette_linear_benchmark.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tensorlbm.d2q9 import C, W, OPPOSITE, equilibrium, macroscopic  # noqa: E402
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

CS2 = 1.0 / 3.0
DEVICE = torch.device("cpu")


def _moving_wall_bounce_back(
    f_pre: torch.Tensor,
    f: torch.Tensor,
    wall: torch.Tensor,
    u_wall: torch.Tensor,
) -> torch.Tensor:
    """Correct pre-streaming half-way bounce-back (Ladd 1994 injection)."""
    opp = OPPOSITE.to(f.device)
    c = C.to(f.device)
    w = W.to(f.device)
    f_new = torch.where(wall.unsqueeze(0), f_pre[opp], f)
    rho_w = torch.clamp(f_pre.sum(dim=0), min=1e-12)
    cu = c[:, 0].view(9, 1, 1) * u_wall.unsqueeze(0)
    injection = (2.0 * w.view(9, 1, 1) * rho_w.unsqueeze(0) * cu) / CS2
    return f_new + injection * wall.unsqueeze(0)


def _run_couette(ny: int, nx: int, U_lid: float, tau: float, steps: int) -> np.ndarray:
    """Run Couette flow with the corrected boundary condition; return u(y).

    Uses the analytic linear ramp as the initial condition (shortens the
    diffusive transient; the steady state is unique) and time-averages the
    profile over the last 200 steps — same protocol as the validated
    ``benchmarks/verified/couette_2d/run.py``.
    """
    H = ny - 2
    wall = torch.zeros(ny, nx, dtype=torch.bool, device=DEVICE)
    wall[0, :] = True
    wall[-1, :] = True
    u_wall = torch.zeros(ny, nx, dtype=torch.float32, device=DEVICE)
    u_wall[-1, :] = U_lid

    yy = torch.arange(ny, device=DEVICE, dtype=torch.float32)
    u0 = torch.clamp(U_lid * (yy - 0.5) / H, min=0.0, max=U_lid).view(ny, 1).expand(ny, nx).clone()
    u0[0, :] = 0.0
    u0[-1, :] = 0.0
    f = equilibrium(
        torch.ones((ny, nx), device=DEVICE, dtype=torch.float32),
        u0,
        torch.zeros((ny, nx), device=DEVICE, dtype=torch.float32),
    )

    for _ in range(steps):
        f_pre = f.clone()
        f = collide_bgk(f, tau)
        f = _moving_wall_bounce_back(f_pre, f, wall, u_wall)
        f = stream(f)

    # Time-average over the last 200 steps
    prof_acc = torch.zeros(ny, device=DEVICE, dtype=torch.float64)
    for _ in range(200):
        f_pre = f.clone()
        f = collide_bgk(f, tau)
        f = _moving_wall_bounce_back(f_pre, f, wall, u_wall)
        f = stream(f)
        _, ux, _ = macroscopic(f)
        prof_acc += ux[:, 0].double()
    prof_acc /= 200.0

    return prof_acc[1 : ny - 1].cpu().numpy()


def _run_couette_buggy(ny: int, nx: int, U_lid: float, tau: float, steps: int) -> np.ndarray:
    """R1 buggy boundary condition (inverted incoming/outgoing map)."""
    H = ny - 2
    wall_bottom = torch.zeros(ny, nx, dtype=torch.bool, device=DEVICE)
    wall_top = torch.zeros(ny, nx, dtype=torch.bool, device=DEVICE)
    wall_bottom[0, :] = True
    wall_top[ny - 1, :] = True

    rho0 = torch.ones(ny, nx, dtype=torch.float32, device=DEVICE)
    ux0 = torch.zeros(ny, nx, dtype=torch.float32, device=DEVICE)
    uy0 = torch.zeros(ny, nx, dtype=torch.float32, device=DEVICE)
    f = equilibrium(rho0, ux0, uy0)

    def _buggy_bb(f, wall_mask, U_wall, direction):
        f = f.clone()
        if direction == 'bottom':
            incoming, outgoing = [2, 5, 6], [4, 7, 8]
        else:
            incoming, outgoing = [4, 7, 8], [2, 5, 6]
        for i_out, i_in in zip(outgoing, incoming):
            f_in = f[i_in][wall_mask]
            rho_wall = f.sum(dim=0)[wall_mask]
            cx_i = C[i_in, 0].item()
            w_i = W[i_in].item()
            shift = 6.0 * w_i * rho_wall * cx_i * U_wall
            f[i_out][wall_mask] = f_in + shift
        return f

    for _ in range(steps):
        f = collide_bgk(f, tau)
        f = _buggy_bb(f, wall_bottom, 0.0, 'bottom')
        f = _buggy_bb(f, wall_top, U_lid, 'top')
        f = stream(f)

    _, ux, _ = macroscopic(f)
    return ux.cpu().numpy().mean(axis=1)[1 : ny - 1]


def test_couette_profile_is_linear() -> None:
    """Corrected solver: linear Couette profile within the 2 % benchmark tolerance."""
    ny, nx = 32, 32
    U_lid, tau, steps = 0.1, 0.8, 2000
    H = ny - 2

    u_num = _run_couette(ny, nx, U_lid, tau, steps)
    y_phys = np.arange(1, ny - 1, dtype=np.float64) - 0.5
    u_ana = U_lid * (y_phys / H)

    # Profile must be linear (monotone from ~0 at the bottom to ~U_lid at the top)
    assert u_num[0] > 0.0, f"bottom fluid row must be positive, got {u_num[0]}"
    assert u_num[-1] > 0.9 * U_lid, f"top fluid row must approach U_lid, got {u_num[-1]}"
    assert np.all(np.diff(u_num) > 0.0), "profile must be monotone increasing"

    # Primary metric: L2 relative error < 2 %
    l2 = np.linalg.norm(u_num - u_ana) / np.linalg.norm(u_ana)
    assert l2 < 0.02, f"l2_rel_err={l2:.4f} >= 2%"

    # Masked max pointwise relative error (exclude the near-zero lower-wall
    # velocity where the relative error is not a meaningful observable) < 2 %
    mask = u_ana > 0.2 * U_lid
    masked_max = np.max(np.abs(u_num[mask] - u_ana[mask]) / u_ana[mask])
    assert masked_max < 0.02, f"masked_max_rel_err={masked_max:.4f} >= 2%"

    # Slope and wall shear must match the analytic values
    slope_num = (u_num[-1] - u_num[0]) / (y_phys[-1] - y_phys[0])
    assert abs(slope_num - U_lid / H) / (U_lid / H) < 0.02, f"slope err={slope_num:.6f}"
    nu = CS2 * (tau - 0.5)
    tau_num = nu * slope_num
    assert abs(tau_num - nu * U_lid / H) / (nu * U_lid / H) < 0.02, f"tau err={tau_num:.6f}"


def test_old_buggy_map_is_antisymmetric() -> None:
    """R1 buggy direction map is a documented regression (antisymmetric profile)."""
    ny, nx = 32, 32
    U_lid, tau, steps = 0.1, 0.8, 2000

    u_num = _run_couette_buggy(ny, nx, U_lid, tau, steps)
    # The R1 bug produced a profile antisymmetric about the mid-gap:
    # bottom fluid row negative, top fluid row > U_lid.
    assert u_num[0] < 0.0, f"R1 bug: bottom row should be negative, got {u_num[0]}"
    assert u_num[-1] > U_lid, f"R1 bug: top row should exceed U_lid, got {u_num[-1]}"
    # And it must NOT match the linear profile (i.e. the fix is a real change)
    H = ny - 2
    y_phys = np.arange(1, ny - 1, dtype=np.float64) - 0.5
    u_ana = U_lid * (y_phys / H)
    rel_err = np.abs(u_num - u_ana) / np.abs(u_ana + 1e-12)
    assert np.max(rel_err) > 0.5, f"buggy profile must be far from linear, got {np.max(rel_err):.2f}"
