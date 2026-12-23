import torch
"""Regression test for LBM-PYLBM-H5-CAVITY-ARM-B.

Tests that the 2D lid-driven cavity at Re=100, 65x65, 3000 steps
produces a v-centreline RMSE within 5% of the ledger reference 0.012494.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorlbm.d2q9 import OPPOSITE, equilibrium, macroscopic  # noqa: E402
from tensorlbm.lid_driven_cavity import (  # noqa: E402
    GHIA_RE100,
    cavity_wall_planes,
    centreline_coordinates_between,
    zou_he_moving_lid,
)
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

LEDGER_REF_V_RMSE = 0.012494
REL_TOL = 0.05
BASE_U_LID = 0.1
MIN_TAU = 0.51365


def resolve_u_lid(nx: int, re: float, u_lid: float | None) -> float:
    if nx < 4 or re <= 0.0:
        raise ValueError("nx must be >= 4 and Re must be > 0")
    stable_floor = (MIN_TAU - 0.5) * re / (3.0 * nx)
    selected = max(BASE_U_LID, stable_floor) if u_lid is None else float(u_lid)
    if not np.isfinite(selected) or selected <= 0.0:
        raise ValueError(f"u_lid must be finite and > 0, got {selected}")
    tau = 3.0 * selected * nx / re + 0.5
    if tau < MIN_TAU - 1e-12:
        raise ValueError(
            f"u_lid={selected:g} gives tau={tau:.6f} below the measured "
            f"stability floor {MIN_TAU:.6f}; use u_lid >= {stable_floor:g} "
            "for this grid/Re, or omit --u-lid for automatic selection"
        )
    return selected


def stationary_pre_bounce(f_pre, f, wall):
    opp = OPPOSITE.to(f.device)
    return torch.where(wall.unsqueeze(0), f_pre[opp], f)


def centreline_profiles(ux, uy, wall_mask, u_lid):
    ux_w = ux.masked_fill(wall_mask, 0.0)
    uy_w = uy.masked_fill(wall_mask, 0.0)
    ux_np = ux_w.detach().cpu().numpy() / u_lid
    uy_np = uy_w.detach().cpu().numpy() / u_lid
    ny, nx = ux_np.shape
    planes = cavity_wall_planes(nx, ny)
    y_pos = np.asarray(centreline_coordinates_between(ny, planes["y_lower"], planes["y_upper"]))
    x_pos = np.asarray(centreline_coordinates_between(nx, planes["x_lower"], planes["x_upper"]))
    u_cl = ux_np[:, nx // 2]
    v_cl = uy_np[ny // 2, :]
    return ux_np, uy_np, u_cl, v_cl, y_pos, x_pos


def rmse_vs_ghia(v_cl, x_pos):
    ref_x = np.asarray(GHIA_RE100["x"], dtype=float)
    ref_v = np.asarray(GHIA_RE100["v"], dtype=float)
    v_gi = np.interp(ref_x, x_pos, v_cl)
    return float(np.sqrt(np.mean((v_gi - ref_v) ** 2)))


def test_cavity_re100_65x65_3000steps():
    """Reproduce the benchmark case and verify against ledger reference."""
    import torch

    nx, ny, re, steps = 65, 65, 100.0, 3000
    device = "cpu"
    u_lid = resolve_u_lid(nx, re, None)
    tau = 3.0 * u_lid * nx / re + 0.5

    rho0 = torch.ones((ny, nx), device=device)
    u0 = torch.zeros((ny, nx), device=device)
    f = equilibrium(rho0, u0, u0)

    wall_mask = torch.zeros((ny, nx), dtype=torch.bool, device=device)
    wall_mask[0, :] = True
    wall_mask[:, 0] = True
    wall_mask[:, -1] = True

    def _step(f):
        f_pre = f
        f = collide_bgk(f, tau=tau)
        f = stationary_pre_bounce(f_pre, f, wall_mask)
        f = stream(f)
        return zou_he_moving_lid(f, u_lid)

    for step in range(1, steps + 1):
        f = _step(f)

    rho, ux, uy = macroscopic(f)
    _, _, _, v_cl, _, x_pos = centreline_profiles(ux, uy, wall_mask, u_lid)
    rmse_v = rmse_vs_ghia(v_cl, x_pos)

    rel_err = abs(rmse_v - LEDGER_REF_V_RMSE) / LEDGER_REF_V_RMSE
    assert rel_err <= REL_TOL, (
        f"v-centreline RMSE={rmse_v:.6f} vs ledger ref {LEDGER_REF_V_RMSE}, "
        f"rel_err={rel_err:.4f} > {REL_TOL}"
    )


if __name__ == "__main__":
    test_cavity_re100_65x65_3000steps()
    print("PASS")
