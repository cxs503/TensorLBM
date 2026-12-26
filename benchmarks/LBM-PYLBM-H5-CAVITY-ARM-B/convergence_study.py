#!/usr/bin/env python3
"""Convergence study for LBM-PYLBM-H5-CAVITY-ARM-B.

Runs the identical D2Q9 BGK / half-way bounce-back / Zou-He moving-lid
recipe as run.py, but records the v-centre-line RMSE (normalised by
u_lid) against the Ghia 1982 Re=100 table at multiple step checkpoints.

Purpose: determine whether the 3000-step scored value (0.032164) is
under-converged (transient) or a genuine solver discrepancy, and whether
the flow relaxes toward the ledger reference 0.012494.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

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


def centreline_v_rmse(f, nx, ny, u_lid):
    rho, ux, uy = macroscopic(f)
    wall_mask = torch.zeros((ny, nx), dtype=torch.bool)
    wall_mask[0, :] = True
    wall_mask[:, 0] = True
    wall_mask[:, -1] = True
    ux_w = ux.masked_fill(wall_mask, 0.0)
    uy_w = uy.masked_fill(wall_mask, 0.0)
    uy_np = uy_w.detach().cpu().numpy() / u_lid
    ux_np = ux_w.detach().cpu().numpy() / u_lid
    planes = cavity_wall_planes(nx, ny)
    x_pos = np.asarray(centreline_coordinates_between(nx, planes["x_lower"], planes["x_upper"]))
    y_pos = np.asarray(centreline_coordinates_between(ny, planes["y_lower"], planes["y_upper"]))
    v_cl = uy_np[ny // 2, :]
    u_cl = ux_np[:, nx // 2]
    ref_x = np.asarray(GHIA_RE100["x"], dtype=float)
    ref_v = np.asarray(GHIA_RE100["v"], dtype=float)
    v_gi = np.interp(ref_x, x_pos, v_cl)
    rmse_v = float(np.sqrt(np.mean((v_gi - ref_v) ** 2)))
    ref_y = np.asarray(GHIA_RE100["y"], dtype=float)
    ref_u = np.asarray(GHIA_RE100["u"], dtype=float)
    u_gi = np.interp(ref_y, y_pos, u_cl)
    rmse_u = float(np.sqrt(np.mean((u_gi - ref_u) ** 2)))
    return rmse_v, rmse_u, v_cl, x_pos, u_cl, y_pos


def main():
    nx = ny = 65
    u_lid = 0.06
    re = 100.0
    tau = 3.0 * u_lid * nx / re + 0.5
    total = 20000
    checkpoints = [3000, 5000, 7500, 10000, 15000, 20000]

    rho0 = torch.ones((ny, nx))
    u0 = torch.zeros((ny, nx))
    f = equilibrium(rho0, u0, u0)
    wall_mask = torch.zeros((ny, nx), dtype=torch.bool)
    wall_mask[0, :] = True
    wall_mask[:, 0] = True
    wall_mask[:, -1] = True

    def _step(f):
        f_pre = f
        f = collide_bgk(f, tau=tau)
        f = torch.where(wall_mask.unsqueeze(0), f_pre[OPPOSITE], f)
        f = stream(f)
        return zou_he_moving_lid(f, u_lid)

    t0 = time.time()
    curve = []
    last_v = None
    for step in range(1, total + 1):
        f = _step(f)
        if step in checkpoints:
            rmse_v, rmse_u, v_cl, x_pos, u_cl, y_pos = centreline_v_rmse(f, nx, ny, u_lid)
            rel = abs(rmse_v - LEDGER_REF_V_RMSE) / LEDGER_REF_V_RMSE
            curve.append(
                {
                    "steps": step,
                    "rmse_v": rmse_v,
                    "rmse_u": rmse_u,
                    "rel_err_vs_ledger": rel,
                    "elapsed_s": round(time.time() - t0, 1),
                }
            )
            last_v = (v_cl, x_pos, u_cl, y_pos)
            print(
                f"  step {step:6d} rmse_v={rmse_v:.6f} rmse_u={rmse_u:.6f} "
                f"rel={rel:.4f} t={time.time() - t0:.0f}s",
                flush=True,
            )

    out = {
        "code": "LBM-PYLBM-H5-CAVITY-ARM-B",
        "nx": nx,
        "re": re,
        "u_lid": u_lid,
        "tau": tau,
        "total_steps": total,
        "ledger_ref_v_rmse": LEDGER_REF_V_RMSE,
        "convergence_curve": curve,
        "final_v_centreline": [round(float(x), 8) for x in last_v[0]],
        "final_v_x": [round(float(x), 8) for x in last_v[1]],
        "final_u_centreline": [round(float(x), 8) for x in last_v[2]],
        "final_u_y": [round(float(x), 8) for x in last_v[3]],
        "elapsed_s": round(time.time() - t0, 1),
    }
    outp = Path(__file__).resolve().parent / "convergence_curve.json"
    outp.write_text(json.dumps(out, indent=2))
    print(f"wrote {outp}", flush=True)


if __name__ == "__main__":
    main()
