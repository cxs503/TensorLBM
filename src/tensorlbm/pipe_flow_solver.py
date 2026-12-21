"""Circular-pipe Hagen-Poiseuille solver (D3Q19, BGK).

Steady, fully-developed laminar flow in a straight circular pipe driven by
a uniform-velocity inlet (Zou-He) with a pressure outlet (Zou-He) and
no-slip pipe wall via half-way bounce-back (post-streaming swap at solid
cells outside the cylinder).

Analytic solution (steady, fully developed, no-slip wall):
    u(r) = U_max * (1 - (r/R_eff)^2),   U_max = 2*u_in   (mass conservation)
    R_eff = R + 0.5  (half-way bounce-back wall position, flat-wall midpoint)

Usage:
    python -m tensorlbm.pipe_flow_solver --R 20 --tau 0.8 --u-in 0.02 \\
        --min-steps 20000 --max-steps 60000 --out result.json
    python -m tensorlbm.pipe_flow_solver --scan --R 20 40 60 --out-dir runs/
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# ---------------------------------------------------------------------------
# D3Q19 primitives (imported from the library)
# ---------------------------------------------------------------------------
from tensorlbm.d3q19 import (
    OPPOSITE,
    equilibrium3d,
    macroscopic3d,
)
from tensorlbm.solver3d import collide_bgk3d, stream3d
from tensorlbm.boundaries3d import (
    bounce_back_cells_3d,
    zou_he_inlet_velocity_3d,
    zou_he_outlet_pressure_3d,
)

CS2 = 1.0 / 3.0

# Directions with cx > 0 (unknown at x=0 pressure inlet) and their opposites
_INLET_DIRS = [1, 7, 9, 11, 13]
_INLET_OPP = [2, 8, 10, 12, 14]


def zou_he_inlet_pressure_3d(f: torch.Tensor, rho_in: float) -> torch.Tensor:
    """Zou-He pressure (density) inlet at x=0 — exact mirror of the library's
    ``zou_he_outlet_pressure_3d`` (Zou & He 1997 non-equilibrium bounce-back
    reconstruction).
    """
    device = f.device
    sum_cx0 = (
        f[0, :, :, 0]
        + f[3, :, :, 0]
        + f[4, :, :, 0]
        + f[5, :, :, 0]
        + f[6, :, :, 0]
        + f[15, :, :, 0]
        + f[16, :, :, 0]
        + f[17, :, :, 0]
        + f[18, :, :, 0]
    )
    sum_cx_neg = f[2, :, :, 0] + f[8, :, :, 0] + f[10, :, :, 0] + f[12, :, :, 0] + f[14, :, :, 0]
    ux_in = 1.0 - (sum_cx0 + 2.0 * sum_cx_neg) / rho_in

    rho_field = torch.full_like(ux_in, rho_in)
    ux_field = ux_in
    uy_field = torch.zeros_like(rho_field)
    uz_field = torch.zeros_like(rho_field)
    feq = equilibrium3d(
        rho_field.unsqueeze(-1),
        ux_field.unsqueeze(-1),
        uy_field.unsqueeze(-1),
        uz_field.unsqueeze(-1),
        device=device,
    )

    f_new = f
    f_new[_INLET_DIRS, :, :, 0] = (
        feq[_INLET_DIRS, :, :, 0] - feq[_INLET_OPP, :, :, 0] + f[_INLET_OPP, :, :, 0]
    )
    return f_new


def pipe_setup(R: int, L_over_R: int, device: torch.device):
    """Build the pipe geometry: domain (nz, ny, nx), axis, fluid/wall masks.

    Cross-section: ny = nz = 2*R + 3 (1-cell solid margin each side).
    Pipe axis at (yc, zc) = (R + 1, R + 1).
    Flow along +x.
    """
    ny = nz = 2 * R + 3
    nx = L_over_R * R
    yc = zc = R + 1

    iz = torch.arange(nz, device=device, dtype=torch.float32).view(-1, 1)
    iy = torch.arange(ny, device=device, dtype=torch.float32).view(1, -1)
    d2 = (iy - yc) ** 2 + (iz - zc) ** 2
    d = torch.sqrt(d2)
    fluid2d = d <= R
    wall2d = ~fluid2d
    wall_mask = wall2d.unsqueeze(-1).expand(nz, ny, nx).contiguous()
    return ny, nz, nx, yc, zc, d, fluid2d, wall_mask


def radial_profile(
    ux_plane: torch.Tensor,
    d: torch.Tensor,
    R: int,
    R_eff: float,
    U_max_ref: float,
) -> dict:
    """Bin the plane by radius and compare with u(r) = U_max_ref*(1-(r/R_eff)^2)."""
    d_np = d.cpu().numpy()
    u_np = ux_plane.cpu().numpy().astype(np.float64)
    fluid = d_np <= R
    bin_idx = np.floor(d_np).astype(int)

    u_num, u_ana, cells, d_avg = [], [], [], []
    for k in range(R + 1):
        m = fluid & (bin_idx == k)
        if m.sum() == 0:
            continue
        u_num.append(float(u_np[m].mean()))
        u_ana.append(float((U_max_ref * (1.0 - d_np[m] ** 2 / R_eff**2)).mean()))
        cells.append(int(m.sum()))
        d_avg.append(float(d_np[m].mean()))

    u_num = np.array(u_num)
    u_ana = np.array(u_ana)
    l2_rel = float(np.linalg.norm(u_num - u_ana) / np.linalg.norm(u_ana))

    # Per-cell central-region max relative error (|u| > 20% of U_max_ref)
    mask_c = fluid & (U_max_ref * (1.0 - d_np**2 / R_eff**2) > 0.2 * abs(U_max_ref))
    if mask_c.sum() > 0:
        max_rel = float(
            np.max(
                np.abs(u_np[mask_c] - U_max_ref * (1.0 - d_np[mask_c] ** 2 / R_eff**2))
                / (U_max_ref * (1.0 - d_np[mask_c] ** 2 / R_eff**2))
            )
            * 100.0
        )
    else:
        max_rel = float("nan")

    # Per-BIN central-region max relative error
    rel_bin = np.abs(u_num - u_ana) / u_ana
    mask_bin = u_ana > 0.2 * abs(U_max_ref)
    if mask_bin.sum() > 0:
        max_rel_bin = float(np.max(rel_bin[mask_bin])) * 100.0
    else:
        max_rel_bin = float("nan")

    # Center velocity
    u_center = (
        float(u_np[fluid & (d_np < 0.5)].mean())
        if (fluid & (d_np < 0.5)).any()
        else float(u_np[fluid].max())
    )
    u_max_err_pct = (u_center - U_max_ref) / abs(U_max_ref) * 100.0

    # Flow-rate diagnostics
    Q = float(u_np[fluid].sum())
    Q_ana = float(np.pi * R_eff**2 * U_max_ref / 2.0)
    R_eff_from_Q = (
        float(math.sqrt(2.0 * Q / (math.pi * U_max_ref))) if U_max_ref > 0 else float("nan")
    )
    N_cells = int(fluid.sum())

    # Weighted parabola fit
    w = np.array(cells, dtype=np.float64)
    X = np.stack([np.ones_like(d_avg), np.array(d_avg) ** 2], axis=1)
    W = np.diag(w)
    beta, *_ = np.linalg.lstsq(W @ X, W @ u_num, rcond=None)
    a_fit, b_fit = float(beta[0]), float(beta[1])
    if b_fit < 0 and a_fit > 0:
        R_fit = math.sqrt(-a_fit / b_fit)
        u_fit = a_fit * (1.0 - np.array(d_avg) ** 2 / R_fit**2)
        l2_fit = float(
            np.linalg.norm(np.sqrt(w) * (u_num - u_fit)) / np.linalg.norm(np.sqrt(w) * u_fit)
        )
        mask_f = u_fit > 0.2 * abs(a_fit)
        max_rel_fit = (
            float(np.max(np.abs(u_num[mask_f] - u_fit[mask_f]) / u_fit[mask_f]) * 100.0)
            if mask_f.sum()
            else float("nan")
        )
    else:
        R_fit, l2_fit, max_rel_fit = float("nan"), float("nan"), float("nan")

    return {
        "l2_rel_err": l2_rel,
        "max_rel_err_central_pct": max_rel,
        "max_rel_bin_central_pct": max_rel_bin,
        "u_max_err_pct": u_max_err_pct,
        "u_center": u_center,
        "Q": Q,
        "Q_ana": Q_ana,
        "Q_ratio": Q / Q_ana if Q_ana else float("nan"),
        "R_eff_from_Q": R_eff_from_Q,
        "R_fit": R_fit,
        "R_fit_minus_R": R_fit - float(R) if math.isfinite(R_fit) else float("nan"),
        "l2_fit": l2_fit,
        "max_rel_fit_pct": max_rel_fit,
        "N_fluid_cells": N_cells,
        "bins": [round(float(v), 8) for v in u_num],
        "bins_ana": [round(float(v), 8) for v in u_ana],
        "bins_d": [round(float(v), 4) for v in d_avg],
        "bins_cells": cells,
    }


def run_case(
    R: int,
    tau: float,
    u_in: float,
    L_over_R: int = 6,
    min_steps: int = 20000,
    max_steps: int = 60000,
    out_path: str | None = None,
    device: str = "cpu",
    seed: int = 0,
    mode: str = "velocity",
    compile_mode: str | None = None,
) -> dict:
    """Run one pipe case and return results."""
    torch.manual_seed(seed)
    device = torch.device(device)
    nu = (tau - 0.5) / 3.0
    R_eff = R + 0.5  # half-way BB wall position (flat-wall midpoint)
    ny, nz, nx, yc, zc, d, fluid2d, wall_mask = pipe_setup(R, L_over_R, device)

    rho_out = 1.0
    if mode == "pressure":
        u_max_target = 2.0 * u_in
        delta_rho = 4.0 * nu * nx * u_max_target / (CS2 * R_eff**2)
        rho_in = 1.0 + delta_rho / 2.0
        rho_out = 1.0 - delta_rho / 2.0
        u_max_ana = delta_rho * CS2 * R_eff**2 / (4.0 * nu * nx)
        U_max_init = u_max_ana
    else:
        rho_in = 1.0
        u_max_ana = 2.0 * u_in
        U_max_init = 2.0 * u_in

    Re = (u_max_ana / 2.0) * 2.0 * R_eff / nu
    Ma = u_max_ana / math.sqrt(CS2)

    # Initial condition: rest density + Poiseuille profile
    d3 = d.unsqueeze(-1)
    ux0 = torch.where(
        fluid2d.unsqueeze(-1),
        U_max_init * (1.0 - d3**2 / R_eff**2),
        torch.zeros_like(d3),
    )
    rho0 = torch.ones((nz, ny, nx), dtype=torch.float32, device=device)
    ux0 = ux0.expand(nz, ny, nx)
    uy0 = torch.zeros_like(rho0)
    uz0 = torch.zeros_like(rho0)
    f = equilibrium3d(rho0, ux0, uy0, uz0, device=device)

    inlet_bc = zou_he_inlet_velocity_3d if mode == "velocity" else zou_he_inlet_pressure_3d
    inlet_arg = u_in if mode == "velocity" else rho_in

    # Step function
    def _step(f):
        f = collide_bgk3d(f, tau)
        f = stream3d(f)
        f = inlet_bc(f, inlet_arg)
        f = zou_he_outlet_pressure_3d(f, rho_out)
        return bounce_back_cells_3d(f, wall_mask)

    x_meas = nx // 2  # mid-pipe measurement plane
    t0 = time.time()
    umax_hist: list[float] = []
    step = 0
    steady = False
    for step in range(1, max_steps + 1):
        f = _step(f)
        if step % 200 == 0:
            _, ux, _, _ = macroscopic3d(f)
            umax_hist.append(float(ux[:, :, x_meas].max().item()))
            if step >= min_steps and len(umax_hist) >= 5:
                tail = umax_hist[-5:]
                rel_change = (max(tail) - min(tail)) / max(tail)
                if rel_change < 1e-5:
                    steady = True
                    break

    # Final measurement
    _, ux_final, _, _ = macroscopic3d(f)
    ux_plane = ux_final[:, :, x_meas]
    profile = radial_profile(ux_plane, d, R, R_eff, U_max_init)

    # Also compute profile at R_eff = R + 0.5 (flat-wall midpoint)
    profile_r05 = radial_profile(ux_plane, d, R, R + 0.5, U_max_init)

    wall_clock = time.time() - t0

    result = {
        "R": R,
        "Re": round(Re, 4),
        "Ma": round(Ma, 6),
        "R_eff_Q": profile["R_eff_from_Q"],
        "R_eff_flat": R + 0.5,
        "l2_rel_err_Q": profile["l2_rel_err"],
        "max_rel_bin_central_Q_pct": profile["max_rel_bin_central_pct"],
        "max_rel_err_central_Q_pct": profile["max_rel_err_central_pct"],
        "l2_rel_err_Q_shape": profile["l2_fit"],
        "max_rel_bin_central_Q_shape_pct": profile["max_rel_fit_pct"],
        "max_rel_err_central_Q_shape_pct": float("nan"),
        "l2_rel_err_shape_R05": profile_r05["l2_rel_err"],
        "max_rel_err_central_shape_R05_pct": profile_r05["max_rel_err_central_pct"],
        "u_center_pred_err_pct": profile["u_max_err_pct"],
        "Q_ratio_Q": profile["Q_ratio"],
        "u_max_err_pct": profile["u_max_err_pct"],
        "R_fit": profile["R_fit"],
        "l2_fit_rel_err": profile["l2_fit"],
        "n_steps": step,
        "steady": steady,
        "wall_clock_s": round(wall_clock, 2),
        "u_max_num": float(ux_plane.max().item()),
        "u_max_ana": U_max_init,
        "Q_num": profile["Q"],
        "Q_ana": profile["Q_ana"],
    }

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=2) + "\n")

    return result


def run_scan(
    R_list: list[int],
    tau: float = 0.8,
    u_in: float = 0.02,
    L_over_R: int = 6,
    min_steps: int = 20000,
    max_steps: int = 60000,
    out_dir: str = "artifacts/poiseuille_3d_pipe",
    device: str = "cpu",
    seed: int = 0,
    mode: str = "velocity",
) -> dict:
    """Run convergence scan over multiple radii."""
    results = []
    for R in R_list:
        print(f"Running R={R}...")
        result = run_case(
            R=R,
            tau=tau,
            u_in=u_in,
            L_over_R=L_over_R,
            min_steps=min_steps,
            max_steps=max_steps,
            out_path=None,
            device=device,
            seed=seed,
            mode=mode,
        )
        results.append(result)
        print(f"  R={R}: l2_rel_err_Q={result['l2_rel_err_Q']:.6f}, "
              f"max_rel_bin_central_Q_pct={result['max_rel_bin_central_Q_pct']:.4f}%, "
              f"steady={result['steady']}, steps={result['n_steps']}")

    payload = {
        "case": "poiseuille_3d_pipe_convergence",
        "lattice": "D3Q19",
        "collision": "bgk",
        "mode": mode,
        "boundary": "zou_he_velocity_inlet(x=0) + zou_he_pressure_outlet(x=nx-1) + half-way bounce-back at pipe wall",
        "driving": f"uniform velocity inlet u_in={u_in}",
        "R_list": R_list,
        "L_over_R": L_over_R,
        "tau": tau,
        "u_in": u_in,
        "min_steps": min_steps,
        "max_steps": max_steps,
        "per_grid": results,
    }

    out_path = Path(out_dir) / "result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Results written to {out_path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--R", type=int, default=20, help="Pipe radius in cells")
    parser.add_argument("--tau", type=float, default=0.8, help="Relaxation time")
    parser.add_argument("--u-in", type=float, default=0.02, help="Inlet velocity")
    parser.add_argument("--L-over-R", type=float, default=6.0, help="Length-to-radius ratio")
    parser.add_argument("--min-steps", type=int, default=20000, help="Min steps for steady check")
    parser.add_argument("--max-steps", type=int, default=60000, help="Max steps")
    parser.add_argument("--out", type=str, default="result.json", help="Output file")
    parser.add_argument("--out-dir", type=str, default="artifacts/poiseuille_3d_pipe",
                        help="Output directory for scan")
    parser.add_argument("--scan", action="store_true", help="Run convergence scan")
    parser.add_argument("--R-list", type=int, nargs="+", default=[20, 40],
                        help="Radii for scan mode")
    parser.add_argument("--device", type=str, default="cpu", help="Device")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--mode", type=str, default="velocity",
                        choices=["velocity", "pressure"], help="BC mode")
    args = parser.parse_args(argv)

    if args.scan:
        payload = run_scan(
            R_list=args.R_list,
            tau=args.tau,
            u_in=args.u_in,
            L_over_R=int(args.L_over_R),
            min_steps=args.min_steps,
            max_steps=args.max_steps,
            out_dir=args.out_dir,
            device=args.device,
            seed=args.seed,
            mode=args.mode,
        )
        # Check acceptance
        all_steady = all(r["steady"] for r in payload["per_grid"])
        max_err = max(r["max_rel_bin_central_Q_pct"] for r in payload["per_grid"])
        print(f"\nAcceptance: all_steady={all_steady}, max_rel_bin_central_Q_pct={max_err:.4f}%")
        return 0 if all_steady and max_err < 5.0 else 1
    else:
        result = run_case(
            R=args.R,
            tau=args.tau,
            u_in=args.u_in,
            L_over_R=int(args.L_over_R),
            min_steps=args.min_steps,
            max_steps=args.max_steps,
            out_path=args.out,
            device=args.device,
            seed=args.seed,
            mode=args.mode,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["steady"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
