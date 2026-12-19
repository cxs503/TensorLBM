#!/usr/bin/env python3
"""LBM-CAVITY-RE1000-GHIA benchmark runner.

Runs the 2-D lid-driven cavity at Re=1000 with D2Q9 regularised BGK and
compares the centre-line profiles with Ghia, Ghia & Shin (1982), JCP
48:385-412, Table II.

The physical lid velocity is one in dimensionless units.  The lattice
velocity is a numerical CFL choice: the runner keeps it at 0.06 when
stable and raises it (at fixed Re) on coarse grids so that the measured
RLBM stability floor tau >= 0.51365 is respected.  ``--steps`` is the
minimum run length; the runner then continues, up to ``--max-steps``,
until the predeclared steady-state residual gate is met.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Bootstrap path
_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorlbm.d2q9 import OPPOSITE, equilibrium, macroscopic  # noqa: E402
from tensorlbm.lid_driven_cavity import (  # noqa: E402
    GHIA_RE1000,
    cavity_wall_planes,
    centreline_coordinates_between,
    zou_he_moving_lid,
)
from tensorlbm.solver import collide_rlbm, stream  # noqa: E402

# ── Predeclared acceptance and stability thresholds ───────────────────────
THRESH_RMSE_U = 0.05  # 5% relative RMSE on u centre-line
THRESH_ABS_U_MID = 0.01  # absolute tolerance on u(0.5,0.5)
THRESH_ABS_V_MID = 0.01  # absolute tolerance on v(0.5,0.5)
THRESH_MAX_ABS_DEV = 0.05  # max |profile-ref| < 0.05 U_lid
THRESH_RESID = 1e-4  # steady-state residual gate
MIN_TAU = 0.51365  # measured stable floor for this RLBM + BC recipe
BASE_U_LID = 0.06  # low-Mach lattice velocity used when stable
DEFAULT_MAX_STEPS = 200_000  # hard stop; never silently run without a cap


def resolve_u_lid(nx: int, re: float, u_lid: float | None) -> float:
    """Return a stable lattice lid velocity at fixed physical Re.

    ``nu = u_lid * nx / Re`` and ``tau = 3*nu + 0.5``.  Raising the
    lattice velocity at fixed Re raises both nu and tau; it changes the
    lattice CFL, not the dimensionless Reynolds-number problem.
    """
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
    """V3: pre-streaming half-way bounce-back on three stationary walls."""
    opp = OPPOSITE.to(f.device)
    return torch.where(wall.unsqueeze(0), f_pre[opp], f)


def centreline_profiles(ux: torch.Tensor, uy: torch.Tensor, wall_mask: torch.Tensor, u_lid: float):
    """Mask solid-node velocities and extract normalised centre-lines.

    Solid rows/columns used by the half-way bounce-back closure do not
    carry a physical fluid velocity.  Leaving their raw macroscopic
    values in the Ghia profile creates a spurious wall error (the R1
    runner reported 18.44% at y=0 although the no-slip target is zero).
    """
    ux_w = ux.masked_fill(wall_mask, 0.0)
    uy_w = uy.masked_fill(wall_mask, 0.0)
    ux_np = ux_w.detach().cpu().numpy() / u_lid
    uy_np = uy_w.detach().cpu().numpy() / u_lid
    ny, nx = ux_np.shape
    # The BC recipe puts the bottom/left/right no-slip planes half a cell
    # outside the solid rows and the Zou/He lid on the top fluid row.  The
    # Ghia metric must use those same wall planes; linspace(0, 1, n) shifts
    # every near-wall sample and produced the R1 18.44% wall artefact.
    planes = cavity_wall_planes(nx, ny)
    y_pos = np.asarray(centreline_coordinates_between(ny, planes["y_lower"], planes["y_upper"]))
    x_pos = np.asarray(centreline_coordinates_between(nx, planes["x_lower"], planes["x_upper"]))
    u_cl = ux_np[:, nx // 2]
    v_cl = uy_np[ny // 2, :]
    return ux_np, uy_np, u_cl, v_cl, y_pos, x_pos


def compare_profiles(u_cl, v_cl, y_pos, x_pos):
    """Interpolate onto Ghia stations and return all scored diagnostics."""
    u_gi = np.interp(GHIA_RE1000["y"], y_pos, u_cl)
    v_gi = np.interp(GHIA_RE1000["x"], x_pos, v_cl)
    ref_u = np.asarray(GHIA_RE1000["u"])
    ref_v = np.asarray(GHIA_RE1000["v"])
    dev_u = np.abs(u_gi - ref_u)
    dev_v = np.abs(v_gi - ref_v)
    return {
        "rmse_u": float(np.sqrt(np.mean((u_gi - ref_u) ** 2))),
        "rmse_v": float(np.sqrt(np.mean((v_gi - ref_v) ** 2))),
        "max_abs_dev_u_pct": 100.0 * float(dev_u.max()),
        "max_abs_dev_v_pct": 100.0 * float(dev_v.max()),
        "max_abs_dev_pct": 100.0 * float(max(dev_u.max(), dev_v.max())),
        "u_mid": float(np.interp(0.5, y_pos, u_cl)),
        "v_mid": float(np.interp(0.5, x_pos, v_cl)),
        "u_bot": float(np.interp(0.0625, y_pos, u_cl)),
    }


def build_verdict(result: dict) -> dict:
    """Apply every predeclared gate; non-finite or unsteady runs fail."""
    keys = ("u_mid", "v_mid", "rmse_u", "rmse_v", "max_abs_dev_pct")
    finite = all(np.isfinite(result.get(k, np.nan)) for k in keys)
    u_mid_err = abs(result["u_mid"] - result["u_mid_ghia"]) if finite else np.nan
    v_mid_err = abs(result["v_mid"] - result["v_mid_ghia"]) if finite else np.nan
    u_pass = bool(finite and u_mid_err < THRESH_ABS_U_MID)
    v_pass = bool(finite and v_mid_err < THRESH_ABS_V_MID)
    rmse_pass = bool(finite and result["rmse_u"] < THRESH_RMSE_U)
    max_pass = bool(finite and result["max_abs_dev_pct"] < 100.0 * THRESH_MAX_ABS_DEV)
    steady = bool(
        result.get("converged", False)
        and result.get("last_resid") is not None
        and np.isfinite(result["last_resid"])
        and result["last_resid"] < THRESH_RESID
    )
    passed = bool(finite and u_pass and v_pass and rmse_pass and max_pass and steady)
    return {
        "verdict": "PASS" if passed else "FAIL",
        "u_mid_error": float(u_mid_err) if finite else None,
        "v_mid_error": float(v_mid_err) if finite else None,
        "rmse_u": result["rmse_u"],
        "rmse_v": result["rmse_v"],
        "max_abs_dev_pct": result["max_abs_dev_pct"],
        "steady": steady,
        "checks": {
            "finite": bool(finite),
            "u_mid_abs_lt_0.01": u_pass,
            "v_mid_abs_lt_0.01": v_pass,
            "rmse_u_lt_0.05": rmse_pass,
            "max_abs_dev_lt_5pct": max_pass,
            "steady_state": steady,
        },
    }


def run_case(
    nx,
    ny,
    re,
    u_lid,
    steps,
    device,
    out_dir=None,
    *,
    max_steps: int | None = None,
    resid_tol: float = THRESH_RESID,
    check_interval: int = 5000,
):
    """Run the cavity to ``steps`` and then to steady state if necessary.

    ``max_steps=None`` preserves the exact-step behaviour for library
    callers and tests.  The benchmark CLI supplies the predeclared hard
    cap ``DEFAULT_MAX_STEPS``.
    """
    if nx != ny:
        raise ValueError(f"square cavity required, got nx={nx}, ny={ny}")
    if steps < 1 or check_interval < 1 or resid_tol <= 0.0:
        raise ValueError("steps/check_interval must be >= 1 and resid_tol > 0")
    cap = steps if max_steps is None else int(max_steps)
    if cap < steps:
        raise ValueError(f"max_steps={cap} must be >= steps={steps}")

    u_lid = resolve_u_lid(nx, re, u_lid)
    tau = 3.0 * u_lid * nx / re + 0.5
    rho0 = torch.ones((ny, nx), device=device)
    u0 = torch.zeros((ny, nx), device=device)
    f = equilibrium(rho0, u0, u0)

    # Bottom, left and right are stationary half-way bounce-back walls.
    # The top row is the moving Zou/He lid.
    wall_mask = torch.zeros((ny, nx), dtype=torch.bool, device=device)
    wall_mask[0, :] = True
    wall_mask[:, 0] = True
    wall_mask[:, -1] = True

    resid_mask = (~wall_mask).clone()
    resid_mask[-1, :] = False

    _, ux_prev, uy_prev = macroscopic(f)
    ux_prev = ux_prev.detach().clone()
    uy_prev = uy_prev.detach().clone()
    last_resid = None
    converged = False
    diverged = False
    actual_steps = 0

    def _step(f):
        f_pre = f
        f = collide_rlbm(f, tau=tau)
        f = stationary_pre_bounce(f_pre, f, wall_mask)
        f = stream(f)
        return zou_he_moving_lid(f, u_lid)

    t0 = time.time()
    for step in range(1, cap + 1):
        f = _step(f)
        actual_steps = step
        if step % check_interval == 0 or step == steps or step == cap:
            if not torch.isfinite(f).all():
                diverged = True
                last_resid = None
                print(f"  step {step}/{cap} DIVERGED", flush=True)
                break
            _, ux, uy = macroscopic(f)
            du = (
                torch.max(
                    torch.abs(ux[resid_mask] - ux_prev[resid_mask]),
                    torch.abs(uy[resid_mask] - uy_prev[resid_mask]),
                )
                .max()
                .item()
            )
            last_resid = du
            ux_prev = ux.detach().clone()
            uy_prev = uy.detach().clone()
            print(
                f"  step {step}/{cap} resid={last_resid:.2e} t={time.time() - t0:.0f}s",
                flush=True,
            )
            if step >= steps and last_resid < resid_tol:
                converged = True
                break

    elapsed = time.time() - t0

    rho, ux, uy = macroscopic(f)
    ux_np, uy_np, u_cl, v_cl, y_pos, x_pos = centreline_profiles(ux, uy, wall_mask, u_lid)
    metrics = compare_profiles(u_cl, v_cl, y_pos, x_pos)

    speed2 = ux_np**2 + uy_np**2
    speed2[0, :] = speed2[-1, :] = np.inf
    speed2[:, 0] = speed2[:, -1] = np.inf
    iy0, ix0 = np.unravel_index(np.argmin(speed2), speed2.shape)
    sub_vortex = [round(ix0 / (nx - 1), 4), round(iy0 / (ny - 1), 4)]

    x_lo, x_hi, y_lo, y_hi = 0.2, 0.85, 0.2, 0.9
    in_reg = (
        (x_pos[None, :] >= x_lo)
        & (x_pos[None, :] <= x_hi)
        & (y_pos[:, None] >= y_lo)
        & (y_pos[:, None] <= y_hi)
    )
    iy1, ix1 = np.unravel_index(np.argmin(np.where(in_reg, speed2, np.inf)), speed2.shape)
    primary_vortex = [round(ix1 / (nx - 1), 4), round(iy1 / (ny - 1), 4)]

    resid_str = "n/a" if last_resid is None else f"{last_resid:.2e}"
    print(
        f"[cavity_re1000 nx={nx} ny={ny}] requested_steps={steps} "
        f"actual_steps={actual_steps} t={elapsed:.0f}s tau={tau:.4f} "
        f"resid={resid_str} converged={converged} diverged={diverged} "
        f"u(0.5,0.5)={metrics['u_mid']:+.5f} "
        f"u_bot={metrics['u_bot']:+.5f} v(0.5,0.5)={metrics['v_mid']:+.5f} "
        f"primary_vortex={primary_vortex} sub_vortex={sub_vortex} "
        f"rmse_u={metrics['rmse_u']:.5f} rmse_v={metrics['rmse_v']:.5f} "
        f"max_abs_dev={metrics['max_abs_dev_pct']:.2f}%",
        flush=True,
    )

    result = {
        "nx": nx,
        "ny": ny,
        "re": re,
        "u_lid": u_lid,
        "tau": round(tau, 6),
        "requested_steps": steps,
        "actual_steps": actual_steps,
        "max_steps": cap,
        "steps": actual_steps,
        "elapsed_s": round(elapsed, 1),
        "last_resid": last_resid,
        "converged": converged,
        "diverged": diverged,
        "u_mid": metrics["u_mid"],
        "u_mid_ghia": -0.0608,
        "u_bot": metrics["u_bot"],
        "v_mid": metrics["v_mid"],
        "v_mid_ghia": 0.02526,
        "primary_vortex": primary_vortex,
        "vortex_ghia": [0.5313, 0.5625],
        "sub_vortex": sub_vortex,
        "rmse_u": metrics["rmse_u"],
        "rmse_v": metrics["rmse_v"],
        "max_abs_dev_u_pct": metrics["max_abs_dev_u_pct"],
        "max_abs_dev_v_pct": metrics["max_abs_dev_v_pct"],
        "max_abs_dev_pct": metrics["max_abs_dev_pct"],
        "u_cl": [round(float(v), 6) for v in u_cl],
        "v_cl": [round(float(v), 6) for v in v_cl],
        "y": [round(float(v), 6) for v in y_pos],
        "x": [round(float(v), 6) for v in x_pos],
    }

    if out_dir:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "result.json").write_text(json.dumps(result, indent=2))
        np.savez(
            out_path / "profiles.npz",
            y=y_pos,
            x=x_pos,
            u_cl=u_cl,
            v_cl=v_cl,
            ux=ux_np,
            uy=uy_np,
            rho=rho.detach().cpu().numpy(),
            ghia_u_y=GHIA_RE1000["y"],
            ghia_u=GHIA_RE1000["u"],
            ghia_v_x=GHIA_RE1000["x"],
            ghia_v=GHIA_RE1000["v"],
        )

    return result


def main():
    ap = argparse.ArgumentParser(description="Lid-driven cavity Re=1000 benchmark")
    ap.add_argument("--nx", type=int, default=65)
    ap.add_argument("--ny", type=int, default=65)
    ap.add_argument("--Re", type=float, default=1000.0)
    ap.add_argument(
        "--u-lid",
        type=float,
        default=None,
        help="lattice lid velocity; default auto-selects a stable value at fixed Re",
    )
    ap.add_argument(
        "--steps", type=int, default=30000, help="minimum steps before convergence may stop the run"
    )
    ap.add_argument(
        "--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="hard cap on total steps"
    )
    ap.add_argument("--resid-tol", type=float, default=THRESH_RESID)
    ap.add_argument("--check-interval", type=int, default=5000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.set_num_threads(1)  # single-thread for reproducibility

    result = run_case(
        nx=args.nx,
        ny=args.ny,
        re=args.Re,
        u_lid=args.u_lid,
        steps=args.steps,
        device=device,
        out_dir=args.out,
        max_steps=args.max_steps,
        resid_tol=args.resid_tol,
        check_interval=args.check_interval,
    )
    verdict = build_verdict(result)

    print(f"\n{'=' * 60}")
    print(f"VERDICT: {verdict['verdict']}")
    print(f"  finite:     {verdict['checks']['finite']}")
    print(
        f"  u_mid error: {verdict['u_mid_error']} (tol={THRESH_ABS_U_MID}) {'✓' if verdict['checks']['u_mid_abs_lt_0.01'] else '✗'}"
    )
    print(
        f"  v_mid error: {verdict['v_mid_error']} (tol={THRESH_ABS_V_MID}) {'✓' if verdict['checks']['v_mid_abs_lt_0.01'] else '✗'}"
    )
    print(
        f"  rmse_u:      {result['rmse_u']:.5f} (tol={THRESH_RMSE_U}) {'✓' if verdict['checks']['rmse_u_lt_0.05'] else '✗'}"
    )
    print(
        f"  max_abs_dev: {result['max_abs_dev_pct']:.2f}% (tol={100 * THRESH_MAX_ABS_DEV:.0f}%) {'✓' if verdict['checks']['max_abs_dev_lt_5pct'] else '✗'}"
    )
    print(
        f"  steady:      {result['last_resid']} < {THRESH_RESID} {'✓' if verdict['checks']['steady_state'] else '✗'}"
    )
    print(f"{'=' * 60}")

    if args.out:
        (Path(args.out) / "verdict.json").write_text(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
