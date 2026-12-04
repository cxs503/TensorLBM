#!/usr/bin/env python3
"""One-click reproducible runner for benchmark LBM-POISEUILLE-FORCE-CORRECTED.

Physics
-------
D2Q9 BGK + Guo (2002) force term drives a steady plane Poiseuille flow in a
streamwise-periodic channel (height H, x-periodic) with half-way bounce-back
no-slip walls.  The benchmark verifies two things:

1. **Velocity profile** -- the numerical wall-normal profile u(y) must match
   the analytic steady Poiseuille parabola

       u(y) = Gx/(2*nu) * y * (H - y)          (Guo et al. 2002, Eq. 2.13)

   to a max relative error <= 3 % (the spec tolerance).  With the Guo source
   term the discrete-lattice forcing error is removed, so at H=32 the profile
   error is expected to be well below 1 %.

2. **Wall shear stress** -- measured by the *indirect-addressing link table*
   (Ladd 1994 momentum exchange: sum 2*c_ix*f_i over the wall links, normalised
   by the wall length).  The analytic momentum balance gives

       tau_w = nu * du/dy|_wall = Gx*H/2 = 0.001*32/2 = 0.016   (per wall)

   independent of nu (the shear is set by the force balance, not the
   viscosity).  Total shear over both walls = 0.032.

Reference check (step 0 of the benchmark protocol, independently re-derived):
  * nu = (tau - 0.5)/3 = (0.8 - 0.5)/3 = 0.1  (D2Q9 BGK standard relation).
    The spec field ``nu_lb = 0.016667`` is NOT self-consistent with ``tau=0.8``
    (it would imply tau = 0.5 + 3*0.016667 = 0.55); the run uses tau=0.8 and
    therefore nu=0.1 for the analytic profile.  This is recorded in
    verdict.notes (原值 -> 核对值).
  * u_max = Gx*H^2/(8*nu) = 0.001*32^2/(8*0.1) = 1.28
  * u_bar = Gx*H^2/(12*nu) = 0.001*32^2/(12*0.1) = 0.85333...
  * tau_w = Gx*H/2 = 0.016 (per wall), independent of nu.

Grid convention: half-way bounce-back places the no-slip planes at y = 0.5 and
y = ny - 1.5, so the channel height is H = ny - 2 (ny = 34 for H = 32).  The
analytic profile is evaluated at the same half-way wall positions (no
re-calibration, no extrapolation).

Usage::

    PYTHONPATH=src python benchmarks/LBM-POISEUILLE-FORCE-CORRECTED/run.py \
        --H 32 --Gx 0.001 --tau 0.8 --steps 50000 --device cpu
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

torch.set_grad_enabled(False)

# --- reuse the verified couette_poiseuille harness (no re-implementation) ----
_cp_path = _REPO / "benchmarks" / "verified" / "couette_poiseuille" / "run.py"
_spec = importlib.util.spec_from_file_location("couette_poiseuille_harness", _cp_path)
_cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cp)

make_state = _cp.make_state
guo_source = _cp.guo_source
apply_bounce_back = _cp.apply_bounce_back

from tensorlbm.d2q9 import C, equilibrium, macroscopic  # noqa: E402
from tensorlbm.solver import stream  # noqa: E402

# D2Q9 direction groups (see tensorlbm.d2q9.C)
_Y_UP = (2, 5, 6)  # c_y = +1 (links from the bottom wall into the fluid)
_Y_DOWN = (4, 7, 8)  # c_y = -1 (links from the top wall into the fluid)

STEADY_DRIFT_TOL = 1e-6  # spec: profile drift < 1e-6 over 1000 steps
CHECKPOINT = 1000


def wall_shear_link_table(f_post: torch.Tensor, nx: int) -> dict:
    """Wall shear stress via the indirect-addressing link-table momentum exchange.

    ``f_post`` is the post-collision distribution (the state the bounce-back
    acts on).  For each wall, sum 2*c_ix*f_i over the links that connect the
    wall-adjacent fluid row to the wall, and normalise by the wall length.
    Returns signed values (negative = wall drags the fluid in -x) and the
    mean magnitude.
    """
    c = C.to(device=f_post.device, dtype=torch.float64)
    cx = c[:, 0]
    ny = f_post.shape[1]

    # Bottom wall: links from fluid row 1 into the wall (c_y = -1).
    f_bot = f_post[list(_Y_DOWN), 1, :].to(torch.float64)  # (3, nx)
    tau_bot = float((2.0 * cx[list(_Y_DOWN)].unsqueeze(1) * f_bot).sum()) / nx

    # Top wall: links from fluid row ny-2 into the wall (c_y = +1).
    f_top = f_post[list(_Y_UP), ny - 2, :].to(torch.float64)  # (3, nx)
    tau_top = float((2.0 * cx[list(_Y_UP)].unsqueeze(1) * f_top).sum()) / nx

    return {
        "tau_w_bottom_signed": tau_bot,
        "tau_w_top_signed": tau_top,
        "tau_w_bottom": abs(tau_bot),
        "tau_w_top": abs(tau_top),
        "tau_w_mean": 0.5 * (abs(tau_bot) + abs(tau_top)),
    }


def run_one(H: int, Gx: float, tau: float, nx: int, steps: int, device: str) -> dict:
    """Run one channel height H (ny = H + 2) and extract profile + wall shear."""
    ny = H + 2  # half-way bounce-back: no-slip planes at y=0.5 and y=ny-1.5
    dev = torch.device(device)
    torch.manual_seed(0)
    nu = (tau - 0.5) / 3.0

    f = make_state(ny, nx, dev)
    fluid = slice(1, ny - 1)  # ghost rows are buffers, not fluid mass
    mass0 = float(f[:, fluid, :].sum())

    u_prev: torch.Tensor | None = None
    steady_drift = float("inf")

    t0 = time.perf_counter()
    for step in range(steps):
        rho, ux, uy = macroscopic(f)
        ux_star = ux + 0.5 * Gx / rho  # Guo half-force velocity shift
        feq = equilibrium(rho, ux_star, uy)
        f = f + (feq - f) / tau + guo_source(ux_star, Gx, tau, dev)
        apply_bounce_back(f, rho, 0.0, dev)  # u_wall = 0: pure Poiseuille
        f = stream(f)
        if (step + 1) % CHECKPOINT == 0:
            u_now = ux[fluid, :].mean(dim=1).to(torch.float64)
            if u_prev is not None:
                steady_drift = float((u_now - u_prev).abs().max())
            u_prev = u_now
    walltime = time.perf_counter() - t0

    # --- wall shear from the post-collision state ----------------------------
    rho, ux, uy = macroscopic(f)
    ux_star = ux + 0.5 * Gx / rho
    feq = equilibrium(rho, ux_star, uy)
    f_post = f + (feq - f) / tau + guo_source(ux_star, Gx, tau, dev)
    ws = wall_shear_link_table(f_post, nx)

    # --- profile comparison (primary metric) ----------------------------------
    rows = torch.arange(1, ny - 1, device=dev)
    y_star = rows.to(torch.float64) - 0.5  # wall planes at 0.5 and ny-1.5
    u_num = ux[fluid, :].mean(dim=1).to(torch.float64)
    u_exact = (Gx / (2.0 * nu)) * y_star * (H - y_star)

    # max relative error of the profile, normalised by the analytic peak
    # (infinity-norm relative error; the standard LBM channel metric)
    u_scale = float(u_exact.abs().max())
    profile_max_rel = float((u_num - u_exact).abs().max()) / u_scale if u_scale > 0.0 else 0.0
    # L2 relative error of the whole profile
    denom = float(torch.linalg.vector_norm(u_exact))
    profile_l2 = (
        float(torch.linalg.vector_norm(u_num - u_exact)) / denom if denom > 0.0 else 0.0
    )
    # pointwise max relative error (near-wall points where u_exact->0 dominate;
    # reported as a secondary diagnostic only)
    pw_rel = (u_num - u_exact).abs() / u_exact.abs().clamp_min(1e-12)
    profile_pw_max_rel = float(pw_rel.max())

    mass1 = float(f[:, fluid, :].sum())
    mass_drift = abs(mass1 - mass0) / mass0

    tau_w_ref = Gx * H / 2.0
    tau_w_got = ws["tau_w_mean"]
    tau_w_rel_err = abs(tau_w_got - tau_w_ref) / abs(tau_w_ref)

    return {
        "H": H,
        "ny": ny,
        "nx": nx,
        "tau": tau,
        "nu": nu,
        "Gx": Gx,
        "steps": steps,
        "walltime_s": walltime,
        "steady_drift_1000": steady_drift,
        "steady_ok": bool(steady_drift < STEADY_DRIFT_TOL),
        "mass_drift": mass_drift,
        "u_max_num": float(u_num.max()),
        "u_max_exact": float(u_scale),
        "u_bar_num": float(u_num.mean()),
        "u_bar_exact": float(Gx * H * H / (12.0 * nu)),
        "profile_l2_rel_err": profile_l2,
        "profile_max_rel_err": profile_max_rel,
        "profile_pw_max_rel_err": profile_pw_max_rel,
        "tau_w_ref": tau_w_ref,
        "tau_w_total_ref": 2.0 * tau_w_ref,
        "tau_w_bottom": ws["tau_w_bottom"],
        "tau_w_top": ws["tau_w_top"],
        "tau_w_got": tau_w_got,
        "tau_w_total_got": ws["tau_w_bottom"] + ws["tau_w_top"],
        "tau_w_rel_err": tau_w_rel_err,
        "profile": {
            "y_star": [float(v) for v in y_star],
            "u_num": [float(v) for v in u_num],
            "u_exact": [float(v) for v in u_exact],
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--Gx", type=float, default=0.001)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--nx", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--out", default="runs/poiseuille_force_corrected")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = run_one(args.H, args.Gx, args.tau, args.nx, args.steps, args.device)
    print(
        f"H={res['H']} ny={res['ny']} nx={res['nx']} tau={res['tau']} nu={res['nu']:.6f} "
        f"Gx={res['Gx']} steps={res['steps']}"
    )
    print(
        f"profile_max_rel_err = {res['profile_max_rel_err']:.6f} "
        f"(tol 0.03)"
    )
    print(
        f"profile_L2_rel_err   = {res['profile_l2_rel_err']:.6f}   "
        f"u_max_num={res['u_max_num']:.6f} u_max_exact={res['u_max_exact']:.6f}"
    )
    print(
        f"tau_w_ref={res['tau_w_ref']:.6f} tau_w_got={res['tau_w_got']:.6f} "
        f"rel_err={res['tau_w_rel_err']:.4%} "
        f"tau_w_total_ref={res['tau_w_total_ref']:.6f} tau_w_total_got={res['tau_w_total_got']:.6f}"
    )
    print(
        f"steady_drift={res['steady_drift_1000']:.3e} steady_ok={res['steady_ok']} "
        f"mass_drift={res['mass_drift']:.3e} walltime={res['walltime_s']:.1f}s"
    )

    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
