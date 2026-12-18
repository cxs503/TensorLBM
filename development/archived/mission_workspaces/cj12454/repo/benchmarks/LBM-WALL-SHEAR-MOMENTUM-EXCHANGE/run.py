#!/usr/bin/env python3
"""One-click reproducible runner for benchmark LBM-WALL-SHEAR-MOMENTUM-EXCHANGE.

Reuses the existing TensorLBM harness
``benchmarks/verified/couette_poiseuille/run.py`` (same D2Q9 BGK + Guo forcing
+ pre-streaming half-way bounce-back path, ghost rows 0 and ny-1) -- this
benchmark does not re-implement the solver; it pins the case parameters
(Gx = 0.001, tau = 0.8, 50000 steps) and adds the wall-shear (link-table
momentum-exchange) extraction.

Reference (step 0 of the benchmark protocol, independently re-derived):
  Steady plane Poiseuille under a uniform body force Gx:

      nu*u''(y) + Gx = 0,   u(0) = u(H) = 0
      u(y)  = Gx/(2*nu) * y * (H - y)
      tau(y) = nu*u'(y) = Gx*(y - H/2)   ->   wall shear tau_w = Gx*H/2

  With Gx = 0.001:  H = 8  -> tau_w = 0.004 ;  H = 16 -> tau_w = 0.008
  (lattice units rho*u^2; rho = 1).  Recomputed in-environment, not transcribed.
  The wall shear is set by the global momentum balance and is independent of
  nu/tau (the nu cancels in nu * (Gx/nu) * H/2).

Wall shear extraction (Ladd 1994 momentum exchange over the wall links):
  The bounce-back reflects every population that streams from the fluid into
  the wall, so the momentum handed to the wall per link is 2*c_i*f_i.  The
  wall shear stress is the tangential (x) component of that exchange summed
  over the wall links and normalised by the wall length L_x = nx:

      tau_w = (1/L_x) * | sum_{i in wall links} 2*c_ix*f_i |

  with f_i the post-collision population in the wall-adjacent fluid row
  (row 1 at the bottom wall, row ny-2 at the top wall).  In the steady state
  this must equal the momentum-balance value Gx*H/2.

Grid convention: the no-slip planes sit at y = 0.5 and y = ny - 1.5, so the
channel height is H = ny - 2; the rungs H = 8 and H = 16 use ny = 10 and 18.

Usage::

    PYTHONPATH=src python benchmarks/LBM-WALL-SHEAR-MOMENTUM-EXCHANGE/run.py \
        --H 8 --H2 16 --Gx 0.001 --tau 0.8 --steps 50000 --out runs/wall_shear_momentum_exchange
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
    """Wall shear stress via the link-table momentum exchange (Ladd 1994).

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
    """Run one channel height H (ny = H + 2) and extract the wall shear."""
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

    # --- profile comparison (secondary diagnostics) ---------------------------
    rows = torch.arange(1, ny - 1, device=dev)
    y_star = rows.to(torch.float64) - 0.5  # wall planes at 0.5 and ny-1.5
    u_num = ux[fluid, :].mean(dim=1).to(torch.float64)
    u_exact = (Gx / (2.0 * nu)) * y_star * (H - y_star)
    denom = float(torch.linalg.vector_norm(u_exact))
    profile_l2 = float(torch.linalg.vector_norm(u_num - u_exact)) / denom if denom > 0.0 else 0.0

    mass1 = float(f[:, fluid, :].sum())
    mass_drift = abs(mass1 - mass0) / mass0

    tau_w_ref = Gx * H / 2.0
    tau_w_got = ws["tau_w_mean"]
    rel_err = abs(tau_w_got - tau_w_ref) / abs(tau_w_ref)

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
        "profile_l2_rel_err": profile_l2,
        "u_max_num": float(u_num.max()),
        "u_max_exact": float(u_exact.max()),
        "tau_w_ref": tau_w_ref,
        "tau_w_bottom": ws["tau_w_bottom"],
        "tau_w_top": ws["tau_w_top"],
        "tau_w_got": tau_w_got,
        "tau_w_rel_err": rel_err,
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
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--H2", type=int, default=16)
    ap.add_argument("--Gx", type=float, default=0.001)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--nx", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--out", default="runs/wall_shear_momentum_exchange")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    for H in (args.H, args.H2):
        res = run_one(H, args.Gx, args.tau, args.nx, args.steps, args.device)
        results[f"H{H}"] = res
        print(
            f"H={H:<3d} ny={res['ny']:<3d} tau_w_ref={res['tau_w_ref']:.6e} "
            f"tau_w_got={res['tau_w_got']:.6e} rel_err={res['tau_w_rel_err']:.4%} "
            f"steady_drift={res['steady_drift_1000']:.3e} "
            f"profile_L2={res['profile_l2_rel_err']:.3e} walltime={res['walltime_s']:.1f}s"
        )

    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
