#!/usr/bin/env python3
"""One-click reproducible runner for benchmark LBM-WALL-SHEAR-H32.

H=32 plane Poiseuille -- wall shear stress via the link-table momentum
exchange (the H=8/16-PASS rung's refined tier).

This benchmark does NOT re-implement the solver: it reuses the verified
TensorLBM harness ``benchmarks/LBM-WALL-SHEAR-MOMENTUM-EXCHANGE/run.py``
(itself built on ``benchmarks/verified/couette_poiseuille/run.py`` -- D2Q9
BGK + Guo body force + pre-streaming half-way bounce-back, ghost rows 0 and
ny-1, streamwise periodicity) and pins the H=32 case parameters
(Gx = 0.001, tau = 0.8, nx = 8, ny = 34, 50000 steps).

Reference (step 0 of the benchmark protocol, independently re-derived in the
H=8/16 PASS verdict -- not transcribed):
  Steady plane Poiseuille under a uniform body force Gx:

      nu*u''(y) + Gx = 0,   u(0) = u(H) = 0
      u(y)  = Gx/(2*nu) * y * (H - y)
      tau(y) = nu*u'(y) = Gx*(y - H/2)   ->   wall shear tau_w = Gx*H/2

  With Gx = 0.001:  H = 32 -> tau_w = 0.016 (lattice units rho*u^2; rho = 1).
  The wall shear is set by the global momentum balance and is independent of
  nu/tau (the nu cancels in nu * (Gx/nu) * H/2).

Wall shear extraction (Ladd 1994 momentum exchange over the wall links):
  tau_w = (1/L_x) * | sum_{i in wall links} 2*c_ix*f_i |, with f_i the
  post-collision population in the wall-adjacent fluid row (row 1 at the
  bottom wall, row ny-2 at the top wall), L_x = nx.

Grid convention: no-slip planes at y = 0.5 and y = ny - 1.5, so H = ny - 2;
H = 32 uses ny = 34.

Usage::

    PYTHONPATH=src python benchmarks/LBM-WALL-SHEAR-H32/run.py \
        --H 32 --Gx 0.001 --tau 0.8 --steps 50000 --out runs/wall_shear_h32.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

# --- reuse the H=8/16 PASS runner (no re-implementation) ---------------------
_me_path = _REPO / "benchmarks" / "LBM-WALL-SHEAR-MOMENTUM-EXCHANGE" / "run.py"
_spec = importlib.util.spec_from_file_location("wall_shear_me_harness", _me_path)
_me = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_me)

run_one = _me.run_one


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--Gx", type=float, default=0.001)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--nx", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--out", default="runs/wall_shear_h32.json")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = run_one(args.H, args.Gx, args.tau, args.nx, args.steps, args.device)
    print(
        f"H={res['H']:<3d} ny={res['ny']:<3d} tau_w_ref={res['tau_w_ref']:.6e} "
        f"tau_w_got={res['tau_w_got']:.6e} rel_err={res['tau_w_rel_err']:.4%} "
        f"steady_drift={res['steady_drift_1000']:.3e} "
        f"profile_L2={res['profile_l2_rel_err']:.3e} walltime={res['walltime_s']:.1f}s"
    )

    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
