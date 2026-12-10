#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN benchmark runner (R2 fix).

D3Q19 BGK + BFL interpolated smooth wall + wet-node momentum-exchange ledger.

R2 root-cause fix (vs the R1 naive implementation):
  1. Force measurement: the R1 run.py re-implemented a naive Ladd momentum
     exchange on a 26-neighbour boundary mask.  That kernel carries a large
     parity/transient bias (it reports Fx ~ 188x the steady force for a pure
     uniform flow at t=0, and the R1 verdict was taken after only 100 steps,
     deep in that transient).  This runner instead uses the library's verified
     BFL (Boundary Force Ledger) momentum-exchange measurement
     (tensorlbm.bfl_common.bfl_force_ledger_sparse), the same kernel that the
     verified LBM-SPHERE-DRAG-SN-RE100 tier uses.
  2. Domain / blockage: the R1 domain was 4D x 2D x 2D (19.6% cross-section
     blockage), which over-predicts drag by ~12% even when fully converged.
     This runner defaults to the verified 8D x 7D x 7D domain (1.6% blockage).
  3. Step count: the R1 verdict was taken after 100 steps (transient).  This
     runner defaults to the verified 12000-step run (drag converges by ~8000).

Physics: uniform flow past a sphere, Re = U*D/nu = 100.
Observable: total drag coefficient Cd = Fx / (0.5*rho*U^2*pi*R^2),
window-mean over the last `window_frac` of sampled steps.

Reference (pre-registered, see case.json):
    Cd_ref(Re=100) = 24/100*(1 + 0.15*100^0.687) = 1.087
    (Schiller-Naumann 1933; Clift, Grace & Weber 1978 Table 3.2)

Usage (one-click reproduce, per case.json suggested_command):
    python benchmarks/LBM-SPHERE-DRAG-SN/run.py --D 40 --Re 100 --steps 30000 \
        --device cpu --threads 8
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.bfl_common import (  # noqa: E402
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import (  # noqa: E402
    bounce_back_cells_3d,
    far_field_bc_3d,
)
from tensorlbm.d3q19 import equilibrium3d  # noqa: E402
from tensorlbm.interpolated_bc import compute_q_sphere  # noqa: E402
from tensorlbm.solver3d import (  # noqa: E402
    collide_bgk3d,
    correct_mass3d,
    stream3d_roll,
)


def cd_ref_schiller_naumann(re: float) -> float:
    """Schiller-Naumann drag correlation (pre-registered reference)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_sphere_solid(
    nx: int, ny: int, nz: int, cx: float, cy: float, cz: float, r: float, dev: torch.device
) -> torch.Tensor:
    """Voxelised sphere mask (cell centre inside radius r)."""
    z = torch.arange(nz, dtype=torch.float32, device=dev) + 0.5
    y = torch.arange(ny, dtype=torch.float32, device=dev) + 0.5
    x = torch.arange(nx, dtype=torch.float32, device=dev) + 0.5
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) < r * r


def run_case(args) -> dict:
    dev = torch.device(args.device)
    torch.set_num_threads(max(1, args.threads))

    D = args.D
    Re = args.Re
    steps = args.steps
    R = D / 2.0

    # Lattice params anchored on Re: pick a stable tau, derive nu and u.
    # (R1 used tau=0.515 which is within 3% of the D3Q19 BGK stability limit
    # tau=0.5; the verified tier uses tau=0.56 for robustness.)
    tau = args.tau if args.tau is not None else 0.56
    nu = (tau - 0.5) / 3.0
    u_in = Re * nu / D
    re_eff = u_in * D / nu

    # Domain: lat/up/down in units of D (verified tier: 7/8/7 -> 1.6% blockage).
    nx = int(round((args.up + 1.0 + args.down) * D))
    ny = int(round((args.lat + 1.0 + args.lat) * D))
    nz = int(round((args.lat + 1.0 + args.lat) * D))
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0

    solid = build_sphere_solid(nx, ny, nz, cx, cy, cz, R, dev)
    n_solid = int(solid.sum().item())

    # BFL interpolated smooth wall (fractional-distance q field) + sparse links
    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, dev)
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    n_links = int(links.n_links)
    del bfl_mask, bfl_q

    # Initial condition: uniform flow (equilibrium) everywhere.
    ones = torch.ones(nz, ny, nx, dtype=torch.float32, device=dev)
    f = equilibrium3d(
        ones,
        torch.full((nz, ny, nx), u_in, dtype=torch.float32, device=dev),
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
        device=dev,
    )
    target_mass = float(f.sum().item())
    initial_mass = target_mass

    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=bc_config)

    A = math.pi * R * R
    dpS = 0.5 * u_in**2 * A  # dynamic-pressure reference (rho=1)

    warmup = int(steps * args.warmup_frac)
    sample = max(1, args.sample)
    sample_set = set(range(max(warmup, sample), steps + 1, sample))

    hist = []
    finite = True
    diverged_at = None
    t0 = time.time()
    print(f"[LBM-SPHERE-DRAG-SN] D={D} Re={Re} tau={tau} nu={nu:.5f} u_in={u_in:.5f}", flush=True)
    print(f"  domain={nx}x{ny}x{nz} (x,y,z)  solid={n_solid}  bfl_links={n_links}", flush=True)
    print(
        f"  blockage={math.pi * R * R / (ny * nz) * 100:.2f}%  steps={steps} "
        f"warmup={warmup} sample={sample}",
        flush=True,
    )

    for step in range(1, steps + 1):
        f = collide_bgk3d(f, tau=tau)
        f = bounce_back_cells_3d(f, solid)
        f_pre = f.clone()
        f = stream3d_roll(f)
        f = far_field_fn(f, u_in)
        force3, _ = bfl_force_ledger_sparse(f, f_pre, links)
        f = bfl_bounce_back_sparse(f, f_pre, links)
        del f_pre

        if step in sample_set:
            hist.append(
                {
                    "step": step,
                    "fx": float(force3[0].item()),
                    "cd": float(force3[0].item()) / dpS,
                }
            )

        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)
        if step % 500 == 0:
            if not bool(torch.isfinite(f).all()):
                finite = False
                diverged_at = step
                break
            el = time.time() - t0
            last_cd = hist[-1]["cd"] if hist else float("nan")
            print(
                f"  step {step}/{steps} ({el:.0f}s, {el / step * 1000:.0f} ms/step) "
                f"last_cd={last_cd:.4f}",
                flush=True,
            )

    # Observable: window-mean Cd over the last `window_frac` of samples.
    n_win = max(1, int(len(hist) * args.window_frac))
    win = hist[-n_win:]
    cd_window = float(np.mean([e["cd"] for e in win]))
    cd_prev = (
        float(np.mean([e["cd"] for e in hist[-2 * n_win : -n_win]]))
        if len(hist) >= 2 * n_win
        else None
    )
    drift_pct = (cd_window - cd_prev) / cd_prev * 100.0 if cd_prev else None
    cd_ref = cd_ref_schiller_naumann(re_eff)
    rel_err = (cd_window - cd_ref) / cd_ref
    fx_avg = float(np.mean([e["fx"] for e in win]))
    mass_end = float(f.sum().item())

    result = {
        "case": "LBM-SPHERE-DRAG-SN",
        "round": 2,
        "D": D,
        "Re": Re,
        "re_eff": re_eff,
        "tau": tau,
        "nu": nu,
        "u_in": u_in,
        "domain": f"{nx}x{ny}x{nz}",
        "blockage_pct": math.pi * R * R / (ny * nz) * 100.0,
        "solid_cells": n_solid,
        "bfl_links": n_links,
        "steps": steps if finite else diverged_at,
        "diverged": not finite,
        "warmup": warmup,
        "n_samples": len(hist),
        "n_window": n_win,
        "Fx_avg": fx_avg,
        "Cd": cd_window,
        "Cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "Cd_ref": cd_ref,
        "rel_error": rel_err,
        "within_tol": abs(rel_err) <= args.tol,
        "mass_drift": (mass_end - initial_mass) / initial_mass,
        "sim_time_s": time.time() - t0,
    }

    out_dir = Path(__file__).parent
    with open(out_dir / "results.json", "w") as fh:
        json.dump(result, fh, indent=2)
    print(
        f"\nResult: Cd={cd_window:.6f}  Ref={cd_ref:.6f}  "
        f"rel_err={rel_err * 100:+.3f}%  within_{args.tol * 100:.0f}%="
        f"{abs(rel_err) <= args.tol}",
        flush=True,
    )
    print(f"Verdict: {'PASS' if abs(rel_err) <= args.tol else 'FAIL'}", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--D", type=int, default=40)
    ap.add_argument("--Re", type=int, default=100)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument(
        "--tau", type=float, default=None, help="lattice relaxation time (default 0.56, stable)"
    )
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--lat",
        type=float,
        default=3.0,
        help="lateral padding in units of D (verified tier: 3 -> 7D box)",
    )
    ap.add_argument(
        "--up", type=float, default=3.0, help="upstream padding in units of D (verified tier: 3)"
    )
    ap.add_argument(
        "--down",
        type=float,
        default=4.0,
        help="downstream padding in units of D (verified tier: 4)",
    )
    ap.add_argument("--warmup_frac", type=float, default=0.5)
    ap.add_argument("--window_frac", type=float, default=0.2)
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--tol", type=float, default=0.08)
    args = ap.parse_args()
    run_case(args)


if __name__ == "__main__":
    main()
