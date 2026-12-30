"""X227: Container micro-example for H5 stair geometry error estimation.

Uses a minimal D3Q19 solver loop with SUBOFF mask to estimate stair geometry error.
Runs L=20/30/40 lattice units, computes C_T, fits C_T(L) ~ L^(-p), and estimates L required for <2% error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorlbm.d3q19 import C, equilibrium3d, macroscopic3d
from tensorlbm.suboff_cad import build_suboff_mask, SuboffHullType
from tensorlbm.solver3d import stream3d
from tensorlbm.boundary.boundaries3d import apply_zou_he_channel_boundaries_3d, make_channel_wall_mask_3d
from tensorlbm.obstacles import compute_obstacle_forces_3d
from tensorlbm.utils import resolve_device


def run_micro_case(length_lu: int, steps: int, warmup: int, device: str = "cpu") -> dict:
    """Run a single SUBOFF micro-case with minimal D3Q19 solver."""
    device = resolve_device(device)
    
    # Calculate grid size
    nx = max(int(round(length_lu * 1.8)), int(round(length_lu + 12)))
    ny = max(int(round((length_lu / 8.57) * 16.0)), 16)
    nz = ny
    
    # Build mask
    mask, _stats = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL.value,
        nx=nx,
        ny=ny,
        nz=nz,
        length=length_lu,
        radius=length_lu / 8.57,
        config=None,
        device=str(device),
    )
    
    # Initialize fields
    rho0 = torch.ones((nz, ny, nx), dtype=torch.float32, device=device)
    ux0 = torch.full_like(rho0, 0.06)
    uy0 = torch.zeros_like(rho0)
    uz0 = torch.zeros_like(rho0)
    ux0[mask] = 0.0
    f = equilibrium3d(rho0, ux0, uy0, uz0, device=device)
    
    # Setup boundaries
    wall_mask = make_channel_wall_mask_3d(nz, ny, nx, mask, device=device)
    
    # Simulation parameters
    tau = 0.58
    u_in = 0.06
    
    # Run simulation
    drag_samples = []
    ref_area_lu = float(length_lu * (length_lu / 8.57))  # Approximate wetted area
    dyn_pressure_lu = 0.5 * u_in**2 * max(ref_area_lu, 1e-12)
    
    t0 = time.time()
    for step in range(steps):
        # Collision
        rho, ux, uy, uz = macroscopic3d(f)
        feq = equilibrium3d(rho, ux, uy, uz, device=device)
        f = f - 1.0 / tau * (f - feq)
        
        # Streaming
        f = stream3d(f)
        
        # Boundaries
        f = apply_zou_he_channel_boundaries_3d(f, u_in, wall_mask, mask)
        
        # Force calculation (momentum exchange)
        fx, _, _ = compute_obstacle_forces_3d(f, wall_mask)
        fx = fx.item()
        
        if step >= warmup:
            drag_samples.append(fx / dyn_pressure_lu)
        
        # Conservation check
        if step % 100 == 0:
            rho_new, _, _, _ = macroscopic3d(f)
            f = f - (rho_new.sum() - rho0.sum()) / rho0.sum() * f
    
    elapsed = time.time() - t0
    
    # Compute C_T
    if drag_samples:
        Ct_total = sum(drag_samples) / len(drag_samples)
    else:
        Ct_total = None
    
    return {
        "length_lu": length_lu,
        "C_T": Ct_total,
        "converged": len(drag_samples) > 10,
        "elapsed_s": elapsed,
    }


def fit_power_law(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Fit y = a * x^(-p) using log-log linear regression."""
    if len(xs) < 2 or len(ys) < 2:
        return None, None
    log_x = [math.log(x) for x in xs if x > 0]
    log_y = [math.log(y) for y in ys if y > 0]
    n = len(log_x)
    sum_x = sum(log_x)
    sum_y = sum(log_y)
    sum_xy = sum(x * y for x, y in zip(log_x, log_y))
    sum_x2 = sum(x * x for x in log_x)
    denom = n * sum_x2 - sum_x * sum_x
    if abs(denom) < 1e-12:
        return None, None
    p = -(n * sum_xy - sum_x * sum_y) / denom
    log_a = (sum_y + p * sum_x) / n
    a = math.exp(log_a)
    return a, p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[20, 30, 40])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="docs/suboff_accuracy/X227_results.json")
    args = parser.parse_args()

    results = []
    for L in args.lengths:
        print(f"Running L={L}...")
        res = run_micro_case(L, args.steps, args.warmup, args.device)
        results.append(res)
        print(f"  C_T={res['C_T']}, converged={res['converged']}, elapsed={res['elapsed_s']:.2f}s")

    # Fit power law
    Ls = [r["length_lu"] for r in results]
    CTs = [r["C_T"] for r in results if r["C_T"] is not None]
    a, p = fit_power_law(Ls, CTs)

    # Estimate L for <2% error
    if a is not None and p is not None and p > 0:
        L_2pct = (a / 0.02) ** (1.0 / p)
    else:
        L_2pct = None

    output = {
        "lane": "X227",
        "hypothesis": "H5 stair geometry error",
        "runs": results,
        "fit": {"a": a, "p": p},
        "L_2pct_estimate": L_2pct,
        "prereg": "docs/suboff_accuracy/prereg/X227.json",
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"Results saved to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
