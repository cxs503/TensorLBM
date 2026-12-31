"""Q2: Audit fastpath GEMM equivalence vs canonical gemm_step._mm.

Container micro-verification: L=40, 150 steps, D3Q19 BGK.
Compares tensorlbm.mixed_ad.mixed_mm (canonical dispatcher, default _mm backend)
with direct torch.mm (fastpath-style) on the exact collision matrices P and M.
Reports max rel err per step and overall stationarity diagnostics.

Usage: python tools/suboff_accuracy/x264_fastpath_gemm.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

# Ensure src is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tensorlbm import gemm_step as gs
from tensorlbm.suboff_fast_cpu import SuboffGrid
from tensorlbm.d3q19 import C as C3D
from tensorlbm.mixed_ad import mixed_mm


def setup_case(L: float = 40.0, Re: float = 1000.0, u_in: float = 0.06, eps: float = 0.5) -> tuple:
    """Setup a small SUBOFF case for container micro-run."""
    grid = SuboffGrid.big(L)
    tau = 0.5 + 3.0 * u_in * L / Re
    return grid, tau, L, Re, u_in, eps


def run_gemm_collision(f, P_mat, M_mat, tau, use_canonical: bool = True):
    """Run BGK collision using either canonical mixed_mm or direct torch.mm."""
    f2 = f.view(19, -1)
    
    # [rho, J] = P @ f
    if use_canonical:
        rhoJ = mixed_mm(P_mat, f2)
    else:
        rhoJ = torch.mm(P_mat, f2)
        
    rho = rhoJ[0]
    Jx, Jy, Jz = rhoJ[1], rhoJ[2], rhoJ[3]
    
    # K_ij = J_i J_j / rho
    K = torch.empty((6, f2.shape[1]), dtype=f.dtype, device=f.device)
    K[0] = Jx * Jx / rho
    K[1] = Jy * Jy / rho
    K[2] = Jz * Jz / rho
    K[3] = Jx * Jy / rho
    K[4] = Jx * Jz / rho
    K[5] = Jy * Jz / rho
    
    # f_col = M @ [f; rho; J; K]
    # rho is (N,), J is (3, N), K is (6, N) -> cat to (10, N)
    F = torch.cat([f2, rho.unsqueeze(0), rhoJ[1:], K], dim=0)
    
    if use_canonical:
        f_col = mixed_mm(M_mat, F)
    else:
        f_col = torch.mm(M_mat, F)
        
    return f_col.view(19, f.shape[1], f.shape[2], f.shape[3])


def main():
    print("X264: Fastpath GEMM equivalence audit")
    grid, tau, L, Re, u_in, eps = setup_case(L=40.0, Re=1000.0, u_in=0.06, eps=0.5)
    nzl, ny, nx = grid.nz, grid.ny, grid.nx
    
    # Initialize f (uniform equilibrium)
    rho0 = 1.0
    f = gs.equilibrium_plane(rho0, u_in, 0.0, 0.0, dtype=torch.float64).expand(19, nzl, ny, nx).contiguous()
    
    # Fluid weight (simplified: all fluid for micro-run to focus on GEMM)
    w = torch.ones((nzl, ny, nx), dtype=torch.float64, device="cpu")
    
    # Matrices
    P_mat, M_mat = gs.moment_matrices(tau, dtype=torch.float64, device="cpu")
    
    results = []
    max_rel_err = 0.0
    all_finite = True
    
    start_time = time.time()
    
    for step in range(150):
        # Canonical step
        f_col_can = run_gemm_collision(f, P_mat, M_mat, tau, use_canonical=True)
        f_eq = gs.equilibrium_plane(rho0, u_in, 0.0, 0.0, dtype=torch.float64).expand(19, nzl, ny, nx)
        f_can = f - (f_col_can - f_eq) / tau
        
        # Fastpath-like step (direct torch.mm)
        f_col_fp = run_gemm_collision(f, P_mat, M_mat, tau, use_canonical=False)
        f_fp = f - (f_col_fp - f_eq) / tau
        
        # Compare collision outputs
        diff = (f_col_can - f_col_fp).abs()
        denom = f_col_can.abs().max()
        if denom > 0:
            rel_err = (diff / denom).max().item()
        else:
            rel_err = diff.max().item()
        
        if rel_err > max_rel_err:
            max_rel_err = rel_err
        
        if not torch.isfinite(f_col_can).all() or not torch.isfinite(f_col_fp).all():
            all_finite = False
            print(f"Step {step}: NON-FINITE detected")
        
        results.append({
            "step": step,
            "max_rel_err": rel_err,
            "can_finite": torch.isfinite(f_col_can).all().item(),
            "fp_finite": torch.isfinite(f_col_fp).all().item()
        })
        
        # Update f for next step (use canonical for stability)
        f = f_can.clone()
    
    elapsed = time.time() - start_time
    
    # Stationarity check (last 20% of steps)
    window = max(1, 150 // 5)
    last_steps = results[-window:]
    cts = [r["max_rel_err"] for r in last_steps]
    mean_ct = sum(cts) / len(cts)
    
    print(f"Steps: 150")
    print(f"Elapsed: {elapsed:.2f} s")
    print(f"Max rel err (all steps): {max_rel_err:.2e}")
    print(f"Mean rel err (last {window} steps): {mean_ct:.2e}")
    print(f"All finite: {all_finite}")
    
    # Verdict
    passed = max_rel_err <= 1e-6 and all_finite
    print(f"Verdict: {'PASS' if passed else 'FAIL'} (threshold 1e-6)")
    
    # Save results
    os.makedirs("docs/suboff_accuracy", exist_ok=True)
    out_path = "docs/suboff_accuracy/X264_fastpath_gemm.json"
    with open(out_path, "w") as f_out:
        json.dump({
            "lane": "X264",
            "task_key": "theme-suboff-1230-1924-97",
            "steps": 150,
            "L": L,
            "Re": Re,
            "max_rel_err": max_rel_err,
            "mean_rel_err_last_window": mean_ct,
            "all_finite": all_finite,
            "elapsed_s": elapsed,
            "verdict": "PASS" if passed else "FAIL",
            "threshold": "1e-6",
            "stationary": "not_checked_micro",
            "note": "container micro-run; L=40, 150 steps; fastpath torch.mm vs canonical mixed_mm"
        }, f_out, indent=2)
    
    print(f"Results saved to {out_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
