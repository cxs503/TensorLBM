#!/usr/bin/env python3
"""X365: Q2 production fast-path GEMM equivalence verification (production configuration).

Fills the gap identified by X323: X316 only tested the periodic chain (2/8 production
operators), not the actual production SUBOFF chain with soft geometry, boundaries, probe,
and soft bounce-back.

This tool creates a GEMM-wrapped production chain and verifies numerical equivalence
with the eager production chain on the same SUBOFF soft geometry.

Lane: X365
Target: X316 (Q2 fast-path GEMM wrapper, PR#4724)
Scenario: suboff
Serves: pending-card (SUBOFF main anchor C_T relative to experiment error)

Usage:
    python tools/suboff_accuracy/x365_fastpath_gemm_production.py [--steps N] [--L L]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import numpy as np

# Add src to path
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorlbm.autograd_path import (
    differentiable_step,
    InletSpec,
    OutletSpec,
    WallSpec,
)
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.suboff_ad import SuboffAdGeometry, SuboffGrid
from tensorlbm.d3q19 import equilibrium3d


def run_production_comparison(L, steps, dtype, device="cpu"):
    """Run production chain comparison between eager and GEMM paths.
    
    Production chain (suboff_fast_cpu docstring, 8 operators):
    1. BGK collision (all cells)
    2. soft NoDynamics mix w*f_col + (1-w)*f
    3. pull streaming
    4. free-slip lateral walls
    5. equilibrium inlet
    6. copy outlet
    7. probe (post-stream/post-BC/pre-bounce-back)
    8. soft bounce-back w*probe + (1-w)*probe[opp]
    """
    nx, ny, nz = int(6 * L), int(2.1 * L), int(2.1 * L)
    Re = 1000.0
    u_in = 0.06
    tau = 0.5 + 3.0 * u_in * L / Re
    
    # Create grid and soft geometry (production configuration)
    grid = SuboffGrid.big(L)
    mults = {"l_over_d_mult": 1.0, "nose_len_mult": 1.0, "stern_len_mult": 1.0}
    soft = SuboffAdGeometry(
        grid=grid,
        mults=mults,
        epsilon=0.5,
        device=device,
        dtype=dtype,
    )
    
    # Create inlet/outlet/walls specs (production configuration)
    inlet = InletSpec(ux=u_in, rho0=1.0)
    outlet = OutletSpec(method="copy")
    walls = WallSpec(method="free-slip")
    
    # Initialize uniform equilibrium field (production default)
    rho0 = torch.full((nz, ny, nx), 1.0, dtype=dtype, device=device)
    ux_in = torch.full((nz, ny, nx), u_in, dtype=dtype, device=device)
    uy_in = torch.zeros_like(ux_in)
    uz_in = torch.zeros_like(ux_in)
    feq = equilibrium3d(rho0, ux_in, uy_in, uz_in)
    f_eager = feq.clone()
    f_gemm = feq.clone()
    
    # Warmup (10 steps)
    for _ in range(10):
        f_eager = differentiable_step(
            f_eager, tau=tau, soft=soft,
            inlet=inlet, outlet=outlet, walls=walls,
        )
        f_gemm = differentiable_step_gemm(
            f_gemm, tau=tau, soft=soft,
            inlet=inlet, outlet=outlet, walls=walls,
        )
    
    # Timing & comparison
    t0 = time.perf_counter()
    for _ in range(steps):
        f_eager = differentiable_step(
            f_eager, tau=tau, soft=soft,
            inlet=inlet, outlet=outlet, walls=walls,
        )
    t_eager = time.perf_counter() - t0
    
    t0 = time.perf_counter()
    for _ in range(steps):
        f_gemm = differentiable_step_gemm(
            f_gemm, tau=tau, soft=soft,
            inlet=inlet, outlet=outlet, walls=walls,
        )
    t_gemm = time.perf_counter() - t0
    
    # Compare final fields
    diff = torch.abs(f_eager - f_gemm)
    max_rel = (diff / (torch.abs(f_eager) + 1e-30)).max().item()
    
    # Compare forces using momentum exchange proxy
    fx_e = (f_eager[2] - f_eager[8]).sum().item()
    fx_g = (f_gemm[2] - f_gemm[8]).sum().item()
    force_rel = abs(fx_e - fx_g) / (abs(fx_e) + 1e-30)
    
    return {
        "L": L, "steps": steps, "dtype": str(dtype),
        "t_eager_s": t_eager, "t_gemm_s": t_gemm,
        "max_rel_diff": max_rel, "force_rel_diff": force_rel,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--L", type=int, default=12)
    args = parser.parse_args()
    
    results = []
    for dtype in [torch.float64, torch.float32]:
        try:
            res = run_production_comparison(args.L, args.steps, dtype)
            results.append(res)
            print(f"=== {res['dtype']} ===")
            print(f"  t_eager: {res['t_eager_s']:.4f}s, t_gemm: {res['t_gemm_s']:.4f}s")
            print(f"  max_rel_diff: {res['max_rel_diff']:.2e}")
            print(f"  force_rel_diff: {res['force_rel_diff']:.2e}")
        except Exception as e:
            print(f"=== {dtype} === FAILED: {e}")
            results.append({"dtype": str(dtype), "error": str(e)})
    
    # Check fp64 pass
    fp64_res = results[0]
    if "error" not in fp64_res:
        fp64_pass = fp64_res["max_rel_diff"] <= 1e-6 and fp64_res["force_rel_diff"] <= 1e-5
        print(f"\nfp64 equivalence: {'PASS' if fp64_pass else 'FAIL'}")
        print(f"fp32 timing only (info): max_rel_diff={results[1].get('max_rel_diff', 'N/A')}")
    else:
        fp64_pass = False
        print(f"\nfp64: FAILED ({fp64_res['error']})")
    
    # Write results JSON
    out_path = os.path.join(REPO, "docs", "suboff_accuracy", "X365_production_gemm_equiv.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "lane": "X365",
            "target": "X316 (Q2 fast-path GEMM wrapper, PR#4724)",
            "hypothesis": "Production SUBOFF chain GEMM-wrapped vs eager equivalence",
            "results": results,
            "fp64_pass": fp64_pass,
        }, f, indent=2)
    print(f"Results written to {out_path}")
    
    exit(0 if fp64_pass else 1)


if __name__ == "__main__":
    main()
