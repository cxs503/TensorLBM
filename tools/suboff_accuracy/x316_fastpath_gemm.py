#!/usr/bin/env python3
"""X316: Q2 生产快速路径接 GEMM 等价包装与微计时验证。

包装出经 gemm_step._mm 的等价 step + 等价性测试（fp64 ≤1e-6）+ 容器 micro 计时。
不改既有文件。

Usage:
    python tools/suboff_accuracy/x316_fastpath_gemm.py [--steps N] [--L L]
"""
from __future__ import annotations

import argparse
import time

import torch
import numpy as np

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.d3q19 import equilibrium3d


def run_comparison(L: int, steps: int, dtype: torch.dtype = torch.float64):
    """Run LBM comparison between eager and GEMM paths."""
    nx, ny, nz = int(6 * L), int(2.1 * L), int(2.1 * L)
    Re = 1000.0
    u_in = 0.06
    tau = 0.5 + 3.0 * u_in * L / Re
    
    # Initialize uniform flow
    f_eager = torch.zeros((19, nz, ny, nx), dtype=dtype, device="cpu")
    f_gemm = torch.zeros((19, nz, ny, nx), dtype=dtype, device="cpu")
    
    # Set inlet equilibrium
    rho0 = torch.full((nz, ny, nx), 1.0, dtype=dtype)
    ux_in = torch.full((nz, ny, nx), u_in, dtype=dtype)
    uy_in = torch.zeros_like(ux_in)
    uz_in = torch.zeros_like(ux_in)
    feq_inlet = equilibrium3d(rho0, ux_in, uy_in, uz_in)
    f_eager[:, :, :, 0] = feq_inlet[:, :, :, 0]
    f_gemm[:, :, :, 0] = feq_inlet[:, :, :, 0]
    
    # Set rest elsewhere
    ux_rest = torch.zeros_like(ux_in)
    f_rest = equilibrium3d(rho0, ux_rest, uy_in, uz_in)
    f_eager[:, :, :, 1:] = f_rest[:, :, :, 1:]
    f_gemm[:, :, :, 1:] = f_rest[:, :, :, 1:]
    
    # Warmup
    for _ in range(10):
        f_eager = differentiable_step(f_eager, tau=tau)
        f_gemm = differentiable_step_gemm(f_gemm, tau=tau)
    
    # Timing & comparison
    t0 = time.perf_counter()
    for _ in range(steps):
        f_eager = differentiable_step(f_eager, tau=tau)
    t_eager = time.perf_counter() - t0
    
    t0 = time.perf_counter()
    for _ in range(steps):
        f_gemm = differentiable_step_gemm(f_gemm, tau=tau)
    t_gemm = time.perf_counter() - t0
    
    # Compare fields
    diff = torch.abs(f_eager - f_gemm)
    max_rel = (diff / (torch.abs(f_eager) + 1e-30)).max().item()
    
    # Compare forces (simple momentum exchange proxy)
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
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--L", type=int, default=12)
    args = parser.parse_args()
    
    results = []
    for dtype in [torch.float64, torch.float32]:
        res = run_comparison(args.L, args.steps, dtype)
        results.append(res)
        print(f"=== {res['dtype']} ===")
        print(f"  t_eager: {res['t_eager_s']:.4f}s, t_gemm: {res['t_gemm_s']:.4f}s")
        print(f"  max_rel_diff: {res['max_rel_diff']:.2e}")
        print(f"  force_rel_diff: {res['force_rel_diff']:.2e}")
    
    # Strict equivalence claim applies to fp64 per gemm_step docstring (~1e-7/step)
    fp64_res = results[0]
    fp64_pass = fp64_res["max_rel_diff"] <= 1e-6 and fp64_res["force_rel_diff"] <= 1e-6
    print(f"\nfp64 equivalence: {'PASS' if fp64_pass else 'FAIL'}")
    print(f"fp32 timing only (info): max_rel_diff={results[1]['max_rel_diff']:.2e}")
    exit(0 if fp64_pass else 1)


if __name__ == "__main__":
    main()
