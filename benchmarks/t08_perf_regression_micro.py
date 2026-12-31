"""T08 FP64/Mixed-Precision Throughput Micro-Benchmark.

CI-friendly micro benchmark for TensorLBM GEMM paths.
Runs a small grid (16^3) for a few steps (50) and measures throughput.
Outputs results to JSON.

Usage:
    python3 benchmarks/t08_perf_regression_micro.py [--steps N] [--grid SIZE]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

# Ensure the source is importable
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tensorlbm.gemm_step import differentiable_step_gemm


def create_random_state(grid_size: int, device: str = "cpu", dtype: torch.dtype = torch.float64):
    """Create a random D3Q19 population field."""
    q = 19
    nx, ny, nz = grid_size, grid_size, grid_size
    f = torch.rand((q, nz, ny, nx), device=device, dtype=dtype)
    # Normalize to sum to 1 (density)
    f = f / f.sum(dim=0, keepdim=True)
    return f


def run_benchmark(steps: int, grid_size: int, device: str = "cpu", dtype: torch.dtype = torch.float64):
    """Run the GEMM step benchmark."""
    f = create_random_state(grid_size, device, dtype)
    tau = torch.tensor(0.9, device=device, dtype=dtype)
    
    # Warmup
    for _ in range(5):
        f = differentiable_step_gemm(f, tau)
    
    # Benchmark
    start_time = time.perf_counter()
    for _ in range(steps):
        f = differentiable_step_gemm(f, tau)
    end_time = time.perf_counter()
    
    elapsed = end_time - start_time
    n_cells = grid_size ** 3
    n_steps = steps
    # D3Q19 has 19 directions
    # More accurate: P @ f (4x19 @ 19xN) + M @ [f;rho;J;K] (29x29 @ 29xN)
    # P @ f: 4*19*N*2 = 152N
    # M @ [f;rho;J;K]: 29*29*N*2 = 1682N
    # Total: ~1834N per step
    flops_per_step = n_cells * 1834 * 2  # FMA counts as 2 flops
    total_flops = flops_per_step * n_steps
    throughput_gflops = total_flops / elapsed / 1e9
    
    return {
        "grid_size": grid_size,
        "steps": n_steps,
        "dtype": str(dtype),
        "device": str(device),
        "elapsed_s": elapsed,
        "throughput_gflops": throughput_gflops,
        "steps_per_sec": n_steps / elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description="T08 FP64/Mixed-Precision Throughput Micro-Benchmark")
    parser.add_argument("--steps", type=int, default=50, help="Number of steps to run")
    parser.add_argument("--grid", type=int, default=16, help="Grid size (N^3)")
    parser.add_argument("--output", type=str, default="results.json", help="Output JSON file")
    args = parser.parse_args()
    
    results = {}
    
    # FP64 Benchmark
    print("Running FP64 benchmark...")
    fp64_result = run_benchmark(args.steps, args.grid, device="cpu", dtype=torch.float64)
    results["fp64"] = fp64_result
    print(f"FP64: {fp64_result['throughput_gflops']:.2f} GFLOPS, {fp64_result['steps_per_sec']:.1f} steps/s")
    
    # BF16 Benchmark (if supported)
    if torch.cuda.is_available() or (hasattr(torch, 'bfloat16') and torch.tensor([1.0], dtype=torch.bfloat16).device.type == 'cpu'):
        print("Running BF16 benchmark...")
        try:
            bf16_result = run_benchmark(args.steps, args.grid, device="cpu", dtype=torch.bfloat16)
            results["bf16"] = bf16_result
            print(f"BF16: {bf16_result['throughput_gflops']:.2f} GFLOPS, {bf16_result['steps_per_sec']:.1f} steps/s")
        except Exception as e:
            print(f"BF16 benchmark failed: {e}")
            results["bf16"] = {"error": str(e)}
    else:
        print("BF16 not supported on this device, skipping.")
        results["bf16"] = {"skipped": "device not supported"}
    
    # Save results
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {output_path}")
    return results


if __name__ == "__main__":
    main()
