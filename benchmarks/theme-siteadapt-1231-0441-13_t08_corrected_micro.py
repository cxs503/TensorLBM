#!/usr/bin/env python3
"""Corrected T08 FP64/Mixed-Precision throughput micro-benchmark (landed fix).

The merged ``benchmarks/t08_perf_regression_micro.py`` reports
``throughput_gflops`` from a theoretical constant ``1834`` FLOP/cell for the
packed-form D3Q19 BGK collision -- an overestimate of 45.4% (the M product is
``19 x 29``, not ``29 x 29``; see ``theme-siteadapt-1231-0441-13_t08_flop_verify.py``
for the independent re-derivation).  This version:

* reports the *measured* ``steps_per_sec`` / ``elapsed_s`` as the primary
  regression metric (measured useful work);
* reports ``theoretical_throughput_gflops`` with the *corrected* FLOP
  constant (``1261`` FLOP/cell for the packed-form D3Q19 BGK collision) and
  an explicit ``"theoretical": true`` flag -- a theoretical-peak value is a
  calibration denominator, never a measured useful-work claim;
* keeps the same CLI and JSON schema shape as the merged benchmark so the
  existing ``test_t08_perf_regression.py`` regression gate still passes.

Usage:
    python3 benchmarks/theme-siteadapt-1231-0441-13_t08_corrected_micro.py \
        [--steps N] [--grid SIZE] [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

# Ensure the source is importable
syssrc = os.path.join(os.path.dirname(__file__), "..", "src")
if syssrc not in sys.path:
    sys.path.insert(0, syssrc)

from tensorlbm.gemm_step import differentiable_step_gemm

# Corrected per-cell FLOP constant for the packed-form D3Q19 BGK collision
# (independent of the t08 comment; see the verification script):
#   P @ f            = 4 * 19 * 2 = 152
#   M @ [f;rho;J;K]  = 19 * 29 * 2 = 1102   (M is 19x29, not 29x29)
#   K_ij = J_i J_j / rho = 6 + 1 = 7
#   total            = 1261
# Streaming is a memory move (no arithmetic), so it is not counted.
FLOP_PER_CELL_PACKED = 1261


def create_random_state(
    grid_size: int, device: str = "cpu", dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    """Create a random D3Q19 population field."""
    q = 19
    nx, ny, nz = grid_size, grid_size, grid_size
    f = torch.rand((q, nz, ny, nx), device=device, dtype=dtype)
    f = f / f.sum(dim=0, keepdim=True)
    return f


def run_benchmark(
    steps: int, grid_size: int, device: str = "cpu", dtype: torch.dtype = torch.float64
) -> dict[str, object]:
    """Run the GEMM step benchmark; report measured + corrected-theoretical."""
    f = create_random_state(grid_size, device, dtype)
    tau = torch.tensor(0.9, device=device, dtype=dtype)

    # Warmup
    for _ in range(5):
        f = differentiable_step_gemm(f, tau)

    # Benchmark (measured)
    start_time = time.perf_counter()
    for _ in range(steps):
        f = differentiable_step_gemm(f, tau)
    end_time = time.perf_counter()

    elapsed = end_time - start_time
    n_cells = grid_size**3
    n_steps = steps

    # Measured useful work (primary regression metric).
    steps_per_sec = n_steps / elapsed

    # Corrected theoretical throughput -- a calibration denominator only.
    # The FLOP constant is the *actual* packed-form collision arithmetic
    # (1261/cell), not the merged benchmark's overestimated 1834/cell.
    flops_per_step = n_cells * FLOP_PER_CELL_PACKED
    total_flops = flops_per_step * n_steps
    theoretical_gflops = total_flops / elapsed / 1e9

    return {
        "grid_size": grid_size,
        "steps": n_steps,
        "dtype": str(dtype),
        "device": str(device),
        "elapsed_s": elapsed,
        "steps_per_sec": steps_per_sec,
        "theoretical_throughput_gflops": theoretical_gflops,
        "theoretical": True,
        "flop_per_cell": FLOP_PER_CELL_PACKED,
        "note": (
            "theoretical_throughput_gflops is a calibration denominator "
            "(corrected 1261 FLOP/cell); the measured regression metric is "
            "steps_per_sec."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Corrected T08 FP64/Mixed-Precision Throughput Micro-Benchmark"
    )
    parser.add_argument("--steps", type=int, default=50, help="Number of steps to run")
    parser.add_argument("--grid", type=int, default=16, help="Grid size (N^3)")
    parser.add_argument("--output", type=str, default="results.json", help="Output JSON file")
    args = parser.parse_args()

    if args.steps < 1 or args.grid < 1:
        raise ValueError("steps and grid must be positive integers")

    results: dict[str, object] = {}

    # FP64 Benchmark
    print("Running FP64 benchmark...")
    fp64_result = run_benchmark(args.steps, args.grid, device="cpu", dtype=torch.float64)
    results["fp64"] = fp64_result
    print(
        f"FP64: {fp64_result['theoretical_throughput_gflops']:.2f} theoretical GFLOPS, "
        f"{fp64_result['steps_per_sec']:.1f} steps/s (measured)"
    )

    # BF16 Benchmark (if supported)
    if torch.cuda.is_available() or (
        hasattr(torch, "bfloat16")
        and torch.tensor([1.0], dtype=torch.bfloat16).device.type == "cpu"
    ):
        print("Running BF16 benchmark...")
        try:
            bf16_result = run_benchmark(
                args.steps, args.grid, device="cpu", dtype=torch.bfloat16
            )
            results["bf16"] = bf16_result
            print(
                f"BF16: {bf16_result['theoretical_throughput_gflops']:.2f} theoretical GFLOPS, "
                f"{bf16_result['steps_per_sec']:.1f} steps/s (measured)"
            )
        except Exception as exc:
            print(f"BF16 benchmark failed: {exc}")
            results["bf16"] = {"error": str(exc)}
    else:
        print("BF16 not supported on this device, skipping.")
        results["bf16"] = {"skipped": "device not supported"}

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print(f"Results saved to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
