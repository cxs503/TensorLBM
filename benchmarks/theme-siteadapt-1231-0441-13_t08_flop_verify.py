#!/usr/bin/env python3
"""Independent FLOP-accounting verification for the T08 throughput micro-benchmark.

The merged ``benchmarks/t08_perf_regression_micro.py`` reports ``throughput_gflops``
from a theoretical constant ``1834`` FLOP/cell for the packed-form D3Q19 BGK
collision.  This script independently re-derives the per-cell FLOP from the
actual GEMM shapes used by ``tensorlbm.gemm_step`` and quantifies the deviation
against the ``1834`` constant, then runs the same benchmark and reports both the
measured ``steps_per_sec`` and the corrected theoretical throughput with an
explicit ``theoretical`` flag.

Usage:
    python3 benchmarks/theme-siteadapt-1231-0441-13_t08_flop_verify.py \
        [--steps N] [--grid SIZE] [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import math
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

# ---- FLOP accounting (independent re-derivation from the actual GEMM shapes) ----
# The D3Q19 BGK collision in GEMM form is two matrix products plus the K tensor:
#   P @ f            : P is (4, 19), f is (19, N)   -> 4 * 19 * 2 = 152  FLOP/cell
#   M @ [f;rho;J;K]  : M is (19, 29), x is (29, N)  -> 19 * 29 * 2 = 1102 FLOP/cell
#   K_ij = J_i J_j / rho : 6 multiplies + 1 divide  -> 7               FLOP/cell
#   total                                          -> 1261            FLOP/cell
# Streaming is a memory move (no arithmetic), so it is not counted.
# The merged t08 benchmark used 29*29*2 = 1682 for the M product (M is 19x29,
# not 29x29), giving 1834/cell -- a 45.4% overestimate.
FLOP_PER_CELL_PACKED = 1261
FLOP_PER_CELL_T08_CLAIMED = 1834
OVERESTIMATE_RATIO = FLOP_PER_CELL_T08_CLAIMED / FLOP_PER_CELL_PACKED


def _verify_matrix_shapes() -> dict[str, object]:
    """Inspect the actual collision matrices and report their shapes."""
    from tensorlbm import gemm_step as gs

    ker = gs.kernels(0.9)
    p_shape = tuple(ker.P.shape)
    m_shape = tuple(ker.M.shape)
    return {
        "P_shape": list(p_shape),
        "M_shape": list(m_shape),
        "flop_P_per_cell": 2 * p_shape[0] * p_shape[1],
        "flop_M_per_cell": 2 * m_shape[0] * m_shape[1],
        "flop_K_per_cell": 7,
        "actual_total_per_cell": (
            2 * p_shape[0] * p_shape[1] + 2 * m_shape[0] * m_shape[1] + 7
        ),
        "t08_claimed_per_cell": FLOP_PER_CELL_T08_CLAIMED,
        "overestimate_ratio": OVERESTIMATE_RATIO,
    }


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
    theoretical_flops = n_cells * FLOP_PER_CELL_PACKED * 2 * n_steps
    theoretical_throughput_gflops = theoretical_flops / elapsed / 1e9

    # The t08-claimed (uncorrected) value, for the deviation report.
    t08_claimed_flops = n_cells * FLOP_PER_CELL_T08_CLAIMED * 2 * n_steps
    t08_claimed_throughput_gflops = t08_claimed_flops / elapsed / 1e9

    return {
        "grid_size": grid_size,
        "steps": n_steps,
        "dtype": str(dtype),
        "device": str(device),
        "elapsed_s": elapsed,
        "measured_steps_per_sec": steps_per_sec,
        "theoretical_throughput_gflops": theoretical_throughput_gflops,
        "theoretical": True,
        "t08_claimed_throughput_gflops": t08_claimed_throughput_gflops,
        "t08_claimed_flop_per_cell": FLOP_PER_CELL_T08_CLAIMED,
        "corrected_flop_per_cell": FLOP_PER_CELL_PACKED,
        "overestimate_ratio": OVERESTIMATE_RATIO,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="T08 FLOP-accounting verification (independent re-derivation)"
    )
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.steps < 1 or args.grid < 1:
        raise ValueError("steps and grid must be positive integers")

    shapes = _verify_matrix_shapes()
    fp64 = run_benchmark(args.steps, args.grid, dtype=torch.float64)
    bf16 = run_benchmark(args.steps, args.grid, dtype=torch.bfloat16)

    result = {
        "schema": "tensorlbm.siteadapt.t08-flop-verify.v1",
        "task_key": "theme-siteadapt-1231-0441-13",
        "matrix_shapes": shapes,
        "fp64": fp64,
        "bf16": bf16,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(f"results written to {out_path}")
    else:
        print(json.dumps(result, indent=2))

    # Machine-checkable summary
    print(
        f"P={shapes['P_shape']} M={shapes['M_shape']} "
        f"actual={shapes['actual_total_per_cell']} "
        f"t08_claimed={shapes['t08_claimed_per_cell']} "
        f"overestimate={shapes['overestimate_ratio']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
