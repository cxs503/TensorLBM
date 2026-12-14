#!/usr/bin/env python3
"""TensorLBM GPU weak/strong scaling benchmark.

Tests weak and strong scaling of the GPU core-path solver (DistributedGPUCorePathSolver
when CUDA is available, GPUCorePathSolver on CPU as fallback).

Usage
-----
# Full run (requires CUDA for true multi-GPU):
    python benchmarks/tensorlbm_gpu_scaling.py --full

# Quick run (CI scale):
    python benchmarks/tensorlbm_gpu_scaling.py --quick

# Force CPU mode (no CUDA):
    python benchmarks/tensorlbm_gpu_scaling.py --cpu

Run output is written to outputs/tensorlbm-gpu-bench/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

# Ensure src is on path
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[0]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.gpu_core_path import (  # noqa: E402
    DistributedGPUCorePathSolver,
    GPUCorePathConfig,
    GPUCorePathSolver,
)

OUT = REPO_ROOT / "outputs" / "tensorlbm-gpu-bench"


def run_single_gpu_scaling(cfg: GPUCorePathConfig, steps: int) -> dict:
    """Run a single-GPU case and return timing info."""
    solver = GPUCorePathSolver(cfg)
    t0 = time.perf_counter()
    solver.step(steps)
    elapsed = time.perf_counter() - t0
    cells = cfg.nx * cfg.ny * cfg.nz
    return {
        "cells": cells,
        "steps": steps,
        "elapsed_s": elapsed,
        "mlups": cells * steps / elapsed / 1e6 if elapsed > 0 else 0.0,
        "device": str(solver.device),
        "backend": solver.backend,
    }


def run_distributed_scaling(
    global_nx: int, ny: int, nz: int, world_size: int, steps: int, tau: float = 0.8
) -> dict:
    """Run a distributed (multi-GPU) case.

    Decomposes in x-direction: each rank gets local_nx = global_nx // world_size.
    """
    if not torch.cuda.is_available():
        return {
            "status": "SKIPPED",
            "reason": "CUDA not available on this host",
            "world_size": world_size,
        }

    if global_nx % world_size != 0:
        return {
            "status": "ERROR",
            "reason": f"global_nx ({global_nx}) not divisible by world_size ({world_size})",
            "world_size": world_size,
        }

    # Initialize distributed
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            backend="nccl", init_method="env://", rank=0, world_size=1
        )  # dummy for single rank

    cfg = GPUCorePathConfig(
        nx=global_nx,
        ny=ny,
        nz=nz,
        tau=tau,
        steps=steps,
        init="parabolic",
        precision="FP64FP64",
        backend="eager",
        label=f"scaling_nx{global_nx}_ny{ny}_ws{world_size}",
    )

    solver = DistributedGPUCorePathSolver(cfg, rank=0, world_size=world_size)
    t0 = time.perf_counter()
    solver.step(steps)
    elapsed = time.perf_counter() - t0
    local_cells = solver.local_nx * cfg.ny * cfg.nz
    return {
        "status": "OK",
        "global_nx": global_nx,
        "local_nx": solver.local_nx,
        "world_size": world_size,
        "cells_per_rank": local_cells,
        "total_cells": global_nx * cfg.ny * cfg.nz,
        "steps": steps,
        "elapsed_s": elapsed,
        "mlups": local_cells * steps / elapsed / 1e6 if elapsed > 0 else 0.0,
        "device": str(solver.local.device),
    }


def test_strong_scaling(quick: bool = False) -> list[dict]:
    """Strong scaling: fixed problem size, increasing ranks/GPUs.

    Uses a channel case with fixed ny, nz, and total nx.
    """
    results = []
    # Base case: nx=64, ny=18, nz=8
    nx_base = 64
    ny = 18
    nz = 8
    steps = 200 if quick else 500

    # Single GPU baseline
    cfg = GPUCorePathConfig(
        nx=nx_base,
        ny=ny,
        nz=nz,
        tau=0.8,
        steps=steps,
        init="parabolic",
        precision="FP64FP64",
        backend="eager",
        label="strong_nx64_ny18",
    )
    base = run_single_gpu_scaling(cfg, steps)
    base["scaling_type"] = "strong"
    base["nx"] = nx_base
    base["ny"] = ny
    base["nz"] = nz
    base["world_size"] = 1
    base["efficiency"] = 1.0  # baseline
    results.append(base)
    print(f"Strong scaling baseline (1 rank): {base['mlups']:.2f} MLUPS, {base['elapsed_s']:.2f}s")

    # Try multi-GPU if CUDA available
    if torch.cuda.is_available():
        for ws in [2, 4]:  # Try 2 and 4 GPUs
            if ws > torch.cuda.device_count():
                print(f"Skipping ws={ws}: only {torch.cuda.device_count()} GPUs available")
                continue
            res = run_distributed_scaling(nx_base, ny, nz, ws, steps)
            res["scaling_type"] = "strong"
            res["nx"] = nx_base
            res["ny"] = ny
            res["nz"] = nz
            if res["status"] == "OK":
                res["efficiency"] = res["mlups"] / base["mlups"] if base["mlups"] > 0 else 0.0
                print(
                    f"Strong scaling (ws={ws}): {res['mlups']:.2f} MLUPS, "
                    f"efficiency={res['efficiency']:.2%}"
                )
            else:
                print(f"Strong scaling (ws={ws}): {res['status']} - {res.get('reason', '')}")
            results.append(res)
    else:
        print("Multi-GPU strong scaling skipped: no CUDA")
        for ws in [2, 4]:
            results.append(
                {
                    "scaling_type": "strong",
                    "nx": nx_base,
                    "ny": ny,
                    "nz": nz,
                    "world_size": ws,
                    "status": "SKIPPED",
                    "reason": "CUDA not available",
                }
            )

    return results


def test_weak_scaling(quick: bool = False) -> list[dict]:
    """Weak scaling: fixed work per rank, increasing total problem size.

    Each rank handles nx_per_rank=16 cells in x-direction.
    """
    results = []
    ny = 18
    nz = 8
    nx_per_rank = 16
    steps = 200 if quick else 500

    # Single rank baseline
    nx_base = nx_per_rank
    cfg = GPUCorePathConfig(
        nx=nx_base,
        ny=ny,
        nz=nz,
        tau=0.8,
        steps=steps,
        init="parabolic",
        precision="FP64FP64",
        backend="eager",
        label="weak_nx16_ny18",
    )
    base = run_single_gpu_scaling(cfg, steps)
    base["scaling_type"] = "weak"
    base["nx"] = nx_base
    base["ny"] = ny
    base["nz"] = nz
    base["world_size"] = 1
    base["efficiency"] = 1.0  # baseline
    results.append(base)
    print(f"Weak scaling baseline (1 rank): {base['mlups']:.2f} MLUPS, {base['elapsed_s']:.2f}s")

    # Try multi-GPU if CUDA available
    if torch.cuda.is_available():
        for ws in [2, 4]:
            if ws > torch.cuda.device_count():
                print(f"Skipping ws={ws}: only {torch.cuda.device_count()} GPUs available")
                continue
            global_nx = nx_per_rank * ws
            res = run_distributed_scaling(global_nx, ny, nz, ws, steps)
            res["scaling_type"] = "weak"
            res["nx"] = global_nx
            res["ny"] = ny
            res["nz"] = nz
            if res["status"] == "OK":
                res["efficiency"] = res["mlups"] / base["mlups"] if base["mlups"] > 0 else 0.0
                print(
                    f"Weak scaling (ws={ws}): {res['mlups']:.2f} MLUPS, "
                    f"efficiency={res['efficiency']:.2%}"
                )
            else:
                print(f"Weak scaling (ws={ws}): {res['status']} - {res.get('reason', '')}")
            results.append(res)
    else:
        print("Multi-GPU weak scaling skipped: no CUDA")
        for ws in [2, 4]:
            results.append(
                {
                    "scaling_type": "weak",
                    "nx": nx_per_rank * ws,
                    "ny": ny,
                    "nz": nz,
                    "world_size": ws,
                    "status": "SKIPPED",
                    "reason": "CUDA not available",
                }
            )

    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TensorLBM GPU weak/strong scaling benchmark")
    run_size = ap.add_mutually_exclusive_group()
    run_size.add_argument("--quick", action="store_true", help="CI scale (shorter runs)")
    run_size.add_argument(
        "--full", dest="quick", action="store_false", help="Use the default full run size"
    )
    ap.set_defaults(quick=False)
    ap.add_argument("--cpu", action="store_true", help="Force CPU mode (no CUDA)")
    ap.add_argument("--strong", action="store_true", help="Run strong scaling only")
    ap.add_argument("--weak", action="store_true", help="Run weak scaling only")
    args = ap.parse_args(argv)

    if args.cpu:
        print("Forcing CPU mode (no CUDA)")
        torch.cuda.is_available = lambda: False  # noqa: E731

    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    payload = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "platform": sys.platform,
        },
        "strong_scaling": [],
        "weak_scaling": [],
    }

    if not args.weak:
        payload["strong_scaling"] = test_strong_scaling(args.quick)

    if not args.strong:
        payload["weak_scaling"] = test_weak_scaling(args.quick)

    payload["environment"]["wall_clock_s"] = time.perf_counter() - t_start

    out_file = OUT / "scaling_results.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_file.relative_to(REPO_ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
