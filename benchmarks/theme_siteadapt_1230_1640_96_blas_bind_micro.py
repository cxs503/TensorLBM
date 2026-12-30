#!/usr/bin/env python3
"""Micro benchmark for BLAS thread-binding effects on D3Q19 collision GEMM.

Measures the per-thread median wall time of a single `torch.mm(19, 19, N)`
call under two binding configurations:

1. **unbound**: default BLAS thread placement (no OMP_PROC_BIND / OMP_PLACES)
2. **close-bound**: OMP_PROC_BIND=close, OMP_PLACES=cores

Each configuration runs in its own subprocess to avoid thread-pool
contamination.  The parent collects the per-thread median wall time, picks
the recommended configuration (lowest median) and computes the binding
penalty ratio (unbound / close-bound).

Generic and site-free: the machine is described only by its instruction-set
family (arm64 / x86-64 / other); no node name, account, queue or path is
recorded.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

SCHEMA_VERSION = "tensorlbm.siteadapt.t12.blas_bind_micro.v1"
DEFAULT_SEED = 20261229
GEMM_SHAPES = ((19, 19, 4096), (19, 19, 65536))
DEFAULT_REPEATS = 7
DEFAULT_WARMUP = 3
WORKER_TIMEOUT_S = 120.0
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_max_duration(value: object) -> None:
    if value is None:
        return
    if not _is_finite_number(value) or value < 0:
        raise ValueError("max_duration_s must be None or a finite non-negative number")


def _validate_git_sha(value: object) -> None:
    if value is None:
        return
    if (
        not isinstance(value, str)
        or len(value) != 40
        or not all(c in "0123456789abcdef" for c in value)
    ):
        raise ValueError("git_sha must be a 40-char lowercase hex string or None")


def _worker_mode(
    threads: int,
    gemm_shape: tuple[int, int, int],
    repeats: int,
    warmup: int,
    binding: str,
    seed: int,
    max_duration_s: float | None,
) -> dict:
    """Run a single worker subprocess with the given binding configuration.

    Args:
        threads: number of threads for both torch and BLAS
        gemm_shape: (M, K, N) for torch.mm(A, B) where A is (M, K) and B is (K, N)
        repeats: number of timed repeats
        warmup: number of warmup repeats (not timed)
        binding: "unbound" or "close"
        seed: random seed for tensor initialization
        max_duration_s: optional budget in seconds

    Returns:
        JSON-serializable dict with timing results
    """
    M, K, N = gemm_shape

    # Build environment
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["PYTHONPATH"] = str(SRC)

    if binding == "close":
        env["OMP_PROC_BIND"] = "close"
        env["OMP_PLACES"] = "cores"
    else:
        # Unbound: explicitly unset binding to ensure default behavior
        env.pop("OMP_PROC_BIND", None)
        env.pop("OMP_PLACES", None)

    # Build the worker script
    worker_code = f'''
import os, sys, json, time, random, statistics
import torch

os.environ["OMP_NUM_THREADS"] = "{threads}"
os.environ["OPENBLAS_NUM_THREADS"] = "{threads}"
os.environ["MKL_NUM_THREADS"] = "{threads}"
{"os.environ['OMP_PROC_BIND'] = 'close'" if binding == "close" else ""}
{"os.environ['OMP_PLACES'] = 'cores'" if binding == "close" else ""}

torch.set_num_threads({threads})
random.seed({seed})

M, K, N = {M}, {K}, {N}
repeats = {repeats}
warmup = {warmup}

# Initialize tensors
torch.manual_seed({seed})
A = torch.randn(M, K, dtype=torch.float64)
B = torch.randn(K, N, dtype=torch.float64)

# Warmup
for _ in range(warmup):
    _ = torch.mm(A, B)

# Timed repeats
times = []
for _ in range(repeats):
    start = time.perf_counter()
    _ = torch.mm(A, B)
    end = time.perf_counter()
    times.append((end - start) * 1000)  # ms

median_ms = statistics.median(times)
print(json.dumps({{
    "median_ms": round(median_ms, 6),
    "times_ms": [round(t, 6) for t in times],
    "repeats": repeats,
    "warmup": warmup,
    "threads": {threads},
    "shape": [M, K, N],
    "binding": "{binding}",
}}))
'''

    # Run the worker
    result = subprocess.run(
        [sys.executable, "-c", worker_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=WORKER_TIMEOUT_S,
    )

    if result.returncode != 0:
        return {
            "error": result.stderr[:500] if result.stderr else "unknown error",
            "binding": binding,
            "threads": threads,
            "shape": [M, K, N],
        }

    try:
        return json.loads(result.stdout.strip())
    except json.JSONDecodeError:
        return {
            "error": f"invalid JSON output: {result.stdout[:200]}",
            "binding": binding,
            "threads": threads,
            "shape": [M, K, N],
        }


def _machine_info() -> dict:
    """Return generic machine info (no site-specific details)."""
    try:
        families = {
            "x86_64": "x86-64",
            "aarch64": "arm64",
            "armv7l": "armv7",
            "loongarch64": "loongarch64",
        }
        machine = platform.machine()
        isa_family = families.get(machine, "other")
    except Exception:
        isa_family = "other"

    try:
        n_cores = len(os.sched_getaffinity(0))
    except Exception:
        n_cores = -1

    return {
        "isa_family": isa_family,
        "allowed_cores": n_cores,
    }


def run_benchmark(
    threads_list: list[int] | None = None,
    gemm_shapes: list[tuple[int, int, int]] | None = None,
    repeats: int = DEFAULT_REPEATS,
    warmup: int = DEFAULT_WARMUP,
    seed: int = DEFAULT_SEED,
    max_duration_s: float | None = None,
    out: str | None = None,
) -> dict:
    """Run the BLAS binding micro benchmark.

    Args:
        threads_list: list of thread counts to test (default: [1, 4, 16, 64])
        gemm_shapes: list of (M, K, N) shapes to test (default: GEMM_SHAPES)
        repeats: number of timed repeats per arm
        warmup: number of warmup repeats per arm
        seed: random seed
        max_duration_s: optional budget in seconds
        out: output file path (optional)

    Returns:
        JSON-serializable dict with benchmark results
    """
    if threads_list is None:
        threads_list = [1, 4, 16, 64]

    if gemm_shapes is None:
        gemm_shapes = list(GEMM_SHAPES)

    machine = _machine_info()

    # Run all arms
    all_results: list[dict] = []
    for threads in threads_list:
        for shape in gemm_shapes:
            for binding in ("unbound", "close"):
                result = _worker_mode(
                    threads=threads,
                    gemm_shape=shape,
                    repeats=repeats,
                    warmup=warmup,
                    binding=binding,
                    seed=seed,
                    max_duration_s=max_duration_s,
                )
                result["threads"] = threads
                result["shape"] = list(shape)
                all_results.append(result)

    # Compute recommendations
    recommendations: list[dict] = []
    for shape in gemm_shapes:
        shape_key = f"gemm:{shape[0]}x{shape[1]}x{shape[2]}"
        shape_results = [r for r in all_results if r["shape"] == list(shape) and "median_ms" in r]

        # Group by threads
        by_threads: dict[int, dict[str, float]] = {}
        for r in shape_results:
            t = r["threads"]
            if t not in by_threads:
                by_threads[t] = {}
            by_threads[t][r["binding"]] = r["median_ms"]

        # Find best binding per thread count
        best_per_thread: dict[int, tuple[str, float]] = {}
        for t, bindings in by_threads.items():
            best_binding = min(bindings, key=bindings.get)
            best_per_thread[t] = (best_binding, bindings[best_binding])

        # Find overall best
        if best_per_thread:
            overall_best_thread = min(best_per_thread, key=lambda t: best_per_thread[t][1])
            overall_best_binding, overall_best_time = best_per_thread[overall_best_thread]

            # Compute binding penalty ratio (unbound / close-bound at same thread count)
            binding_ratios: list[float] = []
            for t, bindings in by_threads.items():
                if "unbound" in bindings and "close" in bindings and bindings["close"] > 0:
                    ratio = bindings["unbound"] / bindings["close"]
                    binding_ratios.append(ratio)

            recommendations.append({
                "workload": shape_key,
                "best_threads": overall_best_thread,
                "best_binding": overall_best_binding,
                "best_median_ms": overall_best_time,
                "binding_penalty_ratio": (
                    round(statistics.median(binding_ratios), 4) if binding_ratios else None
                ),
                "binding_ratios_by_thread": {
                    str(t): round(ratio, 4)
                    for t, ratio in sorted(
                        {
                            t: (
                                by_threads[t]["unbound"] / by_threads[t]["close"]
                                if by_threads[t]["close"] > 0
                                else None
                            )
                            for t in by_threads
                        }.items()
                    )
                    if ratio is not None
                },
            })

    report = {
        "schema": SCHEMA_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "machine": machine,
        "config": {
            "threads_list": threads_list,
            "gemm_shapes": [list(s) for s in gemm_shapes],
            "repeats": repeats,
            "warmup": warmup,
            "seed": seed,
            "max_duration_s": max_duration_s,
        },
        "results": all_results,
        "recommendations": recommendations,
    }

    if out:
        with open(out, "w") as fp:
            json.dump(report, fp, indent=2, allow_nan=False)
        print(f"WROTE {out} arms={len(all_results)}", flush=True)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="BLAS thread-binding micro benchmark for D3Q19 collision GEMM"
    )
    parser.add_argument("--out", type=str, help="Output JSON file path")
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 4, 16, 64],
        help="Thread counts to test (default: 1 4 16 64)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Number of timed repeats (default: {DEFAULT_REPEATS})",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Number of warmup repeats (default: {DEFAULT_WARMUP})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=None,
        help="Optional budget in seconds per arm",
    )
    args = parser.parse_args()

    _validate_max_duration(args.max_duration_s)

    report = run_benchmark(
        threads_list=args.threads,
        repeats=args.repeats,
        warmup=args.warmup,
        seed=args.seed,
        max_duration_s=args.max_duration_s,
        out=args.out,
    )

    # Print summary
    print("\n=== BLAS Binding Summary ===", flush=True)
    for rec in report["recommendations"]:
        print(
            f"  {rec['workload']}: best_threads={rec['best_threads']}, "
            f"best_binding={rec['best_binding']}, "
            f"best_median_ms={rec['best_median_ms']:.4f}, "
            f"binding_penalty_ratio={rec['binding_penalty_ratio']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
