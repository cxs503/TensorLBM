"""Per-iteration witnessed GEMM microbenchmark for the T08 regression contract.

The previous T08 witness checked only the final timed iteration.  A stateful
kernel could therefore skip the earlier timed calls and still pass.  This
runner times each matmul separately and checks every timed output against an
independent float64 einsum reference.  Input generation and reference work are
outside the timed region, so the reported throughput is matmul-only.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

SCHEMA_VERSION = "tensorlbm.siteadapt.t08.strict_witness.v1"
KIND = "cpu_gemm_strict_witness_micro"
DEFAULT_SEED = 20261230
DEFAULT_RUNS = 2
DEFAULT_TARGET_S = 0.05
MIN_ITERATIONS = 3
MAX_ITERATIONS = 256
WARMUP_ITERATIONS = 1
WITNESS_NAME = "independent_einsum_f64_relative_l2_per_iteration"
TIMING_SCOPE = "matmul_only_per_iteration"

LABELS: tuple[tuple[str, int, int, int, torch.dtype], ...] = (
    ("FP64_64x64x64", 64, 64, 64, torch.float64),
    ("FP64_128x128x128", 128, 128, 128, torch.float64),
    ("FP64_256x256x256", 256, 256, 256, torch.float64),
    ("BF16_64x64x64", 64, 64, 64, torch.bfloat16),
    ("BF16_128x128x128", 128, 128, 128, torch.bfloat16),
    ("FP16_64x64x64", 64, 64, 64, torch.float16),
    ("FP16_128x128x128", 128, 128, 128, torch.float16),
)

_WITNESS_TOL: dict[torch.dtype, float] = {
    torch.float64: 1e-5,
    torch.float32: 1e-3,
    torch.bfloat16: 5e-2,
    torch.float16: 5e-3,
}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _draw(gen: torch.Generator, M: int, K: int, N: int, dtype: torch.dtype):
    A = torch.randn(M, K, dtype=dtype, generator=gen)
    B = torch.randn(K, N, dtype=dtype, generator=gen)
    return A, B


def _independent_reference(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Use a different dispatch and float64 accumulation for the reference."""
    return torch.einsum("mk,kn->mn", A.double(), B.double())


def _relative_l2_error(timed: torch.Tensor, reference: torch.Tensor) -> float:
    timed64 = timed.double()
    if not bool(torch.isfinite(timed64).all()) or not bool(torch.isfinite(reference).all()):
        return math.inf
    denominator = max(1.0, float(reference.norm().item()))
    return float((timed64 - reference).norm().item()) / denominator


def _check_pair(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, tolerance: float) -> float:
    reference = _independent_reference(A, B)
    return _relative_l2_error(C, reference)


def strict_witnessed_gemm(
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype,
    label: str,
    *,
    seed: int = DEFAULT_SEED,
    target_s: float = DEFAULT_TARGET_S,
    min_iterations: int = MIN_ITERATIONS,
    max_iterations: int = MAX_ITERATIONS,
    warmup: int = WARMUP_ITERATIONS,
) -> dict:
    """Time and witness every iteration of one GEMM shape.

    A row is admissible by the strict gate only when the probe and every timed
    iteration pass, ``witnessed_iterations == iterations``, and the reported
    throughput recomputes from shape, iteration count, and elapsed time.
    """
    for name, value in (("M", M), ("N", N), ("K", K)):
        if not _is_int(value) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if not isinstance(label, str) or not label:
        raise ValueError(f"label must be a non-empty string, got {label!r}")
    if dtype not in _WITNESS_TOL:
        raise ValueError(f"unsupported dtype: {dtype!r}")
    if not _is_int(seed):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not _is_finite_number(target_s) or target_s <= 0:
        raise ValueError(f"target_s must be finite and positive, got {target_s!r}")
    if not _is_int(min_iterations) or min_iterations < 1:
        raise ValueError(f"min_iterations must be a positive integer, got {min_iterations!r}")
    if not _is_int(max_iterations) or max_iterations < min_iterations:
        raise ValueError("max_iterations must be an integer >= min_iterations")
    if not _is_int(warmup) or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer, got {warmup!r}")

    tolerance = _WITNESS_TOL[dtype]
    gen = torch.Generator().manual_seed(seed)
    for _ in range(warmup):
        A, B = _draw(gen, M, K, N, dtype)
        _ = torch.matmul(A, B)

    probe_gen = torch.Generator().manual_seed(seed + 1)
    A, B = _draw(probe_gen, M, K, N, dtype)
    t0 = time.perf_counter()
    C = torch.matmul(A, B)
    probe_elapsed_s = time.perf_counter() - t0
    probe_error = _check_pair(A, B, C, tolerance)
    probe_ok = bool(math.isfinite(probe_error) and probe_error <= tolerance)
    per_iter_s = max(probe_elapsed_s, 1e-9)
    iterations = int(round(target_s / per_iter_s))
    iterations = max(min_iterations, min(max_iterations, iterations))

    gen = torch.Generator().manual_seed(seed + 2)
    elapsed_s = 0.0
    witnessed_iterations = 0
    failed: list[dict] = []
    max_error = probe_error
    for index in range(iterations):
        A, B = _draw(gen, M, K, N, dtype)
        t0 = time.perf_counter()
        C = torch.matmul(A, B)
        iteration_elapsed_s = time.perf_counter() - t0
        elapsed_s += iteration_elapsed_s
        error = _check_pair(A, B, C, tolerance)
        max_error = max(max_error, error)
        if math.isfinite(error) and error <= tolerance:
            witnessed_iterations += 1
        elif len(failed) < 16:
            failed.append({"iteration": index, "relative_l2_error": error})

    failed_count = iterations - witnessed_iterations
    all_iterations_ok = failed_count == 0
    witness_ok = bool(probe_ok and all_iterations_ok)
    elapsed_s = max(elapsed_s, 1e-12)
    flops = 2.0 * M * N * K * iterations
    throughput_gflops = flops / elapsed_s / 1e9

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "label": label,
        "M": M,
        "N": N,
        "K": K,
        "dtype": str(dtype),
        "seed": seed,
        "iterations": iterations,
        "elapsed_s": elapsed_s,
        "throughput_gflops": throughput_gflops,
        "timing_scope": TIMING_SCOPE,
        "input_variation": "per_iteration_seeded_randn",
        "witness": WITNESS_NAME,
        "witness_tolerance": tolerance,
        "probe_witness_ok": probe_ok,
        "witnessed_iterations": witnessed_iterations,
        "all_iterations_witness_ok": bool(all_iterations_ok),
        "witness_ok": witness_ok,
        "max_relative_l2_error": max_error,
        "failed_iteration_count": failed_count,
        "failed_iterations": failed,
    }


def run_benchmarks(
    *,
    seed: int = DEFAULT_SEED,
    target_s: float = DEFAULT_TARGET_S,
    runs: int = DEFAULT_RUNS,
    min_iterations: int = MIN_ITERATIONS,
    max_iterations: int = MAX_ITERATIONS,
    warmup: int = WARMUP_ITERATIONS,
) -> list[dict]:
    if not _is_int(runs) or runs < 1:
        raise ValueError(f"runs must be a positive integer, got {runs!r}")
    rows: list[dict] = []
    for run_index in range(runs):
        for label, M, N, K, dtype in LABELS:
            row = strict_witnessed_gemm(
                M,
                N,
                K,
                dtype,
                label,
                seed=seed + run_index,
                target_s=target_s,
                min_iterations=min_iterations,
                max_iterations=max_iterations,
                warmup=warmup,
            )
            row["run_index"] = run_index
            rows.append(row)
    return rows


def _environment() -> dict:
    machine = platform.machine().lower()
    if "loongarch64" in machine:
        machine_class = "loongarch64"
    elif "aarch64" in machine or "arm64" in machine:
        machine_class = "arm64"
    elif "x86_64" in machine or "amd64" in machine:
        machine_class = "x86-64"
    else:
        machine_class = "other"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "machine_class": machine_class,
    }


def build_result(
    rows: list[dict],
    *,
    seed: int,
    target_s: float,
    runs: int,
    min_iterations: int,
    max_iterations: int,
    warmup: int,
    git_sha: str | None = None,
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "git_sha": git_sha,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "seed": seed,
            "target_s": target_s,
            "runs": runs,
            "min_iterations": min_iterations,
            "max_iterations": max_iterations,
            "warmup": warmup,
            "witness": WITNESS_NAME,
            "timing_scope": TIMING_SCOPE,
            "input_variation": "per_iteration_seeded_randn",
        },
        "environment": _environment(),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Per-iteration witnessed T08 GEMM microbenchmark")
    parser.add_argument("--out", default="results.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target-s", type=float, default=DEFAULT_TARGET_S)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--min-iterations", type=int, default=MIN_ITERATIONS)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--warmup", type=int, default=WARMUP_ITERATIONS)
    args = parser.parse_args(argv)

    rows = run_benchmarks(
        seed=args.seed,
        target_s=args.target_s,
        runs=args.runs,
        min_iterations=args.min_iterations,
        max_iterations=args.max_iterations,
        warmup=args.warmup,
    )
    result = build_result(
        rows,
        seed=args.seed,
        target_s=args.target_s,
        runs=args.runs,
        min_iterations=args.min_iterations,
        max_iterations=args.max_iterations,
        warmup=args.warmup,
    )
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    failed = sum(not row["witness_ok"] for row in rows)
    print(f"strict witness microbenchmark: {len(rows)} rows, {failed} witness failures -> {args.out}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
