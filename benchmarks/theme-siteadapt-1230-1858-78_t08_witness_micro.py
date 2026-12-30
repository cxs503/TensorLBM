#!/usr/bin/env python3
"""CI-friendly witness-hardened GEMM microbenchmark (T08 residual).

The active microbenchmark (``benchmarks/lbm_micro_gemm_bench.py``) times 100
iterations of ``torch.matmul(A, B)`` with the *same* ``A`` and ``B`` and
discards the output (``_ = torch.matmul(A, B)``).  That timing is vulnerable to
the stop-write / cache false-performance trap that has been fixed three times
in this repository (BF16 GEMM, thread-scaling, and the T03 BF16 path): a
no-op GEMM (one that returns a cached constant or zero regardless of its
inputs) would still report a high throughput, because nothing ever checks that
the output was actually produced from the inputs, and the reused inputs can
stay resident in cache across the whole loop.

This runner applies the established witness contract to the same seven labels
so it is a drop-in replacement for the active benchmark:

* **per-iteration input variation** -- ``A`` and ``B`` are re-drawn from a
  seeded generator on every timed iteration, so a cached / no-op kernel cannot
  reuse a stale result and the inputs cannot stay resident in cache across the
  whole loop;
* **independent output witness** -- after the timed loop, an independent
  reference product is computed for the *last* iteration's inputs through a
  different dispatch (``torch.einsum`` in float64, never ``torch.matmul``) and
  its 2-norm is compared against the timed output's 2-norm.  A mismatch marks
  the row ``WITNESS_FAIL`` instead of reporting a (false) throughput.

The 2-norm is the witness gate because it is always positive and of order
``sqrt(M*N*K)`` for a random product, so it cannot false-fail on a near-zero
sum.  The fsum is recorded as a diagnostic only: for a random product the fsum
is ``N(0, sqrt(M*N*K))`` and is near zero with non-negligible probability, where
a small absolute rounding difference becomes a large *relative* difference and
would false-fail a correct GEMM (observed on this runner: a correct BF16 128
product with fsum 13.4 vs reference 10.4, a 29% relative gap, while the norm
agreed to 1e-5).

The runner measures the same seven labels as the active benchmark, aggregates
``runs`` repetitions (arithmetic mean per label), and writes a result JSON with
a fixed schema.  The witnessed throughput includes the input-generation and
witness overhead, so it is a lower bound on the pure GEMM throughput; the
baseline is measured with the identical method, so the regression gate is
consistent.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

SCHEMA_VERSION = "tensorlbm.siteadapt.t08.witness_micro.v1"
KIND = "cpu_gemm_witness_micro"
DEFAULT_SEED = 20261230
DEFAULT_RUNS = 4
DEFAULT_TARGET_S = 0.2
MIN_ITERATIONS = 10
MAX_ITERATIONS = 4000
WARMUP_ITERATIONS = 3

# (label, M, N, K, dtype) -- identical labels to the active benchmark so this
# runner is a drop-in replacement.
LABELS: tuple[tuple[str, int, int, int, torch.dtype], ...] = (
    ("FP64_64x64x64", 64, 64, 64, torch.float64),
    ("FP64_128x128x128", 128, 128, 128, torch.float64),
    ("FP64_256x256x256", 256, 256, 256, torch.float64),
    ("BF16_64x64x64", 64, 64, 64, torch.bfloat16),
    ("BF16_128x128x128", 128, 128, 128, torch.bfloat16),
    ("FP16_64x64x64", 64, 64, 64, torch.float16),
    ("FP16_128x128x128", 128, 128, 128, torch.float16),
)

# Per-dtype witness tolerances (relative).  The timed output is stored in
# ``dtype``; the independent reference is float64.  The tolerance must exceed
# the dtype rounding error of the norm/fsum so a *correct* GEMM passes, while a
# no-op (off by O(1) or more) is rejected.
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


def _witness_tolerance(dtype: torch.dtype) -> float:
    return _WITNESS_TOL.get(dtype, 1e-2)


def _draw(gen: torch.Generator, M: int, K: int, N: int, dtype: torch.dtype):
    A = torch.randn(M, K, dtype=dtype, generator=gen)
    B = torch.randn(K, N, dtype=dtype, generator=gen)
    return A, B


def _independent_reference(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Reference product through a different dispatch (einsum, float64).

    Never calls ``torch.matmul``, so a monkeypatched / no-op ``torch.matmul``
    cannot contaminate the witness.
    """
    return torch.einsum("mk,kn->mn", A.double(), B.double())


def witnessed_gemm(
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
    """Time one GEMM shape under the witness contract.

    Returns a row dict with the witnessed throughput and the witness verdict.
    The timed loop re-draws ``A``/``B`` every iteration (input variation) and
    the output is witnessed against an independent float64 einsum reference.
    """
    for name, value in (("M", M), ("N", N), ("K", K)):
        if not _is_int(value) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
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

    gen = torch.Generator().manual_seed(seed)

    # Warmup with varying inputs (not timed).
    for _ in range(warmup):
        A, B = _draw(gen, M, K, N, dtype)
        _ = torch.matmul(A, B)

    # Probe one timed iteration to size the loop to ~target_s of wall time.
    probe_gen = torch.Generator().manual_seed(seed + 1)
    A, B = _draw(probe_gen, M, K, N, dtype)
    t0 = time.perf_counter()
    C = torch.matmul(A, B)
    _ = C.double().sum()
    per_iter_s = max(time.perf_counter() - t0, 1e-9)
    iterations = int(round(target_s / per_iter_s))
    iterations = max(min_iterations, min(max_iterations, iterations))

    # Timed loop with per-iteration input variation.
    gen = torch.Generator().manual_seed(seed + 2)
    A_last = B_last = C_last = None
    start = time.perf_counter()
    for _ in range(iterations):
        A, B = _draw(gen, M, K, N, dtype)
        C = torch.matmul(A, B)
        A_last, B_last, C_last = A, B, C
    elapsed = time.perf_counter() - start

    # Independent witness for the last iteration's inputs.
    ref = _independent_reference(A_last, B_last)
    timed = C_last.double()
    timed_norm = float(timed.norm().item())
    ref_norm = float(ref.norm().item())
    timed_fsum = float(timed.sum().item())
    ref_fsum = float(ref.sum().item())
    tol = _witness_tolerance(dtype)
    # The norm is the witness gate (always positive, order sqrt(M*N*K)); the
    # fsum is a diagnostic only (it can false-fail near zero, see docstring).
    norm_ok = abs(timed_norm - ref_norm) <= tol * max(1.0, ref_norm)
    fsum_ok = abs(timed_fsum - ref_fsum) <= tol * max(1.0, abs(ref_fsum))
    witness_ok = bool(norm_ok)

    flops = 2.0 * M * N * K * iterations
    throughput_gflops = flops / elapsed / 1e9 if elapsed > 0 else 0.0

    return {
        "label": label,
        "M": M,
        "N": N,
        "K": K,
        "dtype": str(dtype),
        "iterations": iterations,
        "elapsed_s": round(elapsed, 6),
        "throughput_gflops": round(throughput_gflops, 4),
        "witness_ok": witness_ok,
        "witness_norm_ok": bool(norm_ok),
        "witness_fsum_ok_diagnostic": bool(fsum_ok),
        "timed_norm": timed_norm,
        "ref_norm": ref_norm,
        "timed_fsum": timed_fsum,
        "ref_fsum": ref_fsum,
        "witness_tolerance": tol,
    }


def run_benchmarks(
    *,
    seed: int = DEFAULT_SEED,
    target_s: float = DEFAULT_TARGET_S,
    runs: int = DEFAULT_RUNS,
) -> list[dict]:
    """Run the witness-hardened microbenchmark ``runs`` times.

    Returns a flat list of per-run rows (``runs`` rows per label).  Each row
    carries its own ``run_index``.
    """
    if not _is_int(runs) or runs < 1:
        raise ValueError(f"runs must be a positive integer, got {runs!r}")
    rows: list[dict] = []
    for run_index in range(runs):
        for label, M, N, K, dtype in LABELS:
            row = witnessed_gemm(
                M, N, K, dtype, label,
                seed=seed + run_index,
                target_s=target_s,
            )
            row["run_index"] = run_index
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    """Aggregate per-run rows into per-label means with run-to-run CV."""
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    summary = {}
    for label, label_rows in by_label.items():
        values = [float(r["throughput_gflops"]) for r in label_rows]
        mean = sum(values) / len(values)
        cv = (statistics.pstdev(values) / mean * 100.0) if mean > 0 and len(values) > 1 else 0.0
        all_witness_ok = all(bool(r["witness_ok"]) for r in label_rows)
        summary[label] = {
            "mean_gflops": round(mean, 4),
            "runs_gflops": [round(v, 4) for v in values],
            "cv_percent": round(cv, 2),
            "witness_ok": bool(all_witness_ok),
        }
    return summary


def _environment() -> dict:
    machine = platform.machine().lower()
    if "arm" in machine or "aarch64" in machine:
        machine_class = "arm64"
    elif "x86_64" in machine or "amd64" in machine:
        machine_class = "x86-64"
    else:
        machine_class = "other"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "machine": platform.machine(),
        "machine_class": machine_class,
    }


def build_result(
    rows: list[dict],
    *,
    seed: int,
    target_s: float,
    runs: int,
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
            "witness": "independent_einsum_f64_norm_and_fsum",
            "input_variation": "per_iteration_seeded_randn",
        },
        "environment": _environment(),
        "summary": summarize(rows),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Witness-hardened T08 GEMM microbenchmark")
    parser.add_argument("--out", default="results.json", help="output JSON path")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target-s", type=float, default=DEFAULT_TARGET_S)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    rows = run_benchmarks(seed=args.seed, target_s=args.target_s, runs=args.runs)
    wall_s = time.perf_counter() - t0
    result = build_result(rows, seed=args.seed, target_s=args.target_s, runs=args.runs)
    result["wall_s"] = round(wall_s, 3)
    Path(args.out).write_text(json.dumps(result, indent=2))
    summary = result["summary"]
    print(f"witness micro benchmark: {len(rows)} rows, wall {wall_s:.2f}s -> {args.out}")
    for label, s in summary.items():
        flag = "ok" if s["witness_ok"] else "WITNESS_FAIL"
        print(f"  {label}: mean {s['mean_gflops']} GFLOPS (cv {s['cv_percent']}%) [{flag}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
