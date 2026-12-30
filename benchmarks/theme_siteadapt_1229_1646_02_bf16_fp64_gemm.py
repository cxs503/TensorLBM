"""Reproducible equivalence and microbenchmark for BF16 GEMM with FP64 accumulation."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from tensorlbm.kernels import theme_siteadapt_1229_1646_02_bf16_fp64_gemm as op

SCHEMA = "tensorlbm.bf16_fp64_equivalence.v1"
SHAPES = [
    (1, 1, 1),
    (3, 7, 5),
    (7, 19, 11),
    (19, 31, 13),
    (31, 128, 17),
    (33, 19, 7),
    (5, 129, 3),
    (8, 257, 4),
    (19, 19, 19),
    (2, 31, 1),
    (4, 128, 9),
    (6, 63, 8),
]


def declared_seed(shape: tuple[int, int, int]) -> int:
    """Deterministic per-shape seed of the declared input grid."""

    M, K, N = shape
    return 7 + 1000 * M + 31 * K + N


def _inputs(shape: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor, int]:
    M, K, N = shape
    seed = declared_seed(shape)
    torch.manual_seed(seed)
    A = torch.randn(M, K, dtype=torch.float64)
    X = torch.randn(K, N, dtype=torch.float64)
    return A, X, seed


def _bitwise_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    return torch.equal(
        left.contiguous().view(torch.int64), right.contiguous().view(torch.int64)
    )


def _timing_variants(
    A: torch.Tensor, X: torch.Tensor, count: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return distinct, deterministic inputs for warmup and timed calls."""

    variants: list[tuple[torch.Tensor, torch.Tensor]] = []
    for index in range(count):
        left = A.clone()
        right = X.clone()
        left.reshape(-1)[0] = float(index + 1)
        right.reshape(-1)[-1] = float(2 * index + 1)
        variants.append((left, right))
    return variants


def _check_timing_witness(
    got: torch.Tensor,
    reference: torch.Tensor,
    A: torch.Tensor,
    X: torch.Tensor,
    before_A: torch.Tensor,
    before_X: torch.Tensor,
) -> None:
    if got.dtype != torch.float64 or got.shape != reference.shape:
        raise RuntimeError("timing output witness failed: dtype or shape mismatch")
    if not bool(torch.isfinite(got).all()) or not bool(torch.isfinite(reference).all()):
        raise RuntimeError("timing output witness failed: non-finite result")
    if op.relative_max_error(got, reference) > op.FP64_REL_TOL:
        raise RuntimeError("timing output witness failed: result mismatch")
    if not _bitwise_equal(A, before_A) or not _bitwise_equal(X, before_X):
        raise RuntimeError("timing input witness failed: operator mutated its inputs")


def _measure(A: torch.Tensor, X: torch.Tensor, k_chunk: int, repeats: int) -> list[float]:
    """Time changing inputs and reject cached, stopped, or mutating operators."""

    prepared: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for left, right in _timing_variants(A, X, repeats + 1):
        before_left = left.clone()
        before_right = right.clone()
        reference = op.fsum_reference(
            left.to(torch.bfloat16), right.to(torch.bfloat16)
        )
        prepared.append((left, right, before_left, before_right, reference))

    left, right, before_left, before_right, reference = prepared[0]
    warmup = op.bf16_forward_fp64_mm(left, right, k_chunk=k_chunk)
    _check_timing_witness(warmup, reference, left, right, before_left, before_right)

    samples: list[float] = []
    for left, right, before_left, before_right, reference in prepared[1:]:
        start = time.perf_counter()
        got = op.bf16_forward_fp64_mm(left, right, k_chunk=k_chunk)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _check_timing_witness(got, reference, left, right, before_left, before_right)
        samples.append(elapsed_ms)
    return samples


def run_benchmark(
    out_path: Path,
    *,
    threads: int = 1,
    repeats: int = 5,
    k_chunk: int = 17,
) -> dict[str, object]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    torch.set_num_threads(threads)
    rows: list[dict[str, object]] = []
    for shape in SHAPES:
        A64, X64, seed = _inputs(shape)
        A = A64.to(torch.bfloat16)
        X = X64.to(torch.bfloat16)
        got = op.bf16_forward_fp64_mm(A64, X64, k_chunk=k_chunk)
        ref_accumulation = op.fsum_reference(A, X)
        ref_forward = torch.mm(A64, X64)
        error = op.relative_max_error(got, ref_accumulation)
        forward_error = op.relative_max_error(got, ref_forward)
        max_abs_error = float((got - ref_accumulation).abs().max())
        reference_max_abs = float(ref_accumulation.abs().max())
        samples_ms = _measure(A64, X64, k_chunk, repeats)
        rows.append(
            {
                "shape": list(shape),
                "seed": seed,
                "relative_max_error": error,
                "bf16_forward_relative_max_error": forward_error,
                "max_abs_error": max_abs_error,
                "reference_max_abs": reference_max_abs,
                "median_ms": statistics.median(samples_ms),
                "samples_ms": samples_ms,
                "passed": (error <= op.FP64_REL_TOL and forward_error <= op.BF16_FORWARD_REL_TOL),
            }
        )
    report: dict[str, object] = {
        "schema": SCHEMA,
        "operator": "bf16_forward_fp64_mm",
        "timed_operator": "bf16_forward_fp64_mm",
        "torch_version": str(torch.__version__),
        "threads": threads,
        "repeats": repeats,
        "k_chunk": k_chunk,
        "relative_tolerance": op.FP64_REL_TOL,
        "bf16_forward_relative_tolerance": op.BF16_FORWARD_REL_TOL,
        "shape_count": len(rows),
        "max_relative_max_error": max(float(row["relative_max_error"]) for row in rows),
        "max_bf16_forward_relative_max_error": max(
            float(row["bf16_forward_relative_max_error"]) for row in rows
        ),
        "passed": all(bool(row["passed"]) for row in rows),
        "rows": rows,
    }
    validate_report(report, expected_repeats=repeats)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    return report


def validate_report(report: dict[str, object], *, expected_repeats: int = 5) -> None:
    """Fail closed on missing rows, inconsistent summaries, or relaxed gates."""

    if report.get("schema") != SCHEMA:
        raise ValueError("unexpected report schema")
    if report.get("operator") != "bf16_forward_fp64_mm":
        raise ValueError("unexpected operator")
    if report.get("timed_operator") != "bf16_forward_fp64_mm":
        raise ValueError("unexpected timed operator")
    for key in ("threads", "repeats", "k_chunk"):
        value = report.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if report.get("repeats") != expected_repeats:
        raise ValueError("report repeats does not match expected_repeats")
    if report.get("relative_tolerance") != op.FP64_REL_TOL:
        raise ValueError("relative tolerance was changed")
    if report.get("bf16_forward_relative_tolerance") != op.BF16_FORWARD_REL_TOL:
        raise ValueError("BF16 forward tolerance was changed")
    rows = report.get("rows")
    if not isinstance(rows, list) or len(rows) != len(SHAPES):
        raise ValueError("report must contain every declared shape")
    if report.get("shape_count") != len(SHAPES):
        raise ValueError("shape_count does not match rows")
    errors: list[float] = []
    for expected_shape, row in zip(SHAPES, rows):
        if not isinstance(row, dict) or row.get("shape") != list(expected_shape):
            raise ValueError("shape order or values do not match the declared grid")
        error = row.get("relative_max_error")
        forward_error = row.get("bf16_forward_relative_max_error")
        max_abs_error = row.get("max_abs_error")
        reference_max_abs = row.get("reference_max_abs")
        samples = row.get("samples_ms")
        if not isinstance(error, (int, float)) or not math.isfinite(float(error)):
            raise ValueError("relative_max_error must be finite")
        if not isinstance(forward_error, (int, float)) or not math.isfinite(float(forward_error)):
            raise ValueError("bf16_forward_relative_max_error must be finite")
        if not isinstance(max_abs_error, (int, float)) or not math.isfinite(float(max_abs_error)):
            raise ValueError("max_abs_error must be finite")
        if not isinstance(reference_max_abs, (int, float)) or not math.isfinite(
            float(reference_max_abs)
        ):
            raise ValueError("reference_max_abs must be finite")
        if float(reference_max_abs) <= 0.0:
            raise ValueError("reference_max_abs must be positive")
        if not math.isclose(
            float(error),
            float(max_abs_error) / float(reference_max_abs),
            rel_tol=1e-12,
            abs_tol=0.0,
        ):
            raise ValueError("relative error is inconsistent with raw maxima")
        if not isinstance(samples, list) or len(samples) != expected_repeats:
            raise ValueError("timing sample count does not match repeats")
        if any(
            not isinstance(value, (int, float)) or not math.isfinite(float(value))
            for value in samples
        ):
            raise ValueError("timing samples must be finite")
        if float(error) < 0.0 or float(max_abs_error) < 0.0:
            raise ValueError("accumulation error values must be non-negative")
        if float(forward_error) < 0.0:
            raise ValueError("BF16 forward error must be non-negative")
        if any(float(value) <= 0.0 for value in samples):
            raise ValueError("timing samples must be positive")
        if row.get("seed") != declared_seed(expected_shape):
            raise ValueError("seed does not match the declared input grid")
        median = row.get("median_ms")
        if not isinstance(median, (int, float)) or not math.isclose(
            float(median),
            statistics.median(float(value) for value in samples),
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ValueError("median timing does not match raw samples")
        if float(error) > op.FP64_REL_TOL:
            raise ValueError("a shape failed the FP64 accumulation gate")
        if float(forward_error) > op.BF16_FORWARD_REL_TOL:
            raise ValueError("a shape failed the BF16 forward gate")
        if row.get("passed") is not True:
            raise ValueError("a shape failed the predeclared error gate")
        errors.append(float(error))
    summary = report.get("max_relative_max_error")
    if not isinstance(summary, (int, float)) or not math.isclose(
        float(summary), max(errors), rel_tol=0.0, abs_tol=0.0
    ):
        raise ValueError("summary error does not match row errors")
    forward_summary = report.get("max_bf16_forward_relative_max_error")
    forward_errors = [float(row["bf16_forward_relative_max_error"]) for row in rows]
    if not isinstance(forward_summary, (int, float)) or not math.isclose(
        float(forward_summary), max(forward_errors), rel_tol=0.0, abs_tol=0.0
    ):
        raise ValueError("BF16 forward summary does not match row errors")
    if report.get("passed") is not True:
        raise ValueError("overall passed flag is not true")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--k-chunk", type=int, default=17)
    args = parser.parse_args()
    report = run_benchmark(
        args.out,
        threads=args.threads,
        repeats=args.repeats,
        k_chunk=args.k_chunk,
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "shape_count": report["shape_count"],
                "max_relative_max_error": report["max_relative_max_error"],
                "max_bf16_forward_relative_max_error": report[
                    "max_bf16_forward_relative_max_error"
                ],
                "passed": report["passed"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
