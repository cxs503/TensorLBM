#!/usr/bin/env python3
"""Reproduce and guard the small-K GEMM lazy-value-view contract.

The native kernel reads and writes raw buffers.  PyTorch lazy value views such as
``torch._neg_view`` are contiguous but carry value-transform bits, so they must
not be passed to the kernel.  This harness uses the real kernel when available,
records raw outcomes, and validates the fixed fail-closed contract.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
from pathlib import Path
from typing import Iterator

import torch

from tensorlbm.kernels import small_k_gemm as sk

SCHEMA = "tensorlbm.siteadapt.smallk-lazy-view-contract/v1"
DTYPES = (torch.float32, torch.float64)
SHAPES = ((4, 5, 3), (19, 19, 7), (7, 19, 11))
VARIANTS = ("neg_a", "neg_x", "neg_out", "neg_a_x", "neg_a_out", "neg_x_out", "neg_all")
LAYOUTS = ("contiguous", "strided")
LEGAL_SHAPE = (4, 5, 3)
LEGAL_SEEDS = (7000, 7001, 7002)


class _CountingLibrary:
    def __init__(self, real: object, counts: dict[str, int]) -> None:
        self._real = real
        self._counts = counts

    def __getattr__(self, name: str):
        real_attr = getattr(self._real, name)
        if name not in ("skgemm_f32", "skgemm_f64"):
            return real_attr

        def counted(*args, **kwargs):
            self._counts["kernel_calls"] += 1
            return real_attr(*args, **kwargs)

        return counted


@contextlib.contextmanager
def _instrumented_library() -> Iterator[dict[str, int]]:
    """Count calls while delegating every launch to the real native library."""
    counts = {"library_calls": 0, "kernel_calls": 0}
    original = sk.library
    real = original()
    if real is None:
        raise RuntimeError("small-K native library is unavailable")

    def counted_library():
        counts["library_calls"] += 1
        return _CountingLibrary(real, counts)

    sk.library = counted_library
    try:
        yield counts
    finally:
        sk.library = original


def _inputs(dtype: torch.dtype, shape: tuple[int, int, int], seed: int, layout: str):
    rows, inner, columns = shape
    generator = torch.Generator().manual_seed(seed)
    if layout == "contiguous":
        a = torch.randn(rows, inner, dtype=dtype, generator=generator)
        x = torch.randn(inner, columns, dtype=dtype, generator=generator)
    else:
        a = torch.randn(rows, inner * 2, dtype=dtype, generator=generator)[:, ::2]
        x = torch.randn(inner * 2, columns, dtype=dtype, generator=generator)[::2, :]
    if layout == "strided" and (a.is_contiguous() or x.is_contiguous()):
        raise AssertionError("strided fixture did not produce non-contiguous inputs")
    return a, x


def _views(a: torch.Tensor, x: torch.Tensor, out: torch.Tensor, variant: str):
    use_a = variant in ("neg_a", "neg_a_x", "neg_a_out", "neg_all")
    use_x = variant in ("neg_x", "neg_a_x", "neg_x_out", "neg_all")
    use_out = variant in ("neg_out", "neg_a_out", "neg_x_out", "neg_all")
    return (
        torch._neg_view(a) if use_a else a,
        torch._neg_view(x) if use_x else x,
        torch._neg_view(out) if use_out else out,
    )


def _invalid_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dtype_index, dtype in enumerate(DTYPES):
        for shape_index, shape in enumerate(SHAPES):
            for variant_index, variant in enumerate(VARIANTS):
                seed = 1000 + dtype_index * 100 + shape_index * 10 + variant_index
                a, x = _inputs(dtype, shape, seed, "contiguous")
                out_base = torch.full((shape[0], shape[2]), 0.125, dtype=dtype)
                a_view, x_view, out_view = _views(a, x, out_base, variant)
                before = (a.clone(), x.clone(), out_base.clone())
                reference = torch.mm(a_view, x_view)
                with _instrumented_library() as counts:
                    returned = sk.small_k_mm_out(a_view, x_view, out_view)
                observed = out_view.resolve_neg() if out_view.is_neg() else out_view
                launched = bool(returned)
                rows.append(
                    {
                        "dtype": str(dtype),
                        "shape": list(shape),
                        "variant": variant,
                        "returned": returned,
                        "returned_false": not returned,
                        "launched": launched,
                        "library_calls": counts["library_calls"],
                        "kernel_calls": counts["kernel_calls"],
                        "storage_unchanged": all(
                            torch.equal(current, old)
                            for current, old in zip((a, x, out_base), before)
                        ),
                        "max_abs_error_if_launched": (
                            float((observed - reference).abs().max()) if launched else None
                        ),
                    }
                )
    return rows


def _legal_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dtype_index, dtype in enumerate(DTYPES):
        for seed_index, seed in enumerate(LEGAL_SEEDS):
            for layout_index, layout in enumerate(LAYOUTS):
                a, x = _inputs(dtype, LEGAL_SHAPE, seed + dtype_index * 100, layout)
                out = torch.empty((LEGAL_SHAPE[0], LEGAL_SHAPE[2]), dtype=dtype)
                reference = torch.mm(a, x)
                with _instrumented_library() as counts:
                    returned = sk.small_k_mm_out(a, x, out)
                rows.append(
                    {
                        "dtype": str(dtype),
                        "shape": list(LEGAL_SHAPE),
                        "seed": seed,
                        "layout": layout,
                        "returned": returned,
                        "library_calls": counts["library_calls"],
                        "kernel_calls": counts["kernel_calls"],
                        "bitwise_equal": bool(returned and torch.equal(out, reference)),
                    }
                )
    return rows


def _fallback_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dtype_index, dtype in enumerate(DTYPES):
        for variant_index, variant in enumerate(("neg_a", "neg_x")):
            shape = SHAPES[1]
            seed = 5000 + dtype_index * 10 + variant_index
            a, x = _inputs(dtype, shape, seed, "contiguous")
            a.requires_grad_()
            x.requires_grad_()
            a_view, x_view, _ = _views(a, x, torch.empty(0, dtype=dtype), variant)
            direct = sk.small_k_mm(a_view, x_view)
            actual = sk.small_k_mm_autograd(a_view, x_view)
            reference = torch.mm(a_view, x_view)
            weight = torch.randn(actual.shape, dtype=dtype, generator=torch.Generator().manual_seed(seed + 99))
            actual_grads = torch.autograd.grad(actual, (a, x), weight, retain_graph=False)
            reference_grads = torch.autograd.grad(reference, (a, x), weight, retain_graph=False)
            tolerance = 2e-6 if dtype == torch.float32 else 1e-12
            grad_a_error = float((actual_grads[0] - reference_grads[0]).abs().max())
            grad_x_error = float((actual_grads[1] - reference_grads[1]).abs().max())
            rows.append(
                {
                    "dtype": str(dtype),
                    "variant": variant,
                    "small_k_mm_none": direct is None,
                    "autograd_bitwise": torch.equal(actual, reference),
                    "grad_a_bitwise": torch.equal(actual_grads[0], reference_grads[0]),
                    "grad_x_bitwise": torch.equal(actual_grads[1], reference_grads[1]),
                    "grad_a_max_abs_error": grad_a_error,
                    "grad_x_max_abs_error": grad_x_error,
                    "gradient_tolerance": tolerance,
                    "gradients_within_tolerance": bool(
                        grad_a_error <= tolerance and grad_x_error <= tolerance
                    ),
                }
            )
    return rows


def build_report() -> dict[str, object]:
    invalid = _invalid_rows()
    legal = _legal_rows()
    fallback = _fallback_rows()
    fixed = bool(
        invalid
        and all(
            row["returned_false"]
            and row["library_calls"] == 0
            and row["kernel_calls"] == 0
            and row["storage_unchanged"]
            for row in invalid
        )
        and legal
        and all(
            row["returned"]
            and row["kernel_calls"] == 1
            and row["bitwise_equal"]
            for row in legal
        )
        and fallback
        and all(
            row["small_k_mm_none"]
            and row["autograd_bitwise"]
            and row["gradients_within_tolerance"]
            for row in fallback
        )
    )
    single_view_variants = {"neg_a", "neg_x", "neg_out"}
    vulnerable = bool(
        invalid
        and all(row["launched"] for row in invalid)
        and all(
            row["max_abs_error_if_launched"] is not None
            and float(row["max_abs_error_if_launched"]) > 1e-3
            for row in invalid
            if row["variant"] in single_view_variants
        )
    )
    return {
        "schema": SCHEMA,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
        },
        "design": {
            "dtypes": [str(dtype) for dtype in DTYPES],
            "shapes": [list(shape) for shape in SHAPES],
            "invalid_variants": list(VARIANTS),
            "legal_layouts": list(LAYOUTS),
            "legal_shape": list(LEGAL_SHAPE),
            "legal_seeds": list(LEGAL_SEEDS),
            "invalid_expected": len(DTYPES) * len(SHAPES) * len(VARIANTS),
            "legal_expected": len(DTYPES) * len(LEGAL_SEEDS) * len(LAYOUTS),
            "fallback_expected": len(DTYPES) * 2,
            "vulnerable_error_floor": 1e-3,
        },
        "invalid": invalid,
        "legal": legal,
        "fallback": fallback,
        "summary": {
            "invalid_total": len(invalid),
            "invalid_fail_closed": sum(bool(row["returned_false"]) for row in invalid),
            "invalid_max_abs_error_if_launched": max(
                (
                    float(row["max_abs_error_if_launched"])
                    for row in invalid
                    if row["max_abs_error_if_launched"] is not None
                ),
                default=None,
            ),
            "legal_total": len(legal),
            "legal_bitwise_equal": sum(bool(row["bitwise_equal"]) for row in legal),
            "fallback_total": len(fallback),
            "fallback_passed": sum(
                bool(
                    row["small_k_mm_none"]
                    and row["autograd_bitwise"]
                    and row["gradients_within_tolerance"]
                )
                for row in fallback
            ),
            "fixed_contract_passed": fixed,
            "vulnerable_contract_reproduced": vulnerable,
        },
    }


def validate_report(report: dict[str, object]) -> None:
    if report.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    design = report.get("design")
    if not isinstance(design, dict):
        raise ValueError("missing design")
    invalid = report.get("invalid")
    legal = report.get("legal")
    fallback = report.get("fallback")
    if not isinstance(invalid, list) or not isinstance(legal, list) or not isinstance(fallback, list):
        raise ValueError("missing result rows")
    if len(invalid) != design["invalid_expected"] or len(legal) != design["legal_expected"]:
        raise ValueError("result row count changed")
    if len(fallback) != design["fallback_expected"]:
        raise ValueError("fallback row count changed")
    for row in invalid:
        if row["returned_false"] is not True:
            raise ValueError("lazy value view reached the kernel")
        if row["library_calls"] != 0 or row["kernel_calls"] != 0:
            raise ValueError("lazy value view caused a library/kernel call")
        if row["storage_unchanged"] is not True:
            raise ValueError("lazy value view changed storage")
    for row in legal:
        if row["returned"] is not True or row["kernel_calls"] != 1:
            raise ValueError("legal control did not launch exactly once")
        if row["bitwise_equal"] is not True:
            raise ValueError("legal control differs from torch.mm")
    for row in fallback:
        if not (
            row["small_k_mm_none"]
            and row["autograd_bitwise"]
            and row["gradients_within_tolerance"]
        ):
            raise ValueError("fallback contract failed")
    summary = report.get("summary")
    if not isinstance(summary, dict) or summary.get("fixed_contract_passed") is not True:
        raise ValueError("fixed contract did not pass")


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--expect", choices=("vulnerable", "fixed"), required=True)
    check_parser = subparsers.add_parser("check")
    check_parser.add_argument("report", type=Path)
    args = parser.parse_args()

    if args.command == "check":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        validate_report(report)
        print(json.dumps({"schema": SCHEMA, "verdict": "PASS"}, sort_keys=True))
        return 0

    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    summary = report["summary"]
    if args.expect == "fixed":
        validate_report(report)
        verdict = "PASS"
        return_code = 0
    else:
        if summary["vulnerable_contract_reproduced"] is not True:
            raise RuntimeError("the vulnerable contract was not reproduced")
        verdict = "VULNERABLE_REPRODUCED"
        return_code = 0
    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "verdict": verdict,
                "invalid_total": summary["invalid_total"],
                "invalid_fail_closed": summary["invalid_fail_closed"],
                "invalid_max_abs_error_if_launched": summary["invalid_max_abs_error_if_launched"],
                "legal_bitwise_equal": summary["legal_bitwise_equal"],
                "fallback_passed": summary["fallback_passed"],
            },
            sort_keys=True,
        )
    )
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
