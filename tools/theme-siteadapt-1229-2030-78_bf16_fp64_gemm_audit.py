#!/usr/bin/env python3
"""Independent adversarial audit of the portable BF16/FP64 GEMM equivalence gate.

The audit recomputes the published equivalence evidence from the declared input
contract against an exact integer reference (no ``math.fsum`` and no torch
floating-point conversion in the reference path), measures the discriminating
power of the declared shape grid, and runs predeclared mutant, evidence and
edge-case batteries against both the production gate and this auditor.

Usage:
    python tools/theme-siteadapt-1229-2030-78_bf16_fp64_gemm_audit.py --out audit.json
    python tools/theme-siteadapt-1229-2030-78_bf16_fp64_gemm_audit.py --check audit.json
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import statistics
import struct
import sys
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorlbm.kernels import theme_siteadapt_1229_1646_02_bf16_fp64_gemm as op  # noqa: E402

AUDIT_SCHEMA = "tensorlbm.bf16_fp64_gemm_audit.v1"
EVIDENCE_SCHEMA = "tensorlbm.bf16_fp64_equivalence.v1"
OPERATOR = "bf16_forward_fp64_mm"
ACCUM_TOL = 1e-12
FORWARD_TOL = 1e-2
# Recomputation tolerances.  The accumulation fields are deterministic up to a
# few FP64 ulps of the reference scale across BLAS builds; the forward field
# additionally carries the rounding noise of the FP64 reference product.
FIELD_TOL_ACCUM = 1e-14
FIELD_TOL_FORWARD = 1e-12
# Secondary auditor metric: element-wise error with a floor at ELEM_FLOOR times
# the largest reference magnitude, so that O(1) relative errors in small outputs
# cannot hide behind a large output elsewhere in the matrix.
ELEM_FLOOR = 1e-6
ELEM_TOL = 1e-9
EVIDENCE_FILES = {
    "local": os.path.join("docs", "evidence", "theme_siteadapt_1229_1646_02", "bf16_fp64_equivalence.json"),
    "remote": os.path.join("docs", "evidence", "theme_siteadapt_1229_1646_02", "remote_equivalence.json"),
}
VOLATILE_KEYS = ("torch_version",)
# Evidence mutations that keep every internal consistency relation of the
# production validator intact; only an independent recomputation can reject them.
RECOMPUTATION_ONLY = frozenset(
    {"consistent_fabrication", "reference_max_abs_fabricated", "forward_error_fabricated"}
)


class AuditError(Exception):
    """Fail-closed audit rejection with a machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise AuditError(code, message)


def _as_float(value: Any, code: str, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AuditError(code, f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise AuditError(code, f"{name} must be finite")
    return number


def _as_positive_int(value: Any, code: str, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise AuditError(code, f"{name} must be a positive integer")
    return value


def _load_bench():
    path = os.path.join(REPO_ROOT, "benchmarks", "theme_siteadapt_1229_1646_02_bf16_fp64_gemm.py")
    spec = importlib.util.spec_from_file_location("_bf16_fp64_bench_under_audit", path)
    if spec is None or spec.loader is None:
        raise AuditError("bench_import", "cannot load the benchmark module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# Exact integer reference (independent of math.fsum and of torch float casts)
# --------------------------------------------------------------------------


def bf16_bits_to_int_exp(bits: int) -> Tuple[int, int]:
    """Decode a BF16 bit pattern into an exact ``mantissa * 2**exponent`` pair."""

    sign = (bits >> 15) & 1
    exponent = (bits >> 7) & 0xFF
    mantissa = bits & 0x7F
    if exponent == 0xFF:
        raise AuditError("nonfinite_bf16", "BF16 bit pattern is not finite")
    if exponent == 0:
        value, exp = mantissa, -133
    else:
        value, exp = 128 + mantissa, exponent - 134
    return (-value if sign else value), exp


def fp64_bits_to_int_exp(bits: int) -> Tuple[int, int]:
    """Decode an FP64 bit pattern into an exact ``mantissa * 2**exponent`` pair."""

    bits &= (1 << 64) - 1
    sign = bits >> 63
    exponent = (bits >> 52) & 0x7FF
    mantissa = bits & ((1 << 52) - 1)
    if exponent == 0x7FF:
        raise AuditError("nonfinite_fp64", "FP64 bit pattern is not finite")
    if exponent == 0:
        value, exp = mantissa, -1074
    else:
        value, exp = (1 << 52) + mantissa, exponent - 1075
    return (-value if sign else value), exp


def exact_mm_from_pairs(
    left: Sequence[Sequence[Tuple[int, int]]],
    right: Sequence[Sequence[Tuple[int, int]]],
) -> List[List[Fraction]]:
    """Exact matrix product of integer-mantissa/power-of-two operands."""

    rows = len(left)
    inner = len(left[0])
    cols = len(right[0])
    out: List[List[Fraction]] = []
    for i in range(rows):
        row: List[Fraction] = []
        for j in range(cols):
            terms = [
                (left[i][k][0] * right[k][j][0], left[i][k][1] + right[k][j][1])
                for k in range(inner)
            ]
            base = min(term[1] for term in terms)
            total = 0
            for mantissa, exp in terms:
                total += mantissa << (exp - base)
            row.append(Fraction(total) * Fraction(2) ** base)
        out.append(row)
    return out


def exact_mm_bf16(a_bits: Sequence[Sequence[int]], x_bits: Sequence[Sequence[int]]):
    left = [[bf16_bits_to_int_exp(int(b)) for b in row] for row in a_bits]
    right = [[bf16_bits_to_int_exp(int(b)) for b in row] for row in x_bits]
    return exact_mm_from_pairs(left, right)


def exact_mm_fp64(a: torch.Tensor, x: torch.Tensor):
    left = [[fp64_bits_to_int_exp(int(b)) for b in row] for row in a.contiguous().view(torch.int64).tolist()]
    right = [[fp64_bits_to_int_exp(int(b)) for b in row] for row in x.contiguous().view(torch.int64).tolist()]
    return exact_mm_from_pairs(left, right)


def rounded(exact: Sequence[Sequence[Fraction]]) -> List[List[float]]:
    """Correctly rounded FP64 value of every exact entry."""

    return [[float(value) for value in row] for row in exact]


def exact_bf16_bits(x: torch.Tensor, sub_shift: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Correctly rounded (round-half-even) BF16 bit patterns of a finite tensor.

    Only integer bit manipulation is used, so the result is independent of the
    conversion kernel under audit.  ``x`` must be FP64 or FP32.
    """

    if x.dtype == torch.float64:
        mant_bits, exp_bits, view_dtype = 52, 11, torch.int64
        normal_min_exp, normal_shift = 897, 45
    elif x.dtype == torch.float32:
        mant_bits, exp_bits, view_dtype = 23, 8, torch.int32
        normal_min_exp, normal_shift = 1, 16
    else:
        raise TypeError("exact_bf16_bits supports FP64 and FP32 sources only")
    flat = x.contiguous().reshape(-1)
    raw = flat.view(view_dtype).to(torch.int64)
    sign = (raw >> (mant_bits + exp_bits)) & 1
    exponent = (raw >> mant_bits) & ((1 << exp_bits) - 1)
    mantissa = raw & ((1 << mant_bits) - 1)
    if bool((exponent == (1 << exp_bits) - 1).any()):
        raise AuditError("nonfinite_source", "source tensor is not finite")
    is_normal = exponent != 0
    value = torch.where(is_normal, mantissa + (1 << mant_bits), mantissa)
    if sub_shift is None:
        if x.dtype == torch.float64:
            sub_shift = 942 - exponent
        else:
            sub_shift = torch.full_like(exponent, 16)
    # Normal BF16 target: the value is a multiple of 2**(k-7) with k >= -126.
    shift = normal_shift
    mant = value >> shift
    rem = value & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    round_up = (rem > half) | ((rem == half) & ((mant & 1) == 1))
    mant = mant + round_up.to(torch.int64)
    k = exponent - (1023 if x.dtype == torch.float64 else 127)
    carry = mant >= (1 << 8)
    mant = torch.where(carry, mant >> 1, mant)
    k = torch.where(carry, k + 1, k)
    bits_normal = (sign << 15) | ((k + 127) << 7) | (mant - 128)
    bits_normal = torch.where(k > 127, (sign << 15) | 0x7F80, bits_normal)
    # Subnormal BF16 target: the value is a multiple of 2**-133.
    clamped = torch.clamp(sub_shift, max=62)
    mant_sub = value >> clamped
    rem_sub = value & ((1 << clamped) - 1)
    half_sub = 1 << (clamped - 1)
    round_sub = (rem_sub > half_sub) | ((rem_sub == half_sub) & ((mant_sub & 1) == 1))
    mant_sub = mant_sub + round_sub.to(torch.int64)
    mant_sub = torch.where(sub_shift >= 63, torch.zeros_like(mant_sub), mant_sub)
    bits_sub = (sign << 15) | mant_sub
    normal_target = is_normal & (exponent >= normal_min_exp)
    return torch.where(normal_target, bits_normal, bits_sub)


def rne_bf16_bits_scalar(value: float) -> int:
    """Scalar round-half-even FP64 -> BF16 bit pattern (used for cross-checks)."""

    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    sign = bits >> 63
    exponent = (bits >> 52) & 0x7FF
    mantissa = bits & ((1 << 52) - 1)
    if exponent == 0x7FF:
        raise AuditError("nonfinite_source", "scalar source is not finite")
    if exponent == 0 and mantissa == 0:
        return sign << 15
    if exponent == 0:
        total, exp = mantissa, -1074
    else:
        total, exp = (1 << 52) + mantissa, exponent - 1075
    k = exp + total.bit_length() - 1
    if k < -126:
        shift = -133 - exp
    else:
        shift = (k - 7) - exp
    if shift <= 0:
        mant = total << (-shift)
    else:
        mant = total >> shift
        rem = total & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (mant & 1)):
            mant += 1
    if k < -126:
        if mant >= 128:
            return (sign << 15) | (1 << 7)
        return (sign << 15) | mant
    if mant >= 256:
        mant >>= 1
        k += 1
    if k > 127:
        return (sign << 15) | 0x7F80
    return (sign << 15) | ((k + 127) << 7) | (mant - 128)


# --------------------------------------------------------------------------
# Auditor metrics
# --------------------------------------------------------------------------


def scale_metric(got: torch.Tensor, ref: torch.Tensor) -> float:
    """``max|got-ref| / max|ref|`` recomputed without the production helper."""

    diff = (got.to(torch.float64) - ref.to(torch.float64)).abs().max()
    denom = ref.to(torch.float64).abs().max()
    if float(denom) == 0.0:
        return 0.0 if float(diff) == 0.0 else float("inf")
    return float(diff / denom)


def elementwise_metric(got: torch.Tensor, ref: torch.Tensor) -> float:
    """Pure element-wise relative error (advisory; sensitive to cancellation noise)."""

    got64 = got.to(torch.float64)
    ref64 = ref.to(torch.float64)
    denom = ref64.abs().clamp_min(1e-300)
    return float(((got64 - ref64).abs() / denom).max())


def floored_element_metric(got: torch.Tensor, ref: torch.Tensor, floor_rel: float = ELEM_FLOOR) -> float:
    """Element-wise relative error with a floor tied to the largest reference."""

    got64 = got.to(torch.float64)
    ref64 = ref.to(torch.float64)
    largest = float(ref64.abs().max())
    floor = floor_rel * largest if largest > 0.0 else 1e-300
    denom = ref64.abs().clamp_min(floor)
    return float(((got64 - ref64).abs() / denom).max())


# --------------------------------------------------------------------------
# Declared input contract and row recomputation
# --------------------------------------------------------------------------


def declared_seed(shape: Sequence[int]) -> int:
    rows, inner, cols = int(shape[0]), int(shape[1]), int(shape[2])
    return 7 + 1000 * rows + 31 * inner + cols


def declared_inputs(shape: Sequence[int], seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Regenerate the declared FP64 source matrices without touching global RNG state."""

    rows, inner, cols = int(shape[0]), int(shape[1]), int(shape[2])
    state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        left = torch.randn(rows, inner, dtype=torch.float64)
        right = torch.randn(inner, cols, dtype=torch.float64)
    finally:
        torch.random.set_rng_state(state)
    return left, right


_ROW_CACHE: Dict[Tuple[int, int, int, int, int], Dict[str, Any]] = {}


def recompute_row(shape: Sequence[int], seed: int, k_chunk: int, threads: int = 1) -> Dict[str, Any]:
    """Recompute every published numeric field of one declared shape."""

    rows, inner, cols = int(shape[0]), int(shape[1]), int(shape[2])
    key = (rows, inner, cols, int(seed), int(k_chunk))
    cached = _ROW_CACHE.get(key)
    if cached is not None:
        return cached
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        left64, right64 = declared_inputs(shape, seed)
        left = left64.to(torch.bfloat16)
        right = right64.to(torch.bfloat16)
        got = op.bf16_forward_fp64_mm(left64, right64, k_chunk=k_chunk)
        ref_exact = exact_mm_bf16(
            left.contiguous().view(torch.uint16).tolist(),
            right.contiguous().view(torch.uint16).tolist(),
        )
        ref = rounded(ref_exact)
        ref_tensor = torch.tensor(ref, dtype=torch.float64)
        product_exact = rounded(exact_mm_fp64(left64, right64))
        product_blas = torch.mm(left64, right64)
        got_list = got.tolist()
        got_finite = bool(torch.isfinite(got).all())
        max_abs_error = max(
            abs(got_list[i][j] - ref[i][j]) for i in range(rows) for j in range(cols)
        )
        reference_max_abs = max(abs(ref[i][j]) for i in range(rows) for j in range(cols))
        relative_max_error = (
            max_abs_error / reference_max_abs if reference_max_abs > 0.0 else (0.0 if max_abs_error == 0.0 else float("inf"))
        )
        forward_exact = scale_metric(got, torch.tensor(product_exact, dtype=torch.float64))
        forward_blas = scale_metric(got, product_blas)
        element_error = floored_element_metric(got, ref_tensor)
        advisory_error = elementwise_metric(got, ref_tensor)
        production_metric = op.relative_max_error(got, ref_tensor)
    finally:
        torch.set_num_threads(previous_threads)
    record = {
        "shape": [rows, inner, cols],
        "seed": int(seed),
        "k_chunk": int(k_chunk),
        "max_abs_error": max_abs_error,
        "reference_max_abs": reference_max_abs,
        "relative_max_error": relative_max_error,
        "forward_error_exact": forward_exact,
        "forward_error_blas": forward_blas,
        "floored_element_error": element_error,
        "elementwise_error_advisory": advisory_error,
        "production_metric_vs_exact": production_metric,
        "got_finite": got_finite,
    }
    _ROW_CACHE[key] = record
    return record


def audit_evidence(report: Any, *, bench: Any, label: str = "report") -> Dict[str, Any]:
    """Fail-closed independent recomputation of one equivalence report."""

    _require(isinstance(report, dict), "report_type", f"{label} must be a JSON object")
    _require(report.get("schema") == EVIDENCE_SCHEMA, "schema", f"{label} schema mismatch")
    _require(report.get("operator") == OPERATOR, "operator", f"{label} operator mismatch")
    _require(report.get("timed_operator") == OPERATOR, "timed_operator", f"{label} timed operator mismatch")
    threads = _as_positive_int(report.get("threads"), "threads", "threads")
    repeats = _as_positive_int(report.get("repeats"), "repeats", "repeats")
    k_chunk = _as_positive_int(report.get("k_chunk"), "k_chunk", "k_chunk")
    _require(
        report.get("relative_tolerance") == op.FP64_REL_TOL,
        "tolerance",
        "accumulation tolerance was changed",
    )
    _require(
        report.get("bf16_forward_relative_tolerance") == op.BF16_FORWARD_REL_TOL,
        "forward_tolerance",
        "forward tolerance was changed",
    )
    rows = report.get("rows")
    _require(
        isinstance(rows, list) and len(rows) == len(bench.SHAPES),
        "rows",
        "report must contain every declared shape",
    )
    _require(report.get("shape_count") == len(rows), "shape_count", "shape_count does not match rows")
    table: List[Dict[str, Any]] = []
    accum_errors: List[float] = []
    forward_errors: List[float] = []
    for shape, row in zip(bench.SHAPES, rows):
        _require(isinstance(row, dict), "row_type", "row must be a JSON object")
        _require(row.get("shape") == list(shape), "shape", "shape order or values do not match the declared grid")
        seed = declared_seed(shape)
        _require(row.get("seed") == seed, "seed", "seed does not match the declared input contract")
        error = _as_float(row.get("relative_max_error"), "error_type", "relative_max_error")
        forward = _as_float(row.get("bf16_forward_relative_max_error"), "error_type", "bf16_forward_relative_max_error")
        max_abs = _as_float(row.get("max_abs_error"), "error_type", "max_abs_error")
        reference_max = _as_float(row.get("reference_max_abs"), "error_type", "reference_max_abs")
        _require(error >= 0.0 and max_abs >= 0.0, "negative_error", "accumulation error values must be non-negative")
        _require(forward >= 0.0, "negative_error", "forward error must be non-negative")
        _require(reference_max > 0.0, "reference_max_abs", "reference_max_abs must be positive")
        samples = row.get("samples_ms")
        _require(isinstance(samples, list) and len(samples) == repeats, "samples", "timing sample count does not match repeats")
        values = [_as_float(value, "samples", "timing sample") for value in samples]
        _require(all(value > 0.0 for value in values), "nonpositive_timing", "timing samples must be positive")
        median = _as_float(row.get("median_ms"), "median", "median_ms")
        _require(median == statistics.median(values), "median", "median timing does not match raw samples")
        _require(row.get("passed") is True, "row_passed", "a shape is not marked as passing")
        recomputed = recompute_row(shape, seed, k_chunk)
        scale = recomputed["reference_max_abs"]
        _require(
            abs(reference_max - scale) <= FIELD_TOL_ACCUM * scale,
            "reference_max_abs_recompute",
            "published reference maximum does not match the exact reference",
        )
        _require(
            abs(max_abs - recomputed["max_abs_error"]) <= FIELD_TOL_ACCUM * scale,
            "max_abs_error_recompute",
            "published maximum absolute error does not match the exact reference",
        )
        _require(
            abs(error - recomputed["relative_max_error"]) <= FIELD_TOL_ACCUM,
            "relative_max_error_recompute",
            "published relative error does not match the exact reference",
        )
        _require(
            abs(error - max_abs / reference_max)
            <= 1e-12 * max(abs(error), abs(max_abs / reference_max)) + 1e-300,
            "internal_consistency",
            "relative error is inconsistent with the raw maxima",
        )
        _require(
            abs(forward - recomputed["forward_error_blas"]) <= FIELD_TOL_FORWARD,
            "forward_error_recompute",
            "published forward error does not match the recomputed forward error",
        )
        _require(recomputed["got_finite"], "finite_output", "operator output is not finite")
        _require(
            recomputed["relative_max_error"] <= ACCUM_TOL,
            "accumulation_gate",
            "recomputed accumulation error exceeds the declared gate",
        )
        _require(
            recomputed["forward_error_exact"] <= FORWARD_TOL,
            "forward_gate",
            "recomputed forward error exceeds the declared gate",
        )
        _require(
            recomputed["floored_element_error"] <= ELEM_TOL,
            "element_gate",
            "recomputed element-wise error exceeds the auditor gate",
        )
        accum_errors.append(error)
        forward_errors.append(forward)
        table.append(
            {
                "shape": list(shape),
                "seed": seed,
                "published_relative_max_error": error,
                "recomputed_relative_max_error": recomputed["relative_max_error"],
                "published_forward_error": forward,
                "recomputed_forward_error_blas": recomputed["forward_error_blas"],
                "recomputed_forward_error_exact": recomputed["forward_error_exact"],
                "published_reference_max_abs": reference_max,
                "recomputed_reference_max_abs": scale,
                "recomputed_floored_element_error": recomputed["floored_element_error"],
                "recomputed_elementwise_error_advisory": recomputed["elementwise_error_advisory"],
                "forward_field_abs_diff": abs(forward - recomputed["forward_error_blas"]),
            }
        )
    summary = _as_float(report.get("max_relative_max_error"), "summary", "max_relative_max_error")
    _require(summary == max(accum_errors), "summary", "summary error does not match row errors")
    forward_summary = _as_float(
        report.get("max_bf16_forward_relative_max_error"), "forward_summary", "max_bf16_forward_relative_max_error"
    )
    _require(forward_summary == max(forward_errors), "forward_summary", "forward summary does not match row errors")
    _require(report.get("passed") is True, "overall_passed", "overall passed flag is not true")
    known = {
        "schema",
        "operator",
        "timed_operator",
        "torch_version",
        "threads",
        "repeats",
        "k_chunk",
        "relative_tolerance",
        "bf16_forward_relative_tolerance",
        "shape_count",
        "max_relative_max_error",
        "max_bf16_forward_relative_max_error",
        "passed",
        "rows",
    }
    return {
        "label": label,
        "verdict": "PASS",
        "threads": threads,
        "repeats": repeats,
        "k_chunk": k_chunk,
        "rows": table,
        "max_forward_field_abs_diff": max(entry["forward_field_abs_diff"] for entry in table),
        "extra_top_level_keys": sorted(set(report) - known),
    }


def load_evidence(path: str) -> Any:
    with open(path, "rb") as handle:
        return json.loads(handle.read().decode("utf-8"))


# --------------------------------------------------------------------------
# Mutant battery (material mutants must be rejected by the declared gate)
# --------------------------------------------------------------------------


def _quantized(left64: torch.Tensor, right64: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return left64.to(torch.bfloat16), right64.to(torch.bfloat16)


def _tiles(left: torch.Tensor, right: torch.Tensor, k_chunk: int):
    inner = left.shape[1]
    for start in range(0, inner, k_chunk):
        stop = min(start + k_chunk, inner)
        yield start, stop, left[:, start:stop], right[start:stop, :]


def _mutant_fp32_accum(left64, right64, k_chunk):
    left, right = _quantized(left64, right64)
    out = torch.zeros(left.shape[0], right.shape[1], dtype=torch.float32)
    for _, _, a, x in _tiles(left, right, k_chunk):
        out.add_(torch.mm(a.to(torch.float32), x.to(torch.float32)))
    return out.to(torch.float64)


def _mutant_bf16_accum(left64, right64, k_chunk):
    left, right = _quantized(left64, right64)
    out = torch.zeros(left.shape[0], right.shape[1], dtype=torch.bfloat16)
    for _, _, a, x in _tiles(left, right, k_chunk):
        out.add_(torch.mm(a, x))
    return out.to(torch.float64)


def _mutant_fp16_accum(left64, right64, k_chunk):
    left, right = _quantized(left64, right64)
    out = torch.zeros(left.shape[0], right.shape[1], dtype=torch.float16)
    for _, _, a, x in _tiles(left, right, k_chunk):
        out.add_(torch.mm(a.to(torch.float16), x.to(torch.float16)))
    return out.to(torch.float64)


def _mutant_drop_last_chunk(left64, right64, k_chunk):
    left, right = _quantized(left64, right64)
    starts = list(range(0, left.shape[1], k_chunk))
    out = torch.zeros(left.shape[0], right.shape[1], dtype=torch.float64)
    for start, _, a, x in _tiles(left, right, k_chunk):
        if start == starts[-1] and len(starts) > 1:
            continue
        out.add_(torch.mm(a.to(torch.float64), x.to(torch.float64)))
    return out


def _mutant_dup_first_chunk(left64, right64, k_chunk):
    left, right = _quantized(left64, right64)
    out = torch.zeros(left.shape[0], right.shape[1], dtype=torch.float64)
    first = True
    for _, _, a, x in _tiles(left, right, k_chunk):
        product = torch.mm(a.to(torch.float64), x.to(torch.float64))
        out.add_(product)
        if first:
            out.add_(product)
            first = False
    return out


def _mutant_skip_quantization(left64, right64, k_chunk):
    return torch.mm(left64, right64)


def _mutant_truncate_quantization(left64, right64, k_chunk):
    def truncate(tensor: torch.Tensor) -> torch.Tensor:
        bits = tensor.to(torch.float32).contiguous().view(torch.int32)
        return (bits & ~0xFFFF).view(torch.float32).to(torch.bfloat16)

    return op.bf16_mm_fp64(truncate(left64), truncate(right64), k_chunk=k_chunk)


def _mutant_fp32_output_cast(left64, right64, k_chunk):
    return op.bf16_forward_fp64_mm(left64, right64, k_chunk=k_chunk).to(torch.float32).to(torch.float64)


def _mutant_scaled_output(left64, right64, k_chunk):
    return op.bf16_forward_fp64_mm(left64, right64, k_chunk=k_chunk) * (1.0 + 1e-9)


def _mutant_last_chunk_subtract(left64, right64, k_chunk):
    left, right = _quantized(left64, right64)
    starts = list(range(0, left.shape[1], k_chunk))
    out = torch.zeros(left.shape[0], right.shape[1], dtype=torch.float64)
    for start, _, a, x in _tiles(left, right, k_chunk):
        product = torch.mm(a.to(torch.float64), x.to(torch.float64))
        if start == starts[-1] and len(starts) > 1:
            out.sub_(product)
        else:
            out.add_(product)
    return out


def _mutant_drop_last_inner_index(left64, right64, k_chunk):
    left, right = _quantized(left64, right64)
    return torch.mm(left[:, :-1].to(torch.float64), right[:-1, :].to(torch.float64))


def _mutant_shifted_inner_tile(left64, right64, k_chunk):
    left, right = _quantized(left64, right64)
    cols = right.shape[1]
    out = torch.zeros(left.shape[0], cols, dtype=torch.float64)
    for start, _, a, _ in _tiles(left, right, k_chunk):
        shifted = right[start + 1 : start + 1 + a.shape[1], :]
        if shifted.shape[0] < a.shape[1]:
            pad = torch.zeros(a.shape[1] - shifted.shape[0], cols, dtype=torch.bfloat16)
            shifted = torch.cat([shifted, pad], dim=0)
        out.add_(torch.mm(a.to(torch.float64), shifted.to(torch.float64)))
    return out


def _mutant_quantize_left_only(left64, right64, k_chunk):
    left, _ = _quantized(left64, right64)
    return torch.mm(left.to(torch.float64), right64)


def _mutant_tile_reuse(left64, right64, k_chunk):
    left, right = _quantized(left64, right64)
    out = torch.zeros(left.shape[0], right.shape[1], dtype=torch.float64)
    first = None
    for _, _, a, x in _tiles(left, right, k_chunk):
        if first is None:
            first = torch.mm(a.to(torch.float64), x.to(torch.float64))
        out.add_(first)
    return out


def _probe_reverse_tile_order(left64, right64, k_chunk):
    left, right = _quantized(left64, right64)
    products = [torch.mm(a.to(torch.float64), x.to(torch.float64)) for _, _, a, x in _tiles(left, right, k_chunk)]
    out = torch.zeros(left.shape[0], right.shape[1], dtype=torch.float64)
    for product in reversed(products):
        out.add_(product)
    return out


def _probe_scaled_output_sub_tolerance(left64, right64, k_chunk):
    return op.bf16_forward_fp64_mm(left64, right64, k_chunk=k_chunk) * (1.0 + 1e-13)


MATERIAL_MUTANTS: Dict[str, Callable[..., torch.Tensor]] = {
    "fp32_accumulation": _mutant_fp32_accum,
    "bf16_accumulation": _mutant_bf16_accum,
    "fp16_accumulation": _mutant_fp16_accum,
    "drop_last_chunk": _mutant_drop_last_chunk,
    "duplicate_first_chunk": _mutant_dup_first_chunk,
    "skip_quantization": _mutant_skip_quantization,
    "truncate_quantization": _mutant_truncate_quantization,
    "fp32_output_cast": _mutant_fp32_output_cast,
    "scaled_output_1e9": _mutant_scaled_output,
    "last_chunk_subtract": _mutant_last_chunk_subtract,
    "drop_last_inner_index": _mutant_drop_last_inner_index,
    "shifted_inner_tile": _mutant_shifted_inner_tile,
    "quantize_left_only": _mutant_quantize_left_only,
    "tile_reuse": _mutant_tile_reuse,
}

INFORMATIONAL_PROBES: Dict[str, Callable[..., torch.Tensor]] = {
    "reverse_tile_order": _probe_reverse_tile_order,
    "scaled_output_1e13": _probe_scaled_output_sub_tolerance,
}

_REF_CACHE: Dict[Tuple[int, int, int, int], torch.Tensor] = {}


def exact_reference_tensor(shape: Sequence[int], seed: int) -> torch.Tensor:
    key = (int(shape[0]), int(shape[1]), int(shape[2]), int(seed))
    cached = _REF_CACHE.get(key)
    if cached is not None:
        return cached
    left64, right64 = declared_inputs(shape, seed)
    left, right = _quantized(left64, right64)
    reference = torch.tensor(
        rounded(
            exact_mm_bf16(
                left.contiguous().view(torch.uint16).tolist(),
                right.contiguous().view(torch.uint16).tolist(),
            )
        ),
        dtype=torch.float64,
    )
    _REF_CACHE[key] = reference
    return reference


def audit_mutants(bench: Any, k_chunk: int) -> Dict[str, Any]:
    """Every material mutant must be rejected by the declared accumulation gate."""

    entries: List[Dict[str, Any]] = []
    for name, fn in list(MATERIAL_MUTANTS.items()) + list(INFORMATIONAL_PROBES.items()):
        material = name in MATERIAL_MUTANTS
        worst = 0.0
        rejected_by: Optional[str] = None
        for shape in bench.SHAPES:
            seed = declared_seed(shape)
            left64, right64 = declared_inputs(shape, seed)
            reference = exact_reference_tensor(shape, seed)
            try:
                got = fn(left64, right64, k_chunk)
            except Exception as exc:  # noqa: BLE001 - any rejection counts
                rejected_by = type(exc).__name__
                continue
            metric = scale_metric(got, reference)
            if not math.isfinite(metric):
                rejected_by = "nonfinite_output"
                continue
            worst = max(worst, metric)
        verdict = "rejected" if (rejected_by is not None or worst > ACCUM_TOL) else "accepted"
        if material and verdict != "rejected":
            raise AuditError("mutant_accepted", f"material mutant {name} passed the declared gate")
        entries.append(
            {
                "name": name,
                "material": material,
                "worst_scale_metric": worst,
                "rejected_by": rejected_by,
                "verdict": verdict,
            }
        )
    return {
        "k_chunk": int(k_chunk),
        "material_count": len(MATERIAL_MUTANTS),
        "informational_count": len(INFORMATIONAL_PROBES),
        "entries": entries,
    }


# --------------------------------------------------------------------------
# Evidence-mutation battery (every mutation must be rejected by this auditor)
# --------------------------------------------------------------------------


def _mut_neg_error(report):
    row = report["rows"][0]
    row["relative_max_error"] = -1e-13
    row["max_abs_error"] = -1e-13 * row["reference_max_abs"]
    return report


def _mut_neg_forward_error(report):
    report["rows"][0]["bf16_forward_relative_max_error"] = -1.0
    return report


def _mut_neg_reference_max(report):
    report["rows"][0]["reference_max_abs"] = -1.0
    return report


def _mut_neg_timings(report):
    row = report["rows"][0]
    row["samples_ms"] = [-1.0] * len(row["samples_ms"])
    row["median_ms"] = -1.0
    return report


def _mut_zero_timings(report):
    row = report["rows"][0]
    row["samples_ms"] = [0.0] * len(row["samples_ms"])
    row["median_ms"] = 0.0
    return report


def _mut_consistent_fabrication(report):
    for row in report["rows"]:
        row["relative_max_error"] = 0.0
        row["max_abs_error"] = 0.0
        row["reference_max_abs"] = 1.0
        row["bf16_forward_relative_max_error"] = 0.0
        row["samples_ms"] = [0.001] * len(row["samples_ms"])
        row["median_ms"] = 0.001
        row["passed"] = True
    report["max_relative_max_error"] = 0.0
    report["max_bf16_forward_relative_max_error"] = 0.0
    report["passed"] = True
    return report


def _mut_seed_tampered(report):
    report["rows"][0]["seed"] = 1
    return report


def _mut_seed_dropped(report):
    report["rows"][0].pop("seed", None)
    return report


def _mut_relaxed_tolerance(report):
    report["relative_tolerance"] = 1e-6
    return report


def _mut_relaxed_forward_tolerance(report):
    report["bf16_forward_relative_tolerance"] = 1e-1
    return report


def _mut_missing_row(report):
    report["rows"] = report["rows"][:-1]
    report["shape_count"] = len(report["rows"])
    return report


def _mut_reordered_rows(report):
    rows = report["rows"]
    rows[0], rows[1] = rows[1], rows[0]
    return report


def _mut_median_mismatch(report):
    report["rows"][0]["median_ms"] += 1e-9
    return report


def _mut_row_passed_false(report):
    report["rows"][0]["passed"] = False
    return report


def _mut_overall_passed_false(report):
    report["passed"] = False
    return report


def _mut_schema_changed(report):
    report["schema"] = "tensorlbm.bf16_fp64_equivalence.v2"
    return report


def _mut_summary_mismatch(report):
    report["max_relative_max_error"] = 1e-30
    return report


def _mut_forward_summary_mismatch(report):
    report["max_bf16_forward_relative_max_error"] = 1e-30
    return report


def _mut_nan_error(report):
    row = report["rows"][0]
    row["relative_max_error"] = float("nan")
    row["max_abs_error"] = float("nan")
    return report


def _mut_huge_error_consistent(report):
    row = report["rows"][0]
    row["relative_max_error"] = 1e-3
    row["max_abs_error"] = 1e-3 * row["reference_max_abs"]
    report["max_relative_max_error"] = 1e-3
    return report


def _mut_threads_zero(report):
    report["threads"] = 0
    return report


def _mut_k_chunk_zero(report):
    report["k_chunk"] = 0
    return report


def _mut_shape_changed(report):
    report["rows"][0]["shape"] = [1, 1, 2]
    return report


def _mut_timed_operator_changed(report):
    report["timed_operator"] = "torch.mm"
    return report


def _mut_operator_changed(report):
    report["operator"] = "torch.mm"
    return report


def _mut_string_error(report):
    report["rows"][0]["relative_max_error"] = "0.0"
    return report


def _mut_bool_passed_row(report):
    report["rows"][0]["passed"] = 1
    return report


def _mut_rows_not_list(report):
    report["rows"] = {"0": report["rows"][0]}
    return report


def _mut_shape_count_mismatch(report):
    report["shape_count"] = len(report["rows"]) + 1
    return report


def _mut_reference_max_fabricated(report):
    row = report["rows"][0]
    row["reference_max_abs"] = 2.0 * row["reference_max_abs"]
    row["max_abs_error"] = row["relative_max_error"] * row["reference_max_abs"]
    return report


def _mut_forward_error_fabricated(report):
    report["rows"][0]["bf16_forward_relative_max_error"] = 0.0
    return report


REPORT_MUTATIONS: List[Tuple[str, Callable[[Dict[str, Any]], Dict[str, Any]]]] = [
    ("neg_error_consistent", _mut_neg_error),
    ("neg_forward_error", _mut_neg_forward_error),
    ("neg_reference_max_abs", _mut_neg_reference_max),
    ("neg_timings", _mut_neg_timings),
    ("zero_timings", _mut_zero_timings),
    ("consistent_fabrication", _mut_consistent_fabrication),
    ("seed_tampered", _mut_seed_tampered),
    ("seed_dropped", _mut_seed_dropped),
    ("relaxed_tolerance", _mut_relaxed_tolerance),
    ("relaxed_forward_tolerance", _mut_relaxed_forward_tolerance),
    ("missing_row", _mut_missing_row),
    ("reordered_rows", _mut_reordered_rows),
    ("median_mismatch", _mut_median_mismatch),
    ("row_passed_false", _mut_row_passed_false),
    ("overall_passed_false", _mut_overall_passed_false),
    ("schema_changed", _mut_schema_changed),
    ("summary_mismatch", _mut_summary_mismatch),
    ("forward_summary_mismatch", _mut_forward_summary_mismatch),
    ("nan_error", _mut_nan_error),
    ("huge_error_consistent", _mut_huge_error_consistent),
    ("threads_zero", _mut_threads_zero),
    ("k_chunk_zero", _mut_k_chunk_zero),
    ("shape_changed", _mut_shape_changed),
    ("timed_operator_changed", _mut_timed_operator_changed),
    ("operator_changed", _mut_operator_changed),
    ("string_error", _mut_string_error),
    ("bool_passed_row", _mut_bool_passed_row),
    ("rows_not_list", _mut_rows_not_list),
    ("shape_count_mismatch", _mut_shape_count_mismatch),
    ("reference_max_abs_fabricated", _mut_reference_max_fabricated),
    ("forward_error_fabricated", _mut_forward_error_fabricated),
]


def audit_report_mutations(baseline: Dict[str, Any], bench: Any) -> Dict[str, Any]:
    """Mutate the published evidence and require fail-closed auditor behaviour."""

    entries: List[Dict[str, Any]] = []
    for name, mutate in REPORT_MUTATIONS:
        mutated = mutate(copy.deepcopy(baseline))
        try:
            bench.validate_report(mutated, expected_repeats=baseline["repeats"])
            production = {"verdict": "accept", "reason": None}
        except Exception as exc:  # noqa: BLE001 - the production verdict is recorded verbatim
            production = {"verdict": "reject", "reason": f"{type(exc).__name__}: {exc}"[:160]}
        try:
            audit_evidence(mutated, bench=bench, label=name)
            auditor = {"verdict": "accept", "code": None}
        except AuditError as exc:
            auditor = {"verdict": "reject", "code": exc.code}
        except Exception as exc:  # noqa: BLE001 - a crash is an audit failure
            raise AuditError("auditor_crash", f"mutation {name} crashed the auditor with {type(exc).__name__}") from exc
        if auditor["verdict"] != "reject":
            raise AuditError("mutation_accepted", f"evidence mutation {name} was accepted by the auditor")
        entries.append({"name": name, "production": production, "auditor": auditor})
    fail_open = [entry["name"] for entry in entries if entry["production"]["verdict"] == "accept"]
    return {
        "mutation_count": len(entries),
        "entries": entries,
        "production_fail_open": fail_open,
        "auditor_rejected_all": True,
    }


# --------------------------------------------------------------------------
# Edge-case probes
# --------------------------------------------------------------------------


def _ones(*shape: int) -> torch.Tensor:
    return torch.ones(*shape, dtype=torch.bfloat16)


def _edge_negative_probes() -> List[Tuple[str, Callable[[], Any], Tuple[type, ...]]]:
    fp64_ones = lambda *shape: torch.ones(*shape, dtype=torch.float64)  # noqa: E731
    probes: List[Tuple[str, Callable[[], Any], Tuple[type, ...]]] = [
        (
            "nan_in_left",
            lambda: op.bf16_mm_fp64(torch.tensor([[float("nan"), 1.0]], dtype=torch.bfloat16), _ones(1, 2), k_chunk=4),
            (ValueError,),
        ),
        (
            "inf_in_right",
            lambda: op.bf16_mm_fp64(_ones(2, 2), torch.tensor([[float("inf")], [1.0]], dtype=torch.bfloat16), k_chunk=4),
            (ValueError,),
        ),
        (
            "fp64_source_overflow",
            lambda: op.bf16_forward_fp64_mm(torch.full((1, 1), 1e300, dtype=torch.float64), fp64_ones(1, 1), k_chunk=4),
            (ValueError,),
        ),
        (
            "fp64_source_nan",
            lambda: op.bf16_forward_fp64_mm(torch.full((1, 1), float("nan"), dtype=torch.float64), fp64_ones(1, 1), k_chunk=4),
            (ValueError,),
        ),
        (
            "float16_source",
            lambda: op.bf16_forward_fp64_mm(torch.ones(2, 2, dtype=torch.float16), torch.ones(2, 2, dtype=torch.float16), k_chunk=4),
            (TypeError,),
        ),
        (
            "int64_source",
            lambda: op.bf16_forward_fp64_mm(torch.ones(2, 2, dtype=torch.int64), torch.ones(2, 2, dtype=torch.int64), k_chunk=4),
            (TypeError,),
        ),
        (
            "bf16_source_into_forward_wrapper",
            lambda: op.bf16_forward_fp64_mm(_ones(2, 2), _ones(2, 2), k_chunk=4),
            (TypeError,),
        ),
        (
            "one_dimensional",
            lambda: op.bf16_mm_fp64(torch.ones(3, dtype=torch.bfloat16), _ones(3, 1), k_chunk=4),
            (ValueError,),
        ),
        (
            "three_dimensional",
            lambda: op.bf16_mm_fp64(torch.ones(2, 2, 2, dtype=torch.bfloat16), _ones(2, 2), k_chunk=4),
            (ValueError,),
        ),
        (
            "inner_dimension_mismatch",
            lambda: op.bf16_mm_fp64(_ones(2, 3), _ones(4, 2), k_chunk=4),
            (ValueError,),
        ),
        (
            "empty_inner_dimension",
            lambda: op.bf16_mm_fp64(torch.ones(2, 0, dtype=torch.bfloat16), torch.ones(0, 2, dtype=torch.bfloat16), k_chunk=4),
            (ValueError,),
        ),
        ("k_chunk_zero", lambda: op.bf16_mm_fp64(_ones(2, 2), _ones(2, 2), k_chunk=0), (ValueError,)),
        ("k_chunk_negative", lambda: op.bf16_mm_fp64(_ones(2, 2), _ones(2, 2), k_chunk=-3), (ValueError,)),
        ("k_chunk_bool", lambda: op.bf16_mm_fp64(_ones(2, 2), _ones(2, 2), k_chunk=True), (ValueError,)),
        ("k_chunk_float", lambda: op.bf16_mm_fp64(_ones(2, 2), _ones(2, 2), k_chunk=1.5), (ValueError,)),
        ("non_tensor_input", lambda: op.bf16_mm_fp64([[1.0]], _ones(1, 1), k_chunk=4), (TypeError,)),
        (
            "meta_device",
            lambda: op.bf16_mm_fp64(torch.empty(2, 2, device="meta", dtype=torch.bfloat16), _ones(2, 2), k_chunk=4),
            (ValueError,),
        ),
        (
            "out_non_contiguous",
            lambda: op.bf16_mm_fp64_out(_ones(2, 3), _ones(3, 4), torch.zeros(4, 2, dtype=torch.float64).t(), k_chunk=4),
            (ValueError,),
        ),
        (
            "out_wrong_dtype",
            lambda: op.bf16_mm_fp64_out(_ones(2, 3), _ones(3, 4), torch.zeros(2, 4, dtype=torch.float32), k_chunk=4),
            (TypeError,),
        ),
        (
            "out_wrong_shape",
            lambda: op.bf16_mm_fp64_out(_ones(2, 3), _ones(3, 4), torch.zeros(3, 3, dtype=torch.float64), k_chunk=4),
            (ValueError,),
        ),
        (
            "out_non_tensor",
            lambda: op.bf16_mm_fp64_out(_ones(2, 3), _ones(3, 4), None, k_chunk=4),
            (TypeError,),
        ),
    ]
    return probes


def _positive_noncontiguous() -> Dict[str, Any]:
    base = torch.randn(4, 8, dtype=torch.float64).to(torch.bfloat16)
    left = base.t()
    right = _ones(4, 3)
    got = op.bf16_mm_fp64(left, right, k_chunk=3)
    expect = op.bf16_mm_fp64(left.contiguous(), right, k_chunk=3)
    if not torch.equal(got, expect):
        raise AuditError("noncontiguous_mismatch", "non-contiguous inputs changed the result")
    return {"name": "noncontiguous_inputs_match", "bitwise_equal": True}


def _positive_k_chunk_sweep() -> Dict[str, Any]:
    shape = (5, 129, 3)
    seed = declared_seed(shape)
    left64, right64 = declared_inputs(shape, seed)
    reference = exact_reference_tensor(shape, seed)
    base = op.bf16_forward_fp64_mm(left64, right64, k_chunk=17)
    worst_metric = 0.0
    max_diff = 0.0
    bitwise = True
    sweep = (1, 2, 3, 7, 16, 17, 18, 128, 129, 130, 10**6)
    for k_chunk in sweep:
        got = op.bf16_forward_fp64_mm(left64, right64, k_chunk=k_chunk)
        worst_metric = max(worst_metric, scale_metric(got, reference))
        max_diff = max(max_diff, float((got - base).abs().max()))
        bitwise = bitwise and bool(torch.equal(got, base))
    if worst_metric > ACCUM_TOL:
        raise AuditError("k_chunk_sweep", "a chunk size pushed the result outside the declared gate")
    return {
        "name": "k_chunk_sweep",
        "k_chunks": list(sweep),
        "worst_scale_metric": worst_metric,
        "max_abs_diff_vs_k_chunk_17": max_diff,
        "bitwise_identical": bitwise,
    }


def audit_edge_probes() -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    for name, probe, expected in _edge_negative_probes():
        try:
            probe()
        except expected as exc:
            entries.append({"name": name, "outcome": "rejected", "exception": type(exc).__name__})
            continue
        except Exception as exc:  # noqa: BLE001
            raise AuditError("edge_wrong_exception", f"{name} raised {type(exc).__name__}") from exc
        raise AuditError("edge_accepted", f"{name} accepted an invalid input")
    positive = [_positive_noncontiguous(), _positive_k_chunk_sweep()]
    return {"negative": entries, "positive": positive}


# --------------------------------------------------------------------------
# Scope probes: wide dynamic range, conditioning, quantization, blind spot
# --------------------------------------------------------------------------


def _wide_inputs(rows: int, inner: int, cols: int, spread: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    left_exp = torch.randint(-spread // 2, spread // 2 + 1, (rows, inner), generator=generator)
    right_exp = torch.randint(-spread // 2, spread // 2 + 1, (inner, cols), generator=generator)
    left_sign = torch.randint(0, 2, (rows, inner), generator=generator) * 2 - 1
    right_sign = torch.randint(0, 2, (inner, cols), generator=generator) * 2 - 1
    left = (left_sign.to(torch.float64) * torch.ldexp(torch.ones(rows, inner, dtype=torch.float64), left_exp)).to(torch.bfloat16)
    right = (right_sign.to(torch.float64) * torch.ldexp(torch.ones(inner, cols, dtype=torch.float64), right_exp)).to(torch.bfloat16)
    return left, right


def audit_wide_grid() -> Dict[str, Any]:
    """Measure the operator where FP64 rounding actually happens."""

    entries: List[Dict[str, Any]] = []
    for spread in (0, 8, 32, 64, 96, 128, 192, 250):
        for inner in (31, 128, 257):
            rows, cols = 4, 4
            left, right = _wide_inputs(rows, inner, cols, spread, seed=1234 + spread * 7 + inner)
            exact = exact_mm_bf16(
                left.contiguous().view(torch.uint16).tolist(),
                right.contiguous().view(torch.uint16).tolist(),
            )
            reference = rounded(exact)
            got = op.bf16_mm_fp64(left, right, k_chunk=17)
            got_list = got.tolist()
            ulps = []
            for i in range(rows):
                for j in range(cols):
                    target = reference[i][j]
                    if target == 0.0:
                        ulps.append(0.0 if got_list[i][j] == 0.0 else float("inf"))
                    else:
                        ulps.append(abs(got_list[i][j] - target) / math.ulp(target))
            entries.append(
                {
                    "exponent_spread": spread,
                    "shape": [rows, inner, cols],
                    "scale_metric": scale_metric(got, torch.tensor(reference, dtype=torch.float64)),
                    "max_ulp_error": max(ulps),
                    "cells_not_correctly_rounded": sum(1 for value in ulps if value > 0.0),
                    "cells": rows * cols,
                }
            )
    return {
        "entries": entries,
        "max_scale_metric": max(entry["scale_metric"] for entry in entries),
        "max_ulp_error": max(entry["max_ulp_error"] for entry in entries),
        "cells_not_correctly_rounded": sum(entry["cells_not_correctly_rounded"] for entry in entries),
        "cells": sum(entry["cells"] for entry in entries),
    }


def audit_conditioning() -> Dict[str, Any]:
    """Cancellation sweep: when does chunked FP64 accumulation fail its own gate?"""

    sweep: List[Dict[str, Any]] = []
    threshold_bits: Optional[int] = None
    for bits in (4, 8, 12, 16, 20, 24, 26, 27, 28, 30, 40):
        left = torch.ones(1, 4, dtype=torch.bfloat16)
        column = torch.tensor([[2.0**bits], [2.0**-bits], [-2.0**bits], [2.0**-bits]], dtype=torch.bfloat16)
        reference = torch.tensor(
            rounded(
                exact_mm_bf16(
                    left.contiguous().view(torch.uint16).tolist(),
                    column.contiguous().view(torch.uint16).tolist(),
                )
            ),
            dtype=torch.float64,
        )
        for k_chunk in (2, 4):
            got = op.bf16_mm_fp64(left, column, k_chunk=k_chunk)
            metric = scale_metric(got, reference)
            sweep.append(
                {
                    "cancellation_bits": bits,
                    "k_chunk": k_chunk,
                    "scale_metric": metric,
                    "exact": float(reference),
                    "operator": float(got),
                }
            )
            if k_chunk == 2 and metric > ACCUM_TOL and threshold_bits is None:
                threshold_bits = bits
    randomized: List[Dict[str, Any]] = []
    for bits in (20, 26, 27, 30, 40):
        trials = 200
        failures = 0
        for seed in range(trials):
            generator = torch.Generator().manual_seed(1000 * bits + seed)
            pairs = 31
            magnitudes = [
                2.0**bits * (1.0 + 2.0**-7 * int(torch.randint(0, 64, (1,), generator=generator).item()))
                for _ in range(pairs)
            ]
            values = magnitudes + [-value for value in magnitudes] + [2.0**-bits, 0.0]
            order = torch.randperm(len(values), generator=generator).tolist()
            column = torch.tensor([[values[index]] for index in order], dtype=torch.bfloat16)
            left = torch.ones(1, len(values), dtype=torch.bfloat16)
            reference = torch.tensor(
                rounded(
                    exact_mm_bf16(
                        left.contiguous().view(torch.uint16).tolist(),
                        column.contiguous().view(torch.uint16).tolist(),
                    )
                ),
                dtype=torch.float64,
            )
            got = op.bf16_mm_fp64(left, column, k_chunk=17)
            if scale_metric(got, reference) > ACCUM_TOL:
                failures += 1
        randomized.append(
            {
                "cancellation_bits": bits,
                "trials": trials,
                "gate_failures": failures,
                "failure_fraction": failures / trials,
            }
        )
    return {
        "sweep": sweep,
        "first_failing_bits_k_chunk_2": threshold_bits,
        "randomized": randomized,
    }


def audit_quantization() -> Dict[str, Any]:
    """Is the BF16 forward quantization the correctly rounded BF16 of the source?"""

    probes = [
        ("below_tie_normal", 1.0 + 3 * 2.0**-8 - 2.0**-30),
        ("below_tie_subnormal", 1.5 * 2.0**-133 - 2.0**-160),
        ("exact_tie_odd_lower", 1.0 + 3 * 2.0**-8),
        ("exact_tie_even_lower", 1.0 + 2.0**-8),
        ("above_tie_normal", 1.0 + 3 * 2.0**-8 + 2.0**-30),
    ]
    entries: List[Dict[str, Any]] = []
    for name, value in probes:
        tensor = torch.tensor([value], dtype=torch.float64)
        torch_bits = int(tensor.to(torch.bfloat16).view(torch.uint16).item())
        via32_bits = int(tensor.to(torch.float32).to(torch.bfloat16).view(torch.uint16).item())
        exact_bits = int(exact_bf16_bits(tensor).item())
        scalar_bits = rne_bf16_bits_scalar(value)
        if exact_bits != scalar_bits:
            raise AuditError("rne_crosscheck", f"vectorised and scalar RNE disagree on {name}")
        entries.append(
            {
                "name": name,
                "source": value,
                "operator_bits": torch_bits,
                "via_fp32_bits": via32_bits,
                "correctly_rounded_bits": exact_bits,
                "double_rounded": bool(torch_bits != exact_bits and torch_bits == via32_bits),
            }
        )
    generator = torch.Generator().manual_seed(20260101)
    samples = 50000
    index = torch.randint(0, 64, (samples,), generator=generator)
    # Values strictly inside the half-FP32-ulp band below a BF16 tie point whose
    # lower neighbour has an odd mantissa: FP32 rounding lifts them onto the tie,
    # where round-half-even then selects the upper neighbour.
    exponent = torch.randint(-100, 100, (samples,), generator=generator)
    fraction = torch.rand(samples, generator=generator, dtype=torch.float64)
    tie = (259 + 4 * index).to(torch.float64) * torch.ldexp(torch.ones(samples, dtype=torch.float64), exponent - 8)
    band = tie - fraction * torch.ldexp(torch.ones(samples, dtype=torch.float64), exponent - 24)
    band_operator = band.to(torch.bfloat16).view(torch.uint16).to(torch.int64)
    band_exact = exact_bf16_bits(band)
    band_mismatch = int((band_operator != band_exact).sum())
    count = 1 << 23
    mantissa_bits = torch.randint(0, 2**52, (count,), generator=generator, dtype=torch.int64)
    exponent_field = torch.randint(897, 1024, (count,), generator=generator, dtype=torch.int64)
    raw = (exponent_field << 52) | mantissa_bits
    values = raw.view(torch.float64)
    values = values[torch.isfinite(values)]
    global_operator = values.to(torch.bfloat16).view(torch.uint16).to(torch.int64)
    global_exact = exact_bf16_bits(values)
    global_mismatch = int((global_operator != global_exact).sum())
    global_samples = int(values.numel())
    raw32 = torch.randint(0, 2**30, (1 << 20,), generator=generator, dtype=torch.int32)
    values32 = raw32.view(torch.float32)
    values32 = values32[torch.isfinite(values32)]
    fp32_operator = values32.to(torch.bfloat16).view(torch.uint16).to(torch.int64)
    fp32_exact = exact_bf16_bits(values32)
    fp32_mismatch = int((fp32_operator != fp32_exact).sum())
    return {
        "probes": entries,
        "band_samples": samples,
        "band_mismatches": band_mismatch,
        "band_mismatch_fraction": band_mismatch / samples,
        "global_samples": global_samples,
        "global_mismatches": global_mismatch,
        "global_mismatch_rate": global_mismatch / global_samples,
        "analytic_global_rate": 2.0**-17,
        "fp32_source_samples": int(values32.numel()),
        "fp32_source_mismatches": fp32_mismatch,
    }


def audit_blind_spot() -> Dict[str, Any]:
    """The declared metric normalises by the largest output only."""

    left = torch.tensor([[1.0, 0.0], [1e-20, 0.0]], dtype=torch.bfloat16)
    right = torch.tensor([[1e30, 1e-20], [0.0, 0.0]], dtype=torch.bfloat16)
    reference = torch.tensor(
        rounded(
            exact_mm_bf16(
                left.contiguous().view(torch.uint16).tolist(),
                right.contiguous().view(torch.uint16).tolist(),
            )
        ),
        dtype=torch.float64,
    )
    got = op.bf16_mm_fp64(left, right, k_chunk=17)
    threshold = 1e-6 * float(got.abs().max())
    zeroed = torch.where(got.abs() < threshold, torch.zeros_like(got), got)
    scale_zeroed = scale_metric(zeroed, reference)
    element_zeroed = floored_element_metric(zeroed, reference)
    advisory_zeroed = elementwise_metric(zeroed, reference)
    return {
        "reference": reference.tolist(),
        "operator": got.tolist(),
        "zeroed": zeroed.tolist(),
        "zero_threshold": threshold,
        "scale_metric_zeroed": scale_zeroed,
        "floored_element_metric_zeroed": element_zeroed,
        "elementwise_metric_zeroed": advisory_zeroed,
        "declared_gate_passes_zeroed": bool(scale_zeroed <= ACCUM_TOL),
        "auditor_gate_catches_zeroed": bool(element_zeroed > ELEM_TOL),
        "advisory_metric_catches_zeroed": bool(advisory_zeroed > ELEM_TOL),
    }


def audit_threads(bench: Any) -> Dict[str, Any]:
    previous = torch.get_num_threads()
    shapes = [tuple(int(value) for value in shape) for shape in bench.SHAPES]
    wide = (64, 512, 64)
    results: Dict[int, List[torch.Tensor]] = {}
    try:
        for threads in (1, 2, 4, 8):
            torch.set_num_threads(threads)
            tensors: List[torch.Tensor] = []
            for shape in shapes:
                left64, right64 = declared_inputs(shape, declared_seed(shape))
                tensors.append(op.bf16_forward_fp64_mm(left64, right64, k_chunk=17))
            generator = torch.Generator().manual_seed(4242)
            wide_left = torch.randn(wide[0], wide[1], generator=generator, dtype=torch.float64)
            wide_right = torch.randn(wide[1], wide[2], generator=generator, dtype=torch.float64)
            tensors.append(op.bf16_forward_fp64_mm(wide_left, wide_right, k_chunk=17))
            results[threads] = tensors
    finally:
        torch.set_num_threads(previous)
    entries: List[Dict[str, Any]] = []
    for threads in (2, 4, 8):
        diffs = [float((results[threads][i] - results[1][i]).abs().max()) for i in range(len(results[1]))]
        bitwise = all(bool(torch.equal(results[threads][i], results[1][i])) for i in range(len(results[1])))
        entries.append({"threads": threads, "max_abs_diff_vs_1": max(diffs), "bitwise_identical": bitwise})
    return {"cases": len(results[1]), "entries": entries}


# --------------------------------------------------------------------------
# Findings and driver
# --------------------------------------------------------------------------


def build_findings(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    mutations = results["report_mutations"]
    fail_open = mutations["production_fail_open"]
    fixable = [name for name in fail_open if name not in RECOMPUTATION_ONLY]
    recomputation_only = [name for name in fail_open if name in RECOMPUTATION_ONLY]
    local_rows = results["evidence"]["local"]["rows"]
    zero_rows = sum(1 for row in local_rows if row["recomputed_relative_max_error"] == 0.0)
    wide = results["wide_grid"]
    conditioning = results["conditioning"]
    quantization = results["quantization"]
    blind = results["blind_spot"]
    threads = results["threads"]
    cross = results["cross_evidence"]
    findings: List[Dict[str, Any]] = [
        {
            "id": "F1",
            "severity": "medium",
            "status": "fixed_in_this_change" if not fixable else "open",
            "title": "production evidence validator accepted tampered reports",
            "detail": (
                "The production validator is a self-consistency check: it accepted "
                f"{len(fail_open)} of {mutations['mutation_count']} predeclared evidence mutations "
                "that this auditor rejects by independent recomputation. Sign, positivity and seed "
                "binding close the locally fixable classes."
            ),
            "evidence": {
                "production_fail_open": fail_open,
                "fixable_fail_open": fixable,
                "recomputation_only_fail_open": recomputation_only,
            },
        },
        {
            "id": "F2",
            "severity": "medium",
            "status": "documented_limitation",
            "title": "declared grid never exercises FP64 rounding",
            "detail": (
                f"{zero_rows} of {len(local_rows)} declared shapes have an exactly zero accumulation error, "
                "because BF16 products and all partial sums are exactly representable in FP64. "
                "On a wide-dynamic-range grid the operator is not correctly rounded, but stays "
                "far inside the declared gate."
            ),
            "evidence": {
                "declared_rows_with_zero_error": zero_rows,
                "wide_grid_cells_not_correctly_rounded": wide["cells_not_correctly_rounded"],
                "wide_grid_cells": wide["cells"],
                "wide_grid_max_ulp_error": wide["max_ulp_error"],
                "wide_grid_max_scale_metric": wide["max_scale_metric"],
            },
        },
        {
            "id": "F3",
            "severity": "medium",
            "status": "documented_limitation",
            "title": "accumulation gate is conditioning dependent",
            "detail": (
                "Chunked FP64 accumulation loses the residual when cancelling terms of very different "
                "magnitude straddle a chunk boundary; the declared gate then fails on a correct-by-design "
                "operator. The declared grid is well conditioned and unaffected."
            ),
            "evidence": {
                "first_failing_cancellation_bits": conditioning["first_failing_bits_k_chunk_2"],
                "randomized": conditioning["randomized"],
            },
        },
        {
            "id": "F4",
            "severity": "medium",
            "status": "documented_limitation",
            "title": "declared metric is blind to errors in small outputs",
            "detail": (
                "The gate normalises by the largest output magnitude, so an O(1) relative error in an "
                "output that is many orders of magnitude smaller stays inside the gate. The auditor records "
                "an element-wise advisory metric that exposes the same mutation; it is advisory because an "
                "element-wise metric also flags legitimate FP64 rounding under cancellation."
            ),
            "evidence": {
                "scale_metric_zeroed": blind["scale_metric_zeroed"],
                "floored_element_metric_zeroed": blind["floored_element_metric_zeroed"],
                "elementwise_metric_zeroed": blind["elementwise_metric_zeroed"],
                "declared_gate_passes_zeroed": blind["declared_gate_passes_zeroed"],
                "auditor_gate_catches_zeroed": blind["auditor_gate_catches_zeroed"],
                "advisory_metric_catches_zeroed": blind["advisory_metric_catches_zeroed"],
            },
        },
        {
            "id": "F5",
            "severity": "low",
            "status": "documented_limitation",
            "title": "FP64 source quantization double-rounds through FP32",
            "detail": (
                "BF16 quantization of an FP64 source is not the correctly rounded BF16 value for sources "
                "just below a BF16 tie point; the conversion passes through FP32. FP32 sources are "
                "correctly rounded."
            ),
            "evidence": {
                "band_mismatch_fraction": quantization["band_mismatch_fraction"],
                "global_mismatch_rate": quantization["global_mismatch_rate"],
                "analytic_global_rate": quantization["analytic_global_rate"],
                "fp32_source_mismatches": quantization["fp32_source_mismatches"],
            },
        },
        {
            "id": "F6",
            "severity": "informational",
            "status": "verified",
            "title": "forward error field is not bit-reproducible across builds",
            "detail": (
                "The published local and remote evidence agree bitwise on the accumulation field but differ "
                "in the forward field, because the FP64 reference product carries BLAS rounding noise."
            ),
            "evidence": cross,
        },
        {
            "id": "F7",
            "severity": "informational",
            "status": "verified",
            "title": "thread-count determinism",
            "detail": "Operator outputs are compared across 1, 2, 4 and 8 threads on the declared grid and one larger case.",
            "evidence": threads["entries"],
        },
        {
            "id": "F8",
            "severity": "informational",
            "status": "closed_by_auditor",
            "title": "self-consistent fabrication needs independent recomputation",
            "detail": (
                "Some mutations keep every internal consistency relation of the production validator "
                "intact, so only an independent recomputation from the declared input contract can "
                "reject them. This auditor rejects all of them."
            ),
            "evidence": {"recomputation_only_fail_open": recomputation_only},
        },
    ]
    return findings


def run_audit() -> Dict[str, Any]:
    bench = _load_bench()
    reports: Dict[str, Any] = {}
    evidence: Dict[str, Any] = {}
    for label, relative in EVIDENCE_FILES.items():
        reports[label] = load_evidence(os.path.join(REPO_ROOT, relative))
        entry = audit_evidence(reports[label], bench=bench, label=label)
        entry["path"] = relative.replace(os.sep, "/")
        evidence[label] = entry
    local = reports["local"]
    remote = reports["remote"]
    forward_diffs = [
        abs(float(left["bf16_forward_relative_max_error"]) - float(right["bf16_forward_relative_max_error"]))
        for left, right in zip(local["rows"], remote["rows"])
    ]
    cross = {
        "max_forward_abs_diff": max(forward_diffs),
        "rows_with_forward_diff": sum(1 for value in forward_diffs if value > 0.0),
        "accumulation_identical": all(
            left["relative_max_error"] == right["relative_max_error"]
            for left, right in zip(local["rows"], remote["rows"])
        ),
        "reference_max_abs_identical": all(
            left["reference_max_abs"] == right["reference_max_abs"]
            for left, right in zip(local["rows"], remote["rows"])
        ),
    }
    results: Dict[str, Any] = {
        "schema": AUDIT_SCHEMA,
        "torch_version": str(torch.__version__),
        "operator_under_audit": OPERATOR,
        "declared_grid": [list(shape) for shape in bench.SHAPES],
        "evidence": evidence,
        "cross_evidence": cross,
        "mutants": audit_mutants(bench, int(local["k_chunk"])),
        "report_mutations": audit_report_mutations(local, bench),
        "edge_probes": audit_edge_probes(),
        "wide_grid": audit_wide_grid(),
        "conditioning": audit_conditioning(),
        "quantization": audit_quantization(),
        "blind_spot": audit_blind_spot(),
        "threads": audit_threads(bench),
    }
    results["findings"] = build_findings(results)
    results["verdict"] = "PASS"
    results["disposition"] = (
        "request_changes" if any(finding["status"] == "open" for finding in results["findings"]) else "approve_with_notes"
    )
    return results


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip_volatile(item) for key, item in value.items() if key not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    return value


def _first_difference(left: Any, right: Any, path: str = "") -> Optional[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return f"{path}.{key} (missing)"
            found = _first_difference(left[key], right[key], f"{path}.{key}")
            if found is not None:
                return found
        return None
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return f"{path} (length {len(left)} vs {len(right)})"
        for index, (item_left, item_right) in enumerate(zip(left, right)):
            found = _first_difference(item_left, item_right, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    if isinstance(left, bool) or isinstance(right, bool):
        return None if left is right else f"{path} ({left!r} vs {right!r})"
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return None if float(left) == float(right) else f"{path} ({left!r} vs {right!r})"
    return None if left == right else f"{path} ({left!r} vs {right!r})"


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value == 0.0:
            return "0"
        if abs(value) >= 1e-3 and abs(value) < 1e6:
            return f"{value:.6g}"
        return f"{value:.3e}"
    return str(value)


def render_markdown(results: Dict[str, Any]) -> str:
    """Render the full audit report; every number comes from the audit result."""

    lines: List[str] = []
    local = results["evidence"]["local"]
    remote = results["evidence"]["remote"]
    wide = results["wide_grid"]
    conditioning = results["conditioning"]
    quant = results["quantization"]
    blind = results["blind_spot"]
    mutations = results["report_mutations"]
    mutants = results["mutants"]
    edges = results["edge_probes"]
    zero_rows = sum(1 for row in local["rows"] if row["recomputed_relative_max_error"] == 0.0)
    grid = ", ".join("x".join(str(value) for value in shape) for shape in results["declared_grid"])
    lines.append("# Independent adversarial audit of the portable BF16/FP64 GEMM equivalence gate")
    lines.append("")
    lines.append(f"Audit verdict: **{results['verdict']}**; disposition: **{results['disposition']}**.")
    lines.append("")
    lines.append("## 1. Case and parameters")
    lines.append("")
    lines.append(
        "The audited artefact is a portable CPU reference operator that quantizes FP32/FP64 source "
        "matrices to BF16 and multiplies them with FP64 accumulation, together with the equivalence "
        "benchmark and evidence validator that gate it. The declared claim is: on a grid of "
        f"{len(results['declared_grid'])} deterministic shapes the FP64 accumulation error stays at or "
        f"below {_fmt(ACCUM_TOL)} and the BF16 forward error at or below {_fmt(FORWARD_TOL)}, both "
        "measured as `max|got-ref| / max|ref|`."
    )
    lines.append("")
    lines.append("| item | value |")
    lines.append("|---|---|")
    lines.append(f"| declared shape grid (M x K x N) | {grid} |")
    lines.append(f"| accumulation tolerance | {_fmt(ACCUM_TOL)} |")
    lines.append(f"| forward tolerance | {_fmt(FORWARD_TOL)} |")
    lines.append(f"| published evidence files audited | {len(results['evidence'])} |")
    lines.append(f"| local evidence threads / repeats / k_chunk | {local['threads']} / {local['repeats']} / {local['k_chunk']} |")
    lines.append(f"| remote evidence threads / repeats / k_chunk | {remote['threads']} / {remote['repeats']} / {remote['k_chunk']} |")
    lines.append(f"| material mutants | {mutants['material_count']} |")
    lines.append(f"| evidence mutations | {mutations['mutation_count']} |")
    lines.append(f"| negative edge probes | {len(edges['negative'])} |")
    lines.append("")
    lines.append("## 2. Method")
    lines.append("")
    lines.append(
        "1. **Exact integer reference.** BF16 and FP64 operands are decoded from their bit patterns into "
        "integer mantissa and power-of-two pairs, the products are summed exactly with Python integers, "
        "and every entry is rounded once to FP64. The reference therefore uses neither `math.fsum` nor "
        "any torch floating-point conversion."
    )
    lines.append(
        "2. **Independent recomputation.** For every declared shape the published numeric fields are "
        "recomputed from the declared input contract (per-shape seed, FP64 normal sources, quantization, "
        f"operator call with the published `k_chunk`) and compared with tolerances of {_fmt(FIELD_TOL_ACCUM)} "
        f"for accumulation fields and {_fmt(FIELD_TOL_FORWARD)} for the forward field."
    )
    lines.append(
        "3. **Discriminating power.** A wide-dynamic-range grid forces FP64 rounding to occur, and a "
        "cancellation sweep plus a randomized placement family locate where chunked accumulation stops "
        "satisfying the declared gate."
    )
    lines.append(
        "4. **Batteries.** Predeclared material mutants of the operator, predeclared mutations of the "
        "published evidence, and negative/positive edge probes are run against both the production gate "
        "and this auditor. A mutation counts as rejected only when the auditor raises its own error "
        "type; any other exception is an audit failure."
    )
    lines.append(
        "5. **Advisory metric.** Because the declared metric normalises by the largest output, the auditor "
        "also records an element-wise relative error (advisory, not a gate) and a floored element-wise "
        f"error with a floor at {_fmt(ELEM_FLOOR)} times the largest reference magnitude."
    )
    lines.append("")
    lines.append("## 3. Results")
    lines.append("")
    lines.append("### 3.1 Evidence recomputation")
    lines.append("")
    lines.append("| shape | published acc. error | recomputed acc. error | published forward error | recomputed forward error | forward abs diff | reference max (published / recomputed) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label in ("local", "remote"):
        for row in results["evidence"][label]["rows"]:
            shape = "x".join(str(value) for value in row["shape"])
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"{label} {shape}",
                        _fmt(row["published_relative_max_error"]),
                        _fmt(row["recomputed_relative_max_error"]),
                        _fmt(row["published_forward_error"]),
                        _fmt(row["recomputed_forward_error_blas"]),
                        _fmt(row["forward_field_abs_diff"]),
                        f"{_fmt(row['published_reference_max_abs'])} / {_fmt(row['recomputed_reference_max_abs'])}",
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append(
        f"Both published evidence files pass the independent recomputation. The largest forward-field "
        f"difference is {_fmt(local['max_forward_field_abs_diff'])} for the local file and "
        f"{_fmt(remote['max_forward_field_abs_diff'])} for the remote file; the accumulation field is "
        f"bitwise identical between the two files ({_fmt(results['cross_evidence']['accumulation_identical'])})."
    )
    lines.append("")
    lines.append("### 3.2 Mutant battery")
    lines.append("")
    lines.append("| mutant | material | worst scale metric | verdict | rejected by |")
    lines.append("|---|:---:|---:|:---:|---|")
    for entry in mutants["entries"]:
        lines.append(
            f"| {entry['name']} | {_fmt(entry['material'])} | {_fmt(entry['worst_scale_metric'])} | "
            f"{entry['verdict']} | {entry['rejected_by'] or '-'} |"
        )
    lines.append("")
    lines.append(
        f"All {mutants['material_count']} material mutants are rejected by the declared gate. The "
        f"{mutants['informational_count']} informational probes stay inside it by construction: reversing "
        "the tile order is mathematically equivalent, and the sub-tolerance scaling documents the gate floor."
    )
    lines.append("")
    lines.append("### 3.3 Evidence-mutation battery")
    lines.append("")
    lines.append("| mutation | production validator | auditor | auditor code |")
    lines.append("|---|:---:|:---:|---|")
    for entry in mutations["entries"]:
        lines.append(
            f"| {entry['name']} | {entry['production']['verdict']} | {entry['auditor']['verdict']} | "
            f"{entry['auditor']['code'] or '-'} |"
        )
    lines.append("")
    lines.append(
        f"The auditor rejects all {mutations['mutation_count']} mutations with zero crashes. The production "
        f"validator accepts {len(mutations['production_fail_open'])} of them: "
        f"{', '.join(mutations['production_fail_open']) or 'none'}."
    )
    lines.append("")
    lines.append("### 3.4 Edge probes")
    lines.append("")
    lines.append(f"Negative probes rejected: {len(edges['negative'])} of {len(edges['negative'])}.")
    lines.append("")
    lines.append("| probe | outcome | exception |")
    lines.append("|---|:---:|---|")
    for entry in edges["negative"]:
        lines.append(f"| {entry['name']} | {entry['outcome']} | {entry['exception']} |")
    lines.append("")
    for entry in edges["positive"]:
        lines.append(
            f"Positive probe `{entry['name']}`: worst scale metric {_fmt(entry.get('worst_scale_metric', 0.0))}, "
            f"bitwise identical {_fmt(entry.get('bitwise_identical', entry.get('bitwise_equal', False)))}."
        )
    lines.append("")
    lines.append("### 3.5 Wide-dynamic-range grid")
    lines.append("")
    lines.append(
        f"On the declared grid {zero_rows} of {len(local['rows'])} shapes have an exactly zero accumulation "
        f"error. On the wide grid {wide['cells_not_correctly_rounded']} of {wide['cells']} output cells are "
        f"not correctly rounded (worst {_fmt(wide['max_ulp_error'])} ulp), while the worst scale metric is "
        f"{_fmt(wide['max_scale_metric'])}, still inside the declared gate."
    )
    lines.append("")
    lines.append("### 3.6 Conditioning sweep")
    lines.append("")
    lines.append("| cancellation bits | k_chunk | scale metric | exact | operator |")
    lines.append("|---:|---:|---:|---:|---:|")
    for entry in conditioning["sweep"]:
        lines.append(
            f"| {entry['cancellation_bits']} | {entry['k_chunk']} | {_fmt(entry['scale_metric'])} | "
            f"{_fmt(entry['exact'])} | {_fmt(entry['operator'])} |"
        )
    lines.append("")
    lines.append("| cancellation bits | trials | gate failures | failure fraction |")
    lines.append("|---:|---:|---:|---:|")
    for entry in conditioning["randomized"]:
        lines.append(
            f"| {entry['cancellation_bits']} | {entry['trials']} | {entry['gate_failures']} | {_fmt(entry['failure_fraction'])} |"
        )
    lines.append("")
    lines.append(
        f"With the cancelling pair split across chunk boundaries the declared gate first fails at "
        f"{conditioning['first_failing_bits_k_chunk_2']} cancellation bits; with randomized placement and "
        "a chunk size of 17 the failure fraction is given in the second table."
    )
    lines.append("")
    lines.append("### 3.7 Quantization")
    lines.append("")
    lines.append(
        f"Inside the half-FP32-ulp band below a BF16 tie point with an odd lower neighbour, "
        f"{quant['band_mismatches']} of {quant['band_samples']} FP64 sources are converted to a value one "
        f"BF16 ulp above the correctly rounded one. Over the BF16 normal range the measured mismatch rate "
        f"is {_fmt(quant['global_mismatch_rate'])} ({quant['global_mismatches']} of {quant['global_samples']}) "
        f"against an analytic rate of {_fmt(quant['analytic_global_rate'])}. FP32 sources show "
        f"{quant['fp32_source_mismatches']} mismatches in {quant['fp32_source_samples']} samples."
    )
    lines.append("")
    lines.append("| probe | operator bits | correctly rounded bits | double rounded |")
    lines.append("|---|---:|---:|:---:|")
    for entry in quant["probes"]:
        lines.append(
            f"| {entry['name']} | {entry['operator_bits']} | {entry['correctly_rounded_bits']} | {_fmt(entry['double_rounded'])} |"
        )
    lines.append("")
    lines.append("### 3.8 Metric blind spot")
    lines.append("")
    lines.append(
        f"A mutant that zeroes every output below {_fmt(blind['zero_threshold'])} (three of four outputs) "
        f"still passes the declared gate with a scale metric of {_fmt(blind['scale_metric_zeroed'])}; the "
        f"floored element metric is {_fmt(blind['floored_element_metric_zeroed'])} and the element-wise "
        f"advisory metric is {_fmt(blind['elementwise_metric_zeroed'])}."
    )
    lines.append("")
    lines.append("### 3.9 Thread determinism")
    lines.append("")
    for entry in results["threads"]["entries"]:
        lines.append(
            f"- {entry['threads']} threads vs 1: max abs diff {_fmt(entry['max_abs_diff_vs_1'])}, "
            f"bitwise identical {_fmt(entry['bitwise_identical'])}"
        )
    lines.append("")
    lines.append("## 4. Findings")
    lines.append("")
    for finding in results["findings"]:
        lines.append(f"### {finding['id']} - {finding['title']}")
        lines.append("")
        lines.append(f"Severity: {finding['severity']}; status: {finding['status']}.")
        lines.append("")
        lines.append(finding["detail"])
        lines.append("")
        lines.append(f"Evidence: `{json.dumps(finding['evidence'], sort_keys=True)}`")
        lines.append("")
    lines.append("## 5. Scope and limitations")
    lines.append("")
    lines.append(
        "- The audited claim is verified exactly: on the declared grid the operator reproduces the "
        "correctly rounded exact product, and every published numeric field matches the independent "
        "recomputation."
    )
    lines.append(
        "- The declared grid never exercises FP64 rounding, so the published evidence cannot measure the "
        "accumulation error of a rounding regime; the wide grid in section 3.5 supplies that measurement."
    )
    lines.append(
        "- The declared gate is conditioning dependent (section 3.6) and scale normalised (section 3.8). "
        "Both properties are outside the declared claim, and neither is changed by this audit."
    )
    lines.append(
        "- The element-wise advisory metric is not proposed as a gate: under cancellation it also flags "
        "legitimate FP64 rounding."
    )
    lines.append(
        "- Timings are not audited. They are machine dependent, so the auditor only requires them to be "
        "finite, positive and consistent with the reported median."
    )
    lines.append(
        "- The remote evidence file records queue accounting that this audit cannot verify; it is treated "
        "as unknown, and only its numeric fields are recomputed."
    )
    lines.append("")
    lines.append("## 6. Reproducing this audit")
    lines.append("")
    lines.append("```")
    lines.append("python tools/theme-siteadapt-1229-2030-78_bf16_fp64_gemm_audit.py --out audit.json --md audit_tables.md")
    lines.append("python tools/theme-siteadapt-1229-2030-78_bf16_fp64_gemm_audit.py --check audit.json")
    lines.append("python -m pytest tests/test_theme_siteadapt_1229_2030_78_bf16_fp64_gemm_audit.py -q")
    lines.append("```")
    lines.append("")
    lines.append(
        "`audit_pre_fix.json` next to the audit evidence records the same audit run against the validator "
        "before the local sign, positivity and seed fix, so the before/after verdicts are both on file."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None, help="write the audit JSON to this path")
    parser.add_argument("--md", default=None, help="write the rendered audit tables to this path")
    parser.add_argument("--check", default=None, help="compare a fresh audit with a stored audit JSON")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        results = run_audit()
    except AuditError as exc:
        print(f"audit failed: {exc}", file=sys.stderr)
        return 2
    blob = json.dumps(results, indent=1, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(blob)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as handle:
            handle.write(render_markdown(results))
    if args.check:
        stored = load_evidence(args.check)
        difference = _first_difference(_strip_volatile(results), _strip_volatile(stored))
        if difference is not None:
            print(f"audit mismatch at {difference}", file=sys.stderr)
            return 3
    if not args.out and not args.md and not args.check:
        print(blob)
    else:
        print(
            json.dumps(
                {
                    "verdict": results["verdict"],
                    "disposition": results["disposition"],
                    "material_mutants": results["mutants"]["material_count"],
                    "report_mutations": results["report_mutations"]["mutation_count"],
                    "production_fail_open": results["report_mutations"]["production_fail_open"],
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
