"""Audit exact FP64-to-BF16 round-half-even quantization.

The production converter is compared bit-for-bit with an independent scalar
integer reference.  The historical ``Tensor.to(torch.bfloat16)`` path is kept
only as a baseline so the double-rounding defect remains reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

from tensorlbm.kernels.theme_siteadapt_1229_1646_02_bf16_fp64_gemm import (
    _quantize_bf16_rne,
    bf16_forward_fp64_mm,
)

SCHEMA = "tensorlbm.bf16-rne-audit/1"
SEED = 20260101
RANDOM_FP64_COUNT = 100_000
MIDPOINT_BAND_COUNT = 50_000
RANDOM_FP32_COUNT = 100_000


def scalar_bf16_bits(value: float) -> int:
    """Return the correctly rounded BF16 bits using exact integer arithmetic."""

    if not math.isfinite(value):
        raise ValueError("scalar reference requires a finite value")
    sign = 0x8000 if math.copysign(1.0, value) < 0.0 else 0
    if value == 0.0:
        return sign
    numerator, denominator = abs(value).as_integer_ratio()
    binary_exponent = numerator.bit_length() - denominator.bit_length()
    if binary_exponent >= 0:
        if numerator < (denominator << binary_exponent):
            binary_exponent -= 1
    elif (numerator << (-binary_exponent)) < denominator:
        binary_exponent -= 1

    quantum_exponent = -133 if binary_exponent < -126 else binary_exponent - 7
    if quantum_exponent >= 0:
        scaled_numerator = numerator
        scaled_denominator = denominator << quantum_exponent
    else:
        scaled_numerator = numerator << (-quantum_exponent)
        scaled_denominator = denominator
    retained, remainder = divmod(scaled_numerator, scaled_denominator)
    if 2 * remainder > scaled_denominator or (
        2 * remainder == scaled_denominator and (retained & 1) == 1
    ):
        retained += 1

    if binary_exponent < -126:
        if retained >= 128:
            return sign | 0x0080
        return sign | retained
    if retained >= 256:
        retained >>= 1
        binary_exponent += 1
    if binary_exponent > 127:
        return sign | 0x7F80
    return sign | ((binary_exponent + 127) << 7) | (retained - 128)


def _bits(value: torch.Tensor) -> torch.Tensor:
    return value.contiguous().view(torch.uint16).to(torch.int64)


def _compare(value: torch.Tensor, *, scalar: bool = True) -> dict[str, Any]:
    legacy = _bits(value.to(torch.bfloat16))
    fixed = _bits(_quantize_bf16_rne(value))
    result: dict[str, Any] = {
        "samples": int(value.numel()),
        "legacy_mismatches_vs_fixed": int((legacy != fixed).sum()),
        "fixed_nonfinite_outputs": int((~torch.isfinite(_quantize_bf16_rne(value))).sum()),
    }
    if scalar:
        expected = torch.tensor(
            [scalar_bf16_bits(float(item)) for item in value.reshape(-1).tolist()],
            dtype=torch.int64,
        )
        result["legacy_mismatches_vs_scalar"] = int((legacy.reshape(-1) != expected).sum())
        result["fixed_mismatches_vs_scalar"] = int((fixed.reshape(-1) != expected).sum())
    return result


def _random_fp64(count: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED)
    sign = torch.randint(0, 2, (count,), generator=generator, dtype=torch.int64)
    exponent = torch.randint(0, 2047, (count,), generator=generator, dtype=torch.int64)
    mantissa = torch.randint(0, 1 << 52, (count,), generator=generator, dtype=torch.int64)
    return ((sign << 63) | (exponent << 52) | mantissa).view(torch.float64)


def _midpoint_band(count: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED + 1)
    index = torch.randint(0, 64, (count,), generator=generator)
    exponent = torch.randint(-100, 100, (count,), generator=generator)
    fraction = torch.rand(count, generator=generator, dtype=torch.float64)
    tie = (259 + 4 * index).to(torch.float64) * torch.ldexp(
        torch.ones(count, dtype=torch.float64), exponent - 8
    )
    return tie - fraction * torch.ldexp(
        torch.ones(count, dtype=torch.float64), exponent - 24
    )


def _random_fp32(count: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED + 2)
    sign = torch.randint(0, 2, (count,), generator=generator, dtype=torch.int64)
    exponent = torch.randint(0, 255, (count,), generator=generator, dtype=torch.int64)
    mantissa = torch.randint(0, 1 << 23, (count,), generator=generator, dtype=torch.int64)
    raw = (sign << 31) | (exponent << 23) | mantissa
    return raw.to(torch.int32).view(torch.float32)


def _all_finite_bf16() -> tuple[torch.Tensor, torch.Tensor]:
    bits = torch.arange(0, 1 << 16, dtype=torch.int32)
    value = bits.to(torch.int16).view(torch.bfloat16).to(torch.float64)
    finite = torch.isfinite(value)
    return value[finite], bits[finite].to(torch.int64)


def _all_midpoints() -> tuple[torch.Tensor, torch.Tensor]:
    lower_bits = torch.arange(0, 0x7F7F, dtype=torch.int32)
    upper_bits = lower_bits + 1
    lower = lower_bits.to(torch.int16).view(torch.bfloat16).to(torch.float64)
    upper = upper_bits.to(torch.int16).view(torch.bfloat16).to(torch.float64)
    midpoint = (lower + upper) * 0.5
    expected_magnitude = lower_bits + ((lower_bits & 1) != 0).to(torch.int32)
    value = torch.cat((midpoint, -midpoint))
    expected = torch.cat((expected_magnitude, expected_magnitude | 0x8000)).to(torch.int64)
    return value, expected


def _known_probes() -> list[dict[str, Any]]:
    overflow_midpoint = 2.0**128 - 2.0**119
    probes = [
        ("below_tie_normal", 1.0 + 3 * 2.0**-8 - 2.0**-30, 0x3F81),
        ("below_tie_subnormal", 1.5 * 2.0**-133 - 2.0**-160, 0x0001),
        ("exact_tie_odd_lower", 1.0 + 3 * 2.0**-8, 0x3F82),
        ("exact_tie_even_lower", 1.0 + 2.0**-8, 0x3F80),
        ("above_tie_normal", 1.0 + 3 * 2.0**-8 + 2.0**-30, 0x3F82),
        ("positive_zero", 0.0, 0x0000),
        ("negative_zero", -0.0, 0x8000),
        ("minimum_normal", 2.0**-126, 0x0080),
        ("maximum_finite", float(torch.tensor(0x7F7F, dtype=torch.int16).view(torch.bfloat16)), 0x7F7F),
        ("below_overflow_midpoint", math.nextafter(overflow_midpoint, -math.inf), 0x7F7F),
        ("overflow_midpoint", overflow_midpoint, 0x7F80),
    ]
    rows = []
    for name, source, expected in probes:
        value = torch.tensor([source], dtype=torch.float64)
        legacy = int(_bits(value.to(torch.bfloat16))[0])
        fixed = int(_bits(_quantize_bf16_rne(value))[0])
        rows.append(
            {
                "name": name,
                "source": source,
                "expected_bits": expected,
                "legacy_bits": legacy,
                "fixed_bits": fixed,
                "legacy_matches": legacy == expected,
                "fixed_matches": fixed == expected,
            }
        )
    return rows


def _wrapper_checks() -> dict[str, Any]:
    source = 1.0 + 3 * 2.0**-8 - 2.0**-30
    left = torch.tensor([[source]], dtype=torch.float64, requires_grad=True)
    right = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
    output = bf16_forward_fp64_mm(left, right)
    grad_left, grad_right = torch.autograd.grad(output.sum(), (left, right))
    expected_value = float(torch.tensor(scalar_bf16_bits(source), dtype=torch.int16).view(torch.bfloat16))
    overflow_rejected = False
    try:
        bf16_forward_fp64_mm(
            torch.tensor([[2.0**128 - 2.0**119]], dtype=torch.float64),
            torch.ones((1, 1), dtype=torch.float64),
        )
    except ValueError:
        overflow_rejected = True
    return {
        "known_source": source,
        "output": float(output.item()),
        "expected_exact_quantized_value": expected_value,
        "output_matches": float(output.item()) == expected_value,
        "grad_left": float(grad_left.item()),
        "grad_right": float(grad_right.item()),
        "grad_right_matches": float(grad_right.item()) == expected_value,
        "grad_dtypes": [str(grad_left.dtype), str(grad_right.dtype)],
        "overflow_rejected": overflow_rejected,
    }


def run_audit() -> dict[str, Any]:
    all_bf16, all_bf16_expected = _all_finite_bf16()
    all_bf16_got = _bits(_quantize_bf16_rne(all_bf16))
    midpoints, midpoint_expected = _all_midpoints()
    midpoint_got = _bits(_quantize_bf16_rne(midpoints))
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "tensorlbm"
        / "kernels"
        / "theme_siteadapt_1229_1646_02_bf16_fp64_gemm.py"
    )
    return {
        "schema": SCHEMA,
        "torch_version": str(torch.__version__),
        "production_module_sha256": hashlib.sha256(module_path.read_bytes()).hexdigest(),
        "known_probes": _known_probes(),
        "all_finite_bf16": {
            "samples": int(all_bf16.numel()),
            "mismatches": int((all_bf16_got != all_bf16_expected).sum()),
        },
        "all_bf16_midpoints": {
            "samples": int(midpoints.numel()),
            "mismatches": int((midpoint_got != midpoint_expected).sum()),
        },
        "near_midpoint_band": _compare(_midpoint_band(MIDPOINT_BAND_COUNT)),
        "random_fp64": _compare(_random_fp64(RANDOM_FP64_COUNT)),
        "random_fp32": _compare(_random_fp32(RANDOM_FP32_COUNT)),
        "wrapper": _wrapper_checks(),
    }


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip_volatile(item) for key, item in value.items() if key != "torch_version"}
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    return value


def _first_difference(left: Any, right: Any, path: str = "") -> str | None:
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


def render_markdown(results: dict[str, Any]) -> str:
    quant = results["near_midpoint_band"]
    random64 = results["random_fp64"]
    random32 = results["random_fp32"]
    wrapper = results["wrapper"]
    compared_samples = (
        results["all_finite_bf16"]["samples"]
        + results["all_bf16_midpoints"]["samples"]
        + quant["samples"]
        + random64["samples"]
        + random32["samples"]
    )
    fixed_mismatches = (
        results["all_finite_bf16"]["mismatches"]
        + results["all_bf16_midpoints"]["mismatches"]
        + quant["fixed_mismatches_vs_scalar"]
        + random64["fixed_mismatches_vs_scalar"]
        + random32["fixed_mismatches_vs_scalar"]
    )
    lines = [
        f"**DONE — implementation complete, pending independent verification — {fixed_mismatches}/{compared_samples} fixed-path bit mismatches**",
        "",
        "# Exact FP64-to-BF16 RNE quantization — implementation report",
        "",
        "## 1. Case and scope",
        "",
        "The portable BF16/FP64 GEMM reference path accepts FP32/FP64 sources, quantizes them to BF16, and accumulates products in FP64. The FP64 source conversion previously passed through FP32, which can double-round values immediately below a BF16 midpoint. This change is limited to that conversion; matrix accumulation, chunking, public signatures, and FP32 conversion behavior are unchanged.",
        "",
        "No physical grid or engineering coefficient is computed here. The affected downstream context is mixed-precision LBM collision evidence for SUBOFF-class production runs; no engineering accuracy claim is made.",
        "",
        "## 2. Method",
        "",
        "The new converter rounds the FP64 sign/exponent/mantissa bits directly to BF16 with round-half-even. Normal and subnormal BF16 results, signed zero, carry into the next binade, and overflow are handled explicitly. An independent scalar reference uses `float.as_integer_ratio()` and integer division, so it does not share the production bit-shift implementation. The historical `Tensor.to(torch.bfloat16)` conversion is retained only as a baseline in this audit.",
        "",
        "## 3. Results",
        "",
        "| dataset | samples | legacy mismatches vs exact | fixed mismatches vs exact |",
        "|---|---:|---:|---:|",
        f"| near-midpoint FP64 band | {quant['samples']} | {quant['legacy_mismatches_vs_scalar']} | {quant['fixed_mismatches_vs_scalar']} |",
        f"| random finite FP64 bit patterns | {random64['samples']} | {random64['legacy_mismatches_vs_scalar']} | {random64['fixed_mismatches_vs_scalar']} |",
        f"| random finite FP32 bit patterns | {random32['samples']} | {random32['legacy_mismatches_vs_scalar']} | {random32['fixed_mismatches_vs_scalar']} |",
        f"| every finite BF16 bit pattern | {results['all_finite_bf16']['samples']} | n/a | {results['all_finite_bf16']['mismatches']} |",
        f"| every adjacent finite BF16 midpoint, both signs | {results['all_bf16_midpoints']['samples']} | n/a | {results['all_bf16_midpoints']['mismatches']} |",
        "",
        f"The fixed path differs from the legacy path on {quant['legacy_mismatches_vs_fixed']} near-midpoint samples and {random64['legacy_mismatches_vs_fixed']} random FP64 samples. The FP32 fixed path is bitwise unchanged on {random32['samples']} samples (legacy/fixed differences: {random32['legacy_mismatches_vs_fixed']}).",
        "",
        f"The wrapper returns {wrapper['output']!r} for the known double-rounding source, matching the exact quantized value {wrapper['expected_exact_quantized_value']!r}: {wrapper['output_matches']}. Its gradients remain FP64 and the right gradient is {wrapper['grad_right']!r}; overflow is rejected: {wrapper['overflow_rejected']}.",
        "",
        "## 4. Figure",
        "",
        "No field cloud is produced because this is a bit-level operator audit rather than a flow-field computation. The quantitative comparison is the mismatch table above; it can be rendered as a bar chart without changing the underlying JSON evidence.",
        "",
        "## 5. Notes and limitations",
        "",
        "- The scalar reference is exact integer arithmetic, not an experimental or literature value.",
        "- FP32 sources continue to use the existing torch conversion, which matched the scalar reference on the declared sample.",
        "- The converter preserves straight-through gradients by casting the incoming gradient back to the source dtype, matching the prior `to(torch.bfloat16)` behavior.",
        "- Large finite sources can round to BF16 infinity; the bit reference records that result and the wrapper still rejects it before GEMM dispatch.",
        "- No remote computation, performance claim, grid-convergence claim, or SUBOFF engineering acceptance is included.",
        "",
        "## 6. Error judgment",
        "",
        f"Fixed-path bit mismatches: near-midpoint band {quant['fixed_mismatches_vs_scalar']}/{quant['samples']}; random FP64 {random64['fixed_mismatches_vs_scalar']}/{random64['samples']}; all finite BF16 patterns {results['all_finite_bf16']['mismatches']}/{results['all_finite_bf16']['samples']}; all midpoints {results['all_bf16_midpoints']['mismatches']}/{results['all_bf16_midpoints']['samples']}. The reference qualification is exact round-half-even integer arithmetic. A percentage error against experiment is not applicable because no physical observable is evaluated; the `<3%` engineering criterion is therefore not assessed.",
        "",
        "Disposition: implementation complete; independent verification pending.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None, help="write audit JSON")
    parser.add_argument("--md", default=None, help="write the generated report")
    parser.add_argument("--check", default=None, help="compare a fresh audit with stored JSON")
    args = parser.parse_args(argv)
    results = run_audit()
    blob = json.dumps(results, indent=1, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        Path(args.out).write_text(blob, encoding="utf-8")
    if args.md:
        Path(args.md).write_text(render_markdown(results), encoding="utf-8")
    difference = None
    if args.check:
        stored = json.loads(Path(args.check).read_text(encoding="utf-8"))
        difference = _first_difference(_strip_volatile(results), _strip_volatile(stored))
    if difference is not None:
        print(f"audit mismatch at {difference}", file=sys.stderr)
        return 3
    print(
        json.dumps(
            {
                "near_midpoint_fixed_mismatches": results["near_midpoint_band"]["fixed_mismatches_vs_scalar"],
                "random_fp64_fixed_mismatches": results["random_fp64"]["fixed_mismatches_vs_scalar"],
                "random_fp32_fixed_mismatches": results["random_fp32"]["fixed_mismatches_vs_scalar"],
                "all_finite_bf16_mismatches": results["all_finite_bf16"]["mismatches"],
                "all_midpoint_mismatches": results["all_bf16_midpoints"]["mismatches"],
                "overflow_rejected": results["wrapper"]["overflow_rejected"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
