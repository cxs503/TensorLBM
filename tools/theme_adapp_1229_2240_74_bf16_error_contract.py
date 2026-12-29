#!/usr/bin/env python3
"""Scale-safe error metrics and a fail-closed domain gate for BF16 VJP references.

The existing both-operand reference states that its analytic BF16 error bound applies
away from BF16 underflow, but the public wrapper does not enforce that precondition.  This
tool reproduces the resulting out-of-domain gradients, adds stable normalized-error metrics,
and provides a checked wrapper that rejects unsupported magnitudes before they can silently
produce NaN, infinity, or bound-violating gradients.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.autograd.function import once_differentiable


SCHEMA = "tensorlbm.bf16-scale-safe-error-contract/v1"
BF16_EPS = 2.0**-8
_LN10 = math.log(10.0)


def _load_legacy():
    path = Path(__file__).with_name("theme_adapp_1229_1727_26_bf16_vjp_both_operands.py")
    spec = importlib.util.spec_from_file_location("theme_adapp_1229_1727_26_bf16_vjp_both_operands", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the legacy BF16 VJP reference")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_LEGACY = _load_legacy()
_quantize_bf16 = _LEGACY._quantize_bf16
_product = _LEGACY._product


def _require_finite(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if value.dtype != torch.float64:
        raise ValueError(f"{name} must have dtype float64")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")


def _max_abs(value: torch.Tensor) -> float:
    if value.numel() == 0:
        return 0.0
    return float(value.abs().max())


def _log_l2(value: torch.Tensor) -> float:
    """Return log(||value||_2) without squaring unscaled FP64 values."""
    _require_finite("value", value)
    scale = _max_abs(value)
    if scale == 0.0:
        return -math.inf
    scaled = value / scale
    return math.log(scale) + 0.5 * math.log(float(scaled.square().sum()))


def _log_l2_difference(actual: torch.Tensor, reference: torch.Tensor) -> float:
    if actual.shape != reference.shape:
        raise ValueError("actual and reference must have the same shape")
    _require_finite("actual", actual)
    _require_finite("reference", reference)
    scale = max(_max_abs(actual), _max_abs(reference))
    if scale == 0.0:
        return -math.inf
    difference = actual / scale - reference / scale
    squared_sum = float(difference.square().sum())
    if squared_sum == 0.0:
        return -math.inf
    return math.log(scale) + 0.5 * math.log(squared_sum)


def relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    """Scale-safe relative L2 error; infinity is returned for a nonzero error over zero reference."""
    if actual.shape != reference.shape:
        raise ValueError("actual and reference must have the same shape")
    _require_finite("actual", actual)
    _require_finite("reference", reference)
    scale = max(_max_abs(actual), _max_abs(reference))
    if scale == 0.0:
        return 0.0
    actual_scaled = actual / scale
    reference_scaled = reference / scale
    denominator = float(reference_scaled.square().sum())
    if denominator == 0.0:
        return math.inf
    numerator = float((actual_scaled - reference_scaled).square().sum())
    return math.sqrt(numerator / denominator)


def normalized_error_log10(
    actual: torch.Tensor, reference: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> float:
    """Return log10(||actual-reference|| / (||left|| ||right||)) without scale overflow."""
    log_difference = _log_l2_difference(actual, reference)
    if log_difference == -math.inf:
        return -math.inf
    log_left = _log_l2(left)
    log_right = _log_l2(right)
    if log_left == -math.inf or log_right == -math.inf:
        return math.inf
    return (log_difference - log_left - log_right) / _LN10


def normalized_error(
    actual: torch.Tensor, reference: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> float:
    """Scale-safe normalized error; use the log10 variant when the ratio is subnormal."""
    value = normalized_error_log10(actual, reference, left, right)
    if value == -math.inf:
        return 0.0
    if value == math.inf:
        return math.inf
    return 10.0**value


def inspect_quantization_domain(value: torch.Tensor, terms: int) -> dict[str, Any]:
    """Check the finite, no-overflow, relative-error precondition of the BF16 quantizer."""
    if isinstance(terms, bool) or not isinstance(terms, int) or terms < 1:
        raise ValueError("terms must be a positive integer")
    if not isinstance(value, torch.Tensor):
        raise TypeError("value must be a tensor")
    if value.dtype != torch.float64:
        return {"ok": False, "reason": "dtype", "bad_count": value.numel()}
    if not bool(torch.isfinite(value).all()):
        return {
            "ok": False,
            "reason": "nonfinite",
            "bad_count": int((~torch.isfinite(value)).sum()),
        }
    quantized = _quantize_bf16(value, terms)
    if not bool(torch.isfinite(quantized).all()):
        return {
            "ok": False,
            "reason": "bf16_overflow",
            "bad_count": int((~torch.isfinite(quantized)).sum()),
        }
    error = (quantized - value).abs()
    limit = (BF16_EPS**terms) * value.abs()
    bad = error > limit
    bad_count = int(bad.sum())
    result: dict[str, Any] = {
        "ok": bad_count == 0,
        "reason": "ok" if bad_count == 0 else "underflow_or_relative_bound_violation",
        "bad_count": bad_count,
    }
    positive = bad & (error > 0.0) & (limit > 0.0)
    if bool(positive.any()):
        ratios = torch.log10(error[positive]) - torch.log10(limit[positive])
        result["max_error_over_bound_log10"] = float(ratios.max())
    else:
        result["max_error_over_bound_log10"] = None
    return result


def require_quantization_domain(value: torch.Tensor, terms: int, name: str) -> None:
    report = inspect_quantization_domain(value, terms)
    if not report["ok"]:
        raise ValueError(
            f"{name} is outside the BF16 quantization domain: {report['reason']} "
            f"({report['bad_count']} elements)"
        )


class _CheckedBothOperandQuantizedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x, accumulation, terms, quantize_left, quantize_state):  # type: ignore[override]
        if accumulation not in ("fp64", "fp32"):
            raise ValueError("accumulation must be 'fp64' or 'fp32'")
        if isinstance(terms, bool) or not isinstance(terms, int) or terms < 1:
            raise ValueError("terms must be a positive integer")
        if a.dtype != torch.float64 or x.dtype != torch.float64:
            raise ValueError("the checked BF16 VJP reference requires FP64 operands")
        if a.ndim != 2 or x.ndim != 2 or a.shape[1] != x.shape[0]:
            raise ValueError("expected compatible 2-D matrix operands")
        if quantize_state:
            require_quantization_domain(a, terms, "a")
        if quantize_left:
            require_quantization_domain(x, terms, "x")
        ctx.save_for_backward(a, x)
        ctx.accumulation = accumulation
        ctx.terms = terms
        ctx.quantize_left = quantize_left
        ctx.quantize_state = quantize_state
        out = torch.mm(a, x)
        if not bool(torch.isfinite(out).all()):
            raise RuntimeError("the exact FP64 forward product is non-finite")
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        a, x = ctx.saved_tensors
        if ctx.quantize_left or ctx.quantize_state:
            require_quantization_domain(g, ctx.terms, "gradient probe")
        qa = _quantize_bf16(a, ctx.terms) if ctx.quantize_state else a
        qg_state = _quantize_bf16(g, ctx.terms) if ctx.quantize_state else g
        qg_left = _quantize_bf16(g, ctx.terms) if ctx.quantize_left else g
        dx = da = None
        if ctx.needs_input_grad[1]:
            dx = _product(qa.t().contiguous(), qg_state, ctx.accumulation)
        if ctx.needs_input_grad[0]:
            qx = _quantize_bf16(x, ctx.terms) if ctx.quantize_left else x
            da = _product(qg_left, qx.t().contiguous(), ctx.accumulation)
        for name, gradient in (("da", da), ("dx", dx)):
            if gradient is not None and not bool(torch.isfinite(gradient).all()):
                raise RuntimeError(f"the {ctx.accumulation} BF16 VJP produced non-finite {name}")
        return da, dx, None, None, None, None


def checked_bf16_quantized_mm_both(
    a: torch.Tensor,
    x: torch.Tensor,
    accumulation: str = "fp64",
    terms: int = 2,
    quantize_left: bool = True,
    quantize_state: bool = True,
) -> torch.Tensor:
    """Legacy both-operand BF16 VJP with explicit domain and finiteness checks."""
    return _CheckedBothOperandQuantizedMM.apply(
        a, x, accumulation, terms, quantize_left, quantize_state
    )


def _json_number(value: float) -> float | str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0.0 else "-Infinity"
    return value


def _metric_cases() -> list[dict[str, Any]]:
    zero = torch.zeros(1, dtype=torch.float64)
    tiny = torch.tensor([1.0e-300], dtype=torch.float64)
    huge = torch.tensor([1.0e300], dtype=torch.float64)
    small_operand = torch.tensor([1.0e-200], dtype=torch.float64)
    large_operand = torch.tensor([1.0e200], dtype=torch.float64)
    one = torch.ones(1, dtype=torch.float64)
    rows = []
    for name, actual, reference, left, right in (
        ("tiny_relative_hypothesis", zero, tiny, one, one),
        ("huge_relative_control", zero, huge, one, one),
        ("tiny_normalized_scale", zero, small_operand, small_operand, small_operand),
        ("huge_normalized_scale", zero, one, large_operand, large_operand),
    ):
        old_relative = _LEGACY._relative_l2(actual, reference)
        old_normalized = _LEGACY._normalized_error(actual, reference, left, right)
        rows.append(
            {
                "name": name,
                "old_relative_l2": _json_number(old_relative),
                "stable_relative_l2": _json_number(relative_l2(actual, reference)),
                "old_normalized_error": _json_number(old_normalized),
                "stable_normalized_error": _json_number(normalized_error(actual, reference, left, right)),
                "stable_normalized_error_log10": _json_number(
                    normalized_error_log10(actual, reference, left, right)
                ),
            }
        )
    return rows


def _domain_cases() -> list[dict[str, Any]]:
    specifications = (
        ("a_overflow", "a", 1.0e300, "fp64", ValueError),
        ("x_overflow", "x", 1.0e300, "fp64", ValueError),
        ("a_inf", "a", math.inf, "fp64", ValueError),
        ("x_nan", "x", math.nan, "fp64", ValueError),
        ("a_underflow", "a", 1.0e-300, "fp64", ValueError),
        ("x_underflow", "x", 1.0e-300, "fp64", ValueError),
        ("a_subnormal_bound", "a", 1.0e-40, "fp64", ValueError),
        ("x_subnormal_bound", "x", 1.0e-40, "fp64", ValueError),
        ("g_overflow", "g", 1.0e300, "fp64", ValueError),
        ("g_underflow", "g", 1.0e-300, "fp64", ValueError),
        ("fp32_accumulation_overflow", "product", 3.0e38, "fp32", RuntimeError),
        ("fp32_accumulation_overflow_large", "product", 2.0e38, "fp32", RuntimeError),
    )
    rows = []
    for name, target, value, accumulation, expected in specifications:
        a = torch.ones((2, 3), dtype=torch.float64, requires_grad=True)
        x = torch.ones((3, 2), dtype=torch.float64, requires_grad=True)
        g = torch.ones((2, 2), dtype=torch.float64)
        if target == "product":
            a.data.fill_(value)
            x.data.fill_(value)
        elif target in ("a", "x"):
            (a if target == "a" else x).data.fill_(value)
        elif target == "g":
            g.fill_(value)
        raised: str | None = None
        try:
            y = checked_bf16_quantized_mm_both(a, x, accumulation=accumulation, terms=2)
            if target == "g":
                torch.autograd.grad(y, (a, x), g)
            elif target == "product":
                torch.autograd.grad(y.sum(), (a, x))
        except Exception as exc:  # the CLI records the concrete public failure mode
            raised = type(exc).__name__
        rows.append(
            {
                "name": name,
                "target": target,
                "value": _json_number(value),
                "accumulation": accumulation,
                "expected_exception": expected.__name__,
                "observed_exception": raised,
                "pass": raised == expected.__name__,
            }
        )
    return rows


def _control_cases() -> list[dict[str, Any]]:
    specifications = (
        ((4, 19, 64), 1, "fp64"),
        ((19, 29, 216), 2, "fp64"),
        ((19, 4, 256), 2, "fp32"),
        ((3, 5, 7), 3, "fp64"),
        ((1, 1, 1), 1, "fp32"),
        ((19, 19, 216), 3, "fp32"),
    )
    rows = []
    for index, (shape, terms, accumulation) in enumerate(specifications):
        generator = torch.Generator().manual_seed(2240 + index)
        rows_count, inner, cols = shape
        a0 = torch.randn((rows_count, inner), generator=generator, dtype=torch.float64)
        x0 = torch.randn((inner, cols), generator=generator, dtype=torch.float64)
        g = torch.randn((rows_count, cols), generator=generator, dtype=torch.float64)
        gradients = []
        outputs = []
        for checked in (False, True):
            a = a0.clone().requires_grad_()
            x = x0.clone().requires_grad_()
            fn = checked_bf16_quantized_mm_both if checked else _LEGACY.bf16_quantized_mm_both
            y = fn(a, x, accumulation=accumulation, terms=terms)
            da, dx = torch.autograd.grad(y, (a, x), g)
            outputs.append(y.detach())
            gradients.append((da.detach(), dx.detach()))
        old_da, old_dx = gradients[0]
        new_da, new_dx = gradients[1]
        old_da_norm = _LEGACY._normalized_error(old_da, old_da, g, x0)
        new_da_norm = normalized_error(new_da, old_da, g, x0)
        old_dx_norm = _LEGACY._normalized_error(old_dx, old_dx, a0, g)
        new_dx_norm = normalized_error(new_dx, old_dx, a0, g)
        rows.append(
            {
                "name": f"control_{index + 1}",
                "shape": list(shape),
                "terms": terms,
                "accumulation": accumulation,
                "forward_bitwise_equal": bool(torch.equal(outputs[0], outputs[1])),
                "da_bitwise_equal": bool(torch.equal(old_da, new_da)),
                "dx_bitwise_equal": bool(torch.equal(old_dx, new_dx)),
                "da_normalized_metric_abs_delta": abs(old_da_norm - new_da_norm),
                "dx_normalized_metric_abs_delta": abs(old_dx_norm - new_dx_norm),
                "pass": bool(
                    torch.equal(outputs[0], outputs[1])
                    and torch.equal(old_da, new_da)
                    and torch.equal(old_dx, new_dx)
                    and abs(old_da_norm - new_da_norm) <= 1.0e-15
                    and abs(old_dx_norm - new_dx_norm) <= 1.0e-15
                ),
            }
        )
    return rows


def _source_identity() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    paths = (
        Path(__file__).resolve(),
        root / "tools/theme_adapp_1229_1727_26_bf16_vjp_both_operands.py",
    )
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def run_probe() -> dict[str, Any]:
    metrics = _metric_cases()
    domains = _domain_cases()
    controls = _control_cases()
    metric_by_name = {row["name"]: row for row in metrics}
    original_hypothesis = bool(
        metric_by_name["tiny_relative_hypothesis"]["old_relative_l2"] == 0.0
        and metric_by_name["tiny_relative_hypothesis"]["stable_relative_l2"] == 1.0
    )
    summary = {
        "original_tiny_relative_false_pass_reproduced": original_hypothesis,
        "normalized_scale_defects_reproduced": int(
            metric_by_name["tiny_normalized_scale"]["old_normalized_error"] == "Infinity"
            and metric_by_name["huge_normalized_scale"]["old_normalized_error"] == 0.0
        ),
        "domain_cases_rejected": sum(row["pass"] for row in domains),
        "domain_case_count": len(domains),
        "controls_bitwise_equal": sum(row["pass"] for row in controls),
        "control_count": len(controls),
    }
    summary["all_delivered_checks_pass"] = bool(
        summary["normalized_scale_defects_reproduced"] == 1
        and summary["domain_cases_rejected"] == summary["domain_case_count"]
        and summary["controls_bitwise_equal"] == summary["control_count"]
    )
    return {
        "schema": SCHEMA,
        "config": {
            "bf16_eps": BF16_EPS,
            "domain_terms": 2,
            "normal_control_count": 6,
            "invalid_case_count": 12,
        },
        "metric_cases": metrics,
        "domain_cases": domains,
        "controls": controls,
        "summary": summary,
        "source_sha256": _source_identity(),
    }


def verify_payload(payload: dict[str, Any]) -> None:
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    expected = run_probe()
    if payload != expected:
        raise ValueError("payload does not match a fresh deterministic probe")


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# Scale-safe BF16 VJP error contract",
        "",
        "## Scope",
        "",
        "This probe audits the both-operand BF16 VJP reference used by mixed-precision AD "
        "experiments. It does not make a hardware performance claim.",
        "",
        "## Metric findings",
        "",
        "| case | old relative L2 | stable relative L2 | old normalized | stable normalized | log10 stable normalized |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["metric_cases"]:
        lines.append(
            f"| {row['name']} | {row['old_relative_l2']} | {row['stable_relative_l2']} | "
            f"{row['old_normalized_error']} | {row['stable_normalized_error']} | "
            f"{row['stable_normalized_error_log10']} |"
        )
    lines.extend(
        [
            "",
            f"The preregistered hypothesis that the old relative-L2 metric reports zero for a "
            f"wrong `1e-300` gradient was **falsified**: both metrics report `1.0`. "
            f"The reproduced defect is instead in the normalized product scale: the old metric "
            f"reports infinity for a tiny operand scale and zero for a huge operand scale. "
            f"Normalized scale defects reproduced: `{summary['normalized_scale_defects_reproduced']}/1`.",
            "",
            "## Fail-closed domain gate",
            "",
            "| case | target | value | accumulation | expected | observed | pass |",
            "|---|---|---:|---|---|---|:---:|",
        ]
    )
    for row in payload["domain_cases"]:
        lines.append(
            f"| {row['name']} | {row['target']} | {row['value']} | {row['accumulation']} | "
            f"{row['expected_exception']} | {row['observed_exception']} | {row['pass']} |"
        )
    lines.extend(
        [
            "",
            f"Rejected invalid cases: `{summary['domain_cases_rejected']}/{summary['domain_case_count']}`.",
            "",
            "## Normal controls",
            "",
            "| case | shape | terms | accumulation | forward | da | dx | pass |",
            "|---|---|---:|---|---|---|---|:---:|",
        ]
    )
    for row in payload["controls"]:
        lines.append(
            f"| {row['name']} | {row['shape']} | {row['terms']} | {row['accumulation']} | "
            f"{row['forward_bitwise_equal']} | {row['da_bitwise_equal']} | {row['dx_bitwise_equal']} | {row['pass']} |"
        )
    lines.extend(
        [
            "",
            f"Bitwise-equal normal controls: `{summary['controls_bitwise_equal']}/{summary['control_count']}`.",
            "",
            "## Interpretation and limitations",
            "",
            "- The checked wrapper enforces the stated BF16 relative-error precondition elementwise; "
            "it intentionally rejects out-of-domain values instead of rescaling them.",
            "- FP32 accumulation has a separate finiteness check because BF16-representable operands "
            "can still overflow an FP32 product.",
            "- The stable normalized metric retains a log10 value when the ratio itself underflows.",
            "- Independent review is pending.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/theme_adapp_1229_2240_74_bf16_error_contract.py "
            "--output docs/theme_adapp_1229_2240_74/results.json "
            "--markdown docs/theme_adapp_1229_2240_74/REPORT.md",
            "PYTHONPATH=src:. python3 tools/theme_adapp_1229_2240_74_bf16_error_contract.py "
            "--check docs/theme_adapp_1229_2240_74/results.json",
            "PYTHONPATH=src:. pytest -q tests/test_theme_adapp_1229_2240_74_bf16_error_contract.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/theme_adapp_1229_2240_74/results.json"))
    parser.add_argument("--markdown", type=Path, default=Path("docs/theme_adapp_1229_2240_74/REPORT.md"))
    parser.add_argument("--check", type=Path, help="verify an existing evidence file against a fresh run")
    args = parser.parse_args()
    if args.check is not None:
        payload = json.loads(args.check.read_text(encoding="utf-8"))
        verify_payload(payload)
        print(json.dumps(payload["summary"], sort_keys=True))
        return 0
    payload = run_probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0 if payload["summary"]["all_delivered_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
