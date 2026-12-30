"""Regression tests for the scale-safe BF16 VJP error contract."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

_TOOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "theme_adapp_1229_2240_74_bf16_error_contract.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "theme_adapp_1229_2240_74_bf16_error_contract", _TOOL_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)


@pytest.fixture(scope="module")
def payload():
    return _TOOL.run_probe()


def test_schema_and_preregistered_counts(payload):
    assert payload["schema"] == _TOOL.SCHEMA
    assert payload["config"]["domain_terms"] == 2
    assert payload["summary"]["domain_case_count"] == 12
    assert payload["summary"]["control_count"] == 6


def test_original_tiny_relative_false_pass_hypothesis_is_falsified(payload):
    row = next(
        item for item in payload["metric_cases"] if item["name"] == "tiny_relative_hypothesis"
    )
    assert row["old_relative_l2"] == 1.0
    assert row["stable_relative_l2"] == 1.0
    assert payload["summary"]["original_tiny_relative_false_pass_reproduced"] is False


def test_huge_relative_control_is_stable(payload):
    row = next(item for item in payload["metric_cases"] if item["name"] == "huge_relative_control")
    assert row["old_relative_l2"] == 1.0
    assert row["stable_relative_l2"] == 1.0


def test_tiny_normalized_scale_false_failure_is_reproduced(payload):
    row = next(item for item in payload["metric_cases"] if item["name"] == "tiny_normalized_scale")
    assert row["old_normalized_error"] == "Infinity"
    assert row["stable_normalized_error_log10"] == 200.0


def test_huge_normalized_scale_false_zero_is_reproduced(payload):
    row = next(item for item in payload["metric_cases"] if item["name"] == "huge_normalized_scale")
    assert row["old_normalized_error"] == 0.0
    assert row["stable_normalized_error"] == 0.0
    assert row["stable_normalized_error_log10"] == -400.0


def test_all_invalid_domain_cases_fail_closed(payload):
    assert payload["summary"]["domain_cases_rejected"] == 12
    assert all(row["pass"] for row in payload["domain_cases"])
    assert all(
        row["observed_exception"] == row["expected_exception"] for row in payload["domain_cases"]
    )


def test_all_normal_controls_are_bitwise_identical(payload):
    assert payload["summary"]["controls_bitwise_equal"] == 6
    for row in payload["controls"]:
        assert row["forward_bitwise_equal"]
        assert row["da_bitwise_equal"]
        assert row["dx_bitwise_equal"]
        assert row["da_normalized_metric_abs_delta"] <= 1.0e-15
        assert row["dx_normalized_metric_abs_delta"] <= 1.0e-15


def test_delivered_checks_pass(payload):
    assert payload["summary"]["normalized_scale_defects_reproduced"] == 1
    assert payload["summary"]["all_delivered_checks_pass"] is True


@pytest.mark.parametrize("value", [1.0e300, 1.0e-300, 1.0e-40, math.inf, math.nan])
def test_checked_wrapper_rejects_invalid_left_operand(value):
    a = torch.full((2, 3), value, dtype=torch.float64, requires_grad=True)
    x = torch.ones((3, 2), dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError):
        _TOOL.checked_bf16_quantized_mm_both(a, x, terms=2)


@pytest.mark.parametrize("value", [1.0e300, 1.0e-300, 1.0e-40, math.inf, math.nan])
def test_checked_wrapper_rejects_invalid_gradient_probe(value):
    a = torch.ones((2, 3), dtype=torch.float64, requires_grad=True)
    x = torch.ones((3, 2), dtype=torch.float64, requires_grad=True)
    y = _TOOL.checked_bf16_quantized_mm_both(a, x, terms=2)
    g = torch.full((2, 2), value, dtype=torch.float64)
    with pytest.raises(ValueError):
        torch.autograd.grad(y, (a, x), g)


def test_checked_wrapper_rejects_fp32_accumulation_overflow():
    a = torch.full((2, 3), 3.0e38, dtype=torch.float64, requires_grad=True)
    x = torch.full((3, 2), 3.0e38, dtype=torch.float64, requires_grad=True)
    y = _TOOL.checked_bf16_quantized_mm_both(a, x, accumulation="fp32", terms=2)
    with pytest.raises(RuntimeError, match="non-finite"):
        torch.autograd.grad(y.sum(), (a, x))


def test_checked_wrapper_preserves_normal_gradients_bitwise():
    generator = torch.Generator().manual_seed(77)
    a0 = torch.randn((4, 19), generator=generator, dtype=torch.float64)
    x0 = torch.randn((19, 8), generator=generator, dtype=torch.float64)
    g = torch.randn((4, 8), generator=generator, dtype=torch.float64)
    results = []
    for fn in (_TOOL._LEGACY.bf16_quantized_mm_both, _TOOL.checked_bf16_quantized_mm_both):
        a = a0.clone().requires_grad_()
        x = x0.clone().requires_grad_()
        y = fn(a, x, terms=2)
        results.append((y.detach(), *torch.autograd.grad(y, (a, x), g)))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])
    assert torch.equal(results[0][2], results[1][2])


def test_relative_l2_zero_reference_semantics():
    zero = torch.zeros(3, dtype=torch.float64)
    one = torch.ones(3, dtype=torch.float64)
    assert _TOOL.relative_l2(zero, zero) == 0.0
    assert math.isinf(_TOOL.relative_l2(one, zero))


def test_metrics_reject_nonfinite_inputs():
    value = torch.tensor([math.nan], dtype=torch.float64)
    with pytest.raises(ValueError, match="non-finite"):
        _TOOL.relative_l2(value, value)
    with pytest.raises(ValueError, match="non-finite"):
        _TOOL.normalized_error(value, value, value, value)


@pytest.mark.parametrize("terms", [0, -1, True, 1.5])
def test_invalid_terms_are_rejected(terms):
    with pytest.raises(ValueError, match="terms"):
        _TOOL.inspect_quantization_domain(torch.ones(1, dtype=torch.float64), terms)


def test_verify_payload_accepts_fresh_evidence(payload):
    original = copy.deepcopy(payload)
    _TOOL.verify_payload(payload)
    assert payload == original


def test_verify_payload_rejects_summary_tamper(payload):
    tampered = copy.deepcopy(payload)
    tampered["summary"]["domain_cases_rejected"] = 11
    with pytest.raises(ValueError, match="fresh deterministic probe"):
        _TOOL.verify_payload(tampered)


def test_verify_payload_rejects_source_hash_tamper(payload):
    tampered = copy.deepcopy(payload)
    tampered["source_sha256"][next(iter(tampered["source_sha256"]))] = "0" * 64
    with pytest.raises(ValueError, match="fresh deterministic probe"):
        _TOOL.verify_payload(tampered)


def test_result_is_finite_json_and_source_bound(payload):
    encoded = json.dumps(payload, allow_nan=False)
    assert json.loads(encoded)["schema"] == _TOOL.SCHEMA
    assert all(len(value) == 64 for value in payload["source_sha256"].values())


def test_report_is_generated_from_evidence_and_stays_bounded(payload):
    markdown = _TOOL.render_markdown(payload)
    assert "falsified" in markdown
    assert "12/12" in markdown
    assert "6/6" in markdown
    assert "Independent review is pending" in markdown
    assert len(markdown.encode("utf-8")) < 5_000_000
