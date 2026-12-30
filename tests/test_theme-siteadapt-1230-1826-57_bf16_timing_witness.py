"""Regression tests for BF16 GEMM timing output and input witnesses."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-siteadapt-1230-1826-57_bf16_timing_witness.py"
BENCHMARK_PATH = ROOT / "benchmarks" / "theme_siteadapt_1229_1646_02_bf16_fp64_gemm.py"
DOCS = ROOT / "docs" / "theme-siteadapt-1230-1826-57_bf16_timing_witness"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load(TOOL_PATH, "_theme_siteadapt_bf16_timing_witness")
bench = _load(BENCHMARK_PATH, "_theme_siteadapt_bf16_timing_benchmark")


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(20261230)
    return (
        torch.randn(3, 7, generator=generator, dtype=torch.float64),
        torch.randn(7, 5, generator=generator, dtype=torch.float64),
    )


def test_before_evidence_reproduces_three_false_accepts() -> None:
    report = json.loads((DOCS / "before.json").read_text(encoding="utf-8"))
    assert report["schema"] == tool.SCHEMA
    assert tool.evaluate(report, "vulnerable") is True
    assert report["gate"]["false_accepts"] == 3


def test_after_evidence_rejects_three_faults_before_report_write() -> None:
    report = json.loads((DOCS / "after.json").read_text(encoding="utf-8"))
    assert report["schema"] == tool.SCHEMA
    assert tool.evaluate(report, "fixed") is True
    assert report["gate"]["witness_rejections"] == 3
    assert report["gate"]["fault_reports_written"] == 0


def test_after_legal_control_has_three_samples_for_every_shape() -> None:
    report = json.loads((DOCS / "after.json").read_text(encoding="utf-8"))
    assert report["legal_control"]["report_passed"] is True
    assert report["legal_control"]["sample_counts"] == [3] * 12


@pytest.mark.parametrize("fault", tool.FAULTS)
def test_current_benchmark_rejects_each_injected_fault(fault: str) -> None:
    row = tool.run_case(BENCHMARK_PATH, fault, repeats=3)
    assert row["outcome"] == "rejected"
    assert row["report_written"] is False
    assert "witness" in row["message"].lower()


def test_fixed_gate_rejects_tampered_fault_outcome() -> None:
    report = json.loads((DOCS / "after.json").read_text(encoding="utf-8"))
    tampered = copy.deepcopy(report)
    tampered["fault_cases"][0]["outcome"] = "accepted"
    assert tool.evaluate(tampered, "fixed") is False


def test_fixed_gate_rejects_missing_legal_samples() -> None:
    report = json.loads((DOCS / "after.json").read_text(encoding="utf-8"))
    tampered = copy.deepcopy(report)
    tampered["legal_control"]["sample_counts"][0] = 2
    assert tool.evaluate(tampered, "fixed") is False


def test_timing_variants_are_distinct_and_leave_base_inputs_unchanged() -> None:
    A, X = _inputs()
    before_A = A.clone()
    before_X = X.clone()
    variants = bench._timing_variants(A, X, 4)
    assert len(variants) == 4
    assert len({(tuple(left.shape), tuple(right.shape), left[0, 0].item(), right[-1, -1].item()) for left, right in variants}) == 4
    assert bench._bitwise_equal(A, before_A)
    assert bench._bitwise_equal(X, before_X)


def test_legal_measure_returns_positive_finite_samples_without_input_mutation() -> None:
    A, X = _inputs()
    before_A = A.clone()
    before_X = X.clone()
    samples = bench._measure(A, X, k_chunk=3, repeats=3)
    assert len(samples) == 3
    assert all(math.isfinite(value) and value > 0.0 for value in samples)
    assert bench._bitwise_equal(A, before_A)
    assert bench._bitwise_equal(X, before_X)


def test_output_witness_rejects_zeroed_result() -> None:
    A, X = _inputs()
    reference = bench.op.fsum_reference(A.to(torch.bfloat16), X.to(torch.bfloat16))
    with pytest.raises(RuntimeError, match="output witness"):
        bench._check_timing_witness(
            torch.zeros_like(reference), reference, A, X, A.clone(), X.clone()
        )


def test_input_witness_rejects_operator_mutation() -> None:
    A, X = _inputs()
    before_A = A.clone()
    before_X = X.clone()
    reference = bench.op.fsum_reference(A.to(torch.bfloat16), X.to(torch.bfloat16))
    A.add_(0.25)
    with pytest.raises(RuntimeError, match="input witness"):
        bench._check_timing_witness(reference, reference, A, X, before_A, before_X)


def test_evidence_is_bound_to_the_modified_benchmark_source() -> None:
    before = json.loads((DOCS / "before.json").read_text(encoding="utf-8"))
    after = json.loads((DOCS / "after.json").read_text(encoding="utf-8"))
    assert before["benchmark_source_sha256"] != after["benchmark_source_sha256"]
    assert after["benchmark_source_sha256"] == tool._sha256(BENCHMARK_PATH)
    assert after["operator_source_sha256"] == tool._sha256(tool.OPERATOR_SOURCE)
