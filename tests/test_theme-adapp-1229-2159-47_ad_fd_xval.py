from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

MODULE_NAME = "theme_adapp_1229_2159_47_ad_fd_xval"
MODULE_PATH = Path(__file__).parents[1] / "tools" / "theme-adapp-1229-2159-47_ad_fd_xval.py"


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module.__dict__


@pytest.fixture(scope="module")
def result(harness):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return harness["run_suite"]()
    finally:
        torch.set_num_threads(previous)


def test_real_cases_satisfy_fp64_and_fp32_pair_gates(result):
    summary = result["summary"]
    assert summary["cases"] == 6
    assert summary["fp64_pass"] == 6
    assert summary["fp32_fd_pass"] == 6
    assert summary["fp32_pair_pass"] == 6
    assert summary["pass"] is True
    assert summary["exit_code"] == 0


def test_predeclared_ad32_ad64_hypothesis_is_reported_as_falsified(result):
    summary = result["summary"]
    assert 0 <= summary["predeclared_fp32_adjoint_vs_fp64_pass"] < 6
    assert summary["predeclared_acceptance_pass"] is False


def test_naive_fp32_failures_are_counted_and_explained(result):
    summary = result["summary"]
    rows = result["rows"]
    assert summary["naive_fp32_fail"] == sum(bool(row["gates"]["naive_fp32_fail"]) for row in rows)
    assert summary["naive_fp32_fail"] == 6
    assert summary["roundoff_expected"] == summary["naive_fp32_fail"]


def test_every_row_contains_four_finite_methods(result):
    for row in result["rows"]:
        assert set(row["methods"]) == {"fd64", "fd32", "adjoint64", "adjoint32"}
        for method in row["methods"].values():
            assert math.isfinite(float(method["gradient"]))
        assert abs(float(row["methods"]["adjoint64"]["gradient"])) > 1.0e-12


def test_unknown_method_is_rejected(harness):
    def objective(value):
        return value.square()

    with pytest.raises(ValueError, match="unknown method"):
        harness["evaluate"](objective, 0.2, "fd16", 1.0e-3)


def test_nonfinite_adjoint_gradient_is_rejected(harness):
    class NonFiniteGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.clone()

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output * float("inf")

    with pytest.raises(ValueError, match="non-finite gradient"):
        harness["evaluate"](NonFiniteGradient.apply, 0.2, "adjoint64", 1.0e-5)


def test_detached_zero_gradient_is_rejected(harness):
    def objective(value: torch.Tensor) -> torch.Tensor:
        del value
        return torch.ones((), dtype=torch.float64)

    with pytest.raises(ValueError, match="detached"):
        harness["evaluate"](objective, 0.2, "adjoint64", 1.0e-5)


def test_nonfinite_fd_loss_is_rejected(harness):
    def objective(value):
        return value * float("inf")

    with pytest.raises(ValueError, match="non-finite loss"):
        harness["evaluate"](objective, 0.2, "fd32", 2.0e-3)


def test_silent_dtype_promotion_is_rejected(harness):
    def objective(value: torch.Tensor) -> torch.Tensor:
        return value.to(torch.float64).square()

    with pytest.raises(ValueError, match="expected torch.float32"):
        harness["evaluate"](objective, 0.2, "adjoint32", 2.0e-3)


def test_fd_step_crossing_parameter_bound_is_rejected(harness):
    case = harness["Case"](
        name="bounded",
        parameter="tau",
        initial=0.500005,
        factory=lambda dtype: lambda value: value.square(),
        lower=0.5,
    )
    with pytest.raises(ValueError, match="lower parameter bound"):
        harness["run_case"](case)


def test_serialization_roundtrip_is_deterministic(harness, result):
    payload = harness["serialize"](result)
    assert payload.endswith("\n")
    assert harness["serialize"](json.loads(payload)) == payload


def test_check_accepts_fresh_evidence(harness, result, tmp_path):
    path = tmp_path / "results.json"
    path.write_text(harness["serialize"](result), encoding="utf-8")
    assert harness["main"](["--check", "--output", str(path)]) == 0


def test_check_rejects_mutated_summary(harness, result, tmp_path):
    payload = json.loads(harness["serialize"](result))
    payload["summary"]["naive_fp32_fail"] = 0
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert harness["main"](["--check", "--output", str(path)]) == 1


def test_check_rejects_threshold_mutation(harness, result, tmp_path):
    payload = json.loads(harness["serialize"](result))
    payload["thresholds"]["fp64_rel"] = 1.0
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert harness["validate_evidence"](payload) == ["thresholds mismatch"]


def test_relative_error_zero_contract(harness):
    relative_error = harness["relative_error"]
    assert relative_error(0.0, 0.0) == 0.0
    assert relative_error(1.0, 0.0) == math.inf
    assert relative_error(1.0, 2.0) == 0.5


def test_markdown_contains_key_numbers(harness, result):
    text = harness["render_markdown"](result)
    assert "Predeclared AD32/AD64 1e-3 gate (diagnostic): 1/6" in text
    assert "Naive FP32 1e-6 failures: 6/6" in text
    assert "Predeclared acceptance (includes AD32/AD64 hypothesis): FALSIFIED" in text
    assert f"{result['summary']['max_adjoint64_vs_fd64_rel']:.3e}" in text


def test_check_rejects_fp32_tolerance_mutation(harness, result):
    payload = json.loads(harness["serialize"](result))
    payload["rows"][0]["fp32_roundoff"]["fd_tolerance"] = 1.0
    errors = harness["validate_evidence"](payload)
    assert any("roundoff mismatch for fd_tolerance" in error for error in errors)


def test_check_rejects_method_step_mutation(harness, result):
    payload = json.loads(harness["serialize"](result))
    payload["rows"][0]["methods"]["fd32"]["step"] = 1.0e-2
    errors = harness["validate_evidence"](payload)
    assert any("FD step mismatch" in error for error in errors)


def test_check_rejects_duplicate_case_name(harness, result):
    payload = json.loads(harness["serialize"](result))
    payload["rows"][1]["case"] = payload["rows"][0]["case"]
    errors = harness["validate_evidence"](payload)
    assert any("case order/name mismatch" in error for error in errors)


def test_malformed_evidence_returns_errors_instead_of_crashing(harness, result):
    payload = json.loads(harness["serialize"](result))
    payload["rows"][0]["methods"] = {}
    errors = harness["validate_evidence"](payload)
    assert errors
    assert any("malformed row" in error for error in errors)


def test_non_object_evidence_is_rejected_without_crashing(harness):
    assert harness["validate_evidence"]([]) == ["evidence root must be a JSON object"]


def test_non_object_row_is_rejected_without_crashing(harness, result):
    payload = json.loads(harness["serialize"](result))
    payload["rows"][0] = []
    errors = harness["validate_evidence"](payload)
    assert any("row 0: must be a JSON object" in error for error in errors)
