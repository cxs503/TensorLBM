"""Regression tests for full-step MRT/cumulant AD equivalence."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

TOOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "theme-adapp-1230-0609-81_full_step_ad_equivalence.py"
)
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_0609_81_tool", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
EXPERIMENT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = EXPERIMENT
SPEC.loader.exec_module(EXPERIMENT)


@pytest.fixture(scope="module")
def payload() -> dict:
    return EXPERIMENT.run_experiment()


def _result(payload: dict, collision: str, case_name: str) -> dict:
    return next(
        result
        for result in payload["results"]
        if result["collision"] == collision and result["case"] == case_name
    )


def _gradient(result: dict, name: str) -> dict:
    return next(record for record in result["gradients"] if record["name"] == name)


@pytest.mark.parametrize("collision", EXPERIMENT.COLLISIONS)
@pytest.mark.parametrize("case_name", EXPERIMENT.CASES)
def test_full_step_gradient_equivalence(payload: dict, collision: str, case_name: str) -> None:
    result = _result(payload, collision, case_name)
    assert result["loss"]["relative_error"] <= EXPERIMENT.LOSS_RTOL
    assert result["max_gradient_relative_error"] <= EXPERIMENT.GRAD_RTOL
    assert _gradient(result, "f0")["relative_error"] <= EXPERIMENT.GRAD_RTOL
    assert _gradient(result, "tau")["relative_error"] <= EXPERIMENT.GRAD_RTOL
    if case_name != "periodic":
        assert _gradient(result, "radius")["relative_error"] <= EXPERIMENT.GRAD_RTOL
    for name in result["gradients"]:
        if name["name"] == "omega_odd":
            assert name["status"] == "unused_parameter"
            assert name["relative_error"] is None
        else:
            assert name["status"] == "compared"
            assert name["relative_error"] <= EXPERIMENT.GRAD_RTOL


@pytest.mark.parametrize("collision", EXPERIMENT.COLLISIONS)
@pytest.mark.parametrize("case_name", EXPERIMENT.CASES)
def test_tau_finite_difference_cross_check(payload: dict, collision: str, case_name: str) -> None:
    result = _result(payload, collision, case_name)
    finite_difference = result["tau_finite_difference"]
    assert finite_difference["eager_relative_error"] <= EXPERIMENT.FD_RTOL
    assert finite_difference["gemm_relative_error"] <= EXPERIMENT.FD_RTOL


@pytest.mark.parametrize("collision", EXPERIMENT.COLLISIONS)
@pytest.mark.parametrize("case_name", EXPERIMENT.CASES)
def test_tau_hvp_equivalence(payload: dict, collision: str, case_name: str) -> None:
    result = _result(payload, collision, case_name)
    assert result["tau_hvp"]["relative_error"] <= EXPERIMENT.HVP_RTOL


@pytest.mark.parametrize("case_name", EXPERIMENT.CASES)
def test_mrt_rates_have_nonzero_gradients(payload: dict, case_name: str) -> None:
    result = _result(payload, "mrt", case_name)
    for name in EXPERIMENT.MRT_RATES:
        gradient = _gradient(result, name)
        assert gradient["status"] == "compared"
        assert gradient["eager_max_abs"] > 0.0
        assert gradient["gemm_max_abs"] > 0.0


@pytest.mark.parametrize("case_name", EXPERIMENT.CASES)
def test_cumulant_active_rates_have_nonzero_gradients(payload: dict, case_name: str) -> None:
    result = _result(payload, "cumulant", case_name)
    for name in ("omega_b", "omega_even"):
        gradient = _gradient(result, name)
        assert gradient["status"] == "compared"
        assert gradient["eager_max_abs"] > 0.0
        assert gradient["gemm_max_abs"] > 0.0
    assert _gradient(result, "omega_odd")["status"] == "unused_parameter"


def test_cumulant_omega_odd_is_accepted_but_unused(payload: dict) -> None:
    finding = payload["findings"][0]
    assert finding["parameter"] == "cumulant.omega_odd"
    assert finding["output_bitwise_equal"] is True
    assert finding["gradient_is_none"] is True
    assert finding["evidence_grade"] == "WITHHELD"


def test_unknown_collision_rate_is_rejected() -> None:
    case = EXPERIMENT.make_case("periodic", "mrt")
    with pytest.raises(ValueError, match="unknown MRT collision_rates keys"):
        EXPERIMENT.differentiable_step_gemm(
            case.f0,
            case.tau,
            None,
            collision="mrt",
            collision_rates={"not_a_rate": 1.0},
        )


def test_experiment_schema_and_summary(payload: dict) -> None:
    assert payload["schema_version"] == 1
    assert payload["environment"]["dtype"] == "torch.float64"
    assert payload["environment"]["shape"] == list(EXPERIMENT.SHAPE)
    assert payload["environment"]["steps"] == EXPERIMENT.STEPS
    assert payload["summary"]["cases_total"] == 6
    assert payload["summary"]["cases_within_preregistered_tolerance"] == 6
    assert payload["summary"]["all_checks_within_preregistered_tolerance"] is True
    assert payload["summary"]["unused_parameter_count"] == 1
    assert payload["summary"]["max_gradient_relative_error"] <= EXPERIMENT.GRAD_RTOL
    assert payload["summary"]["max_finite_difference_relative_error"] <= EXPERIMENT.FD_RTOL


def test_micro_case_uses_positive_populations() -> None:
    case = EXPERIMENT.make_case("bounded", "mrt")
    assert case.f0.dtype == torch.float64
    assert bool((case.f0 > 0.0).all())
    assert case.f0.shape == EXPERIMENT.SHAPE
