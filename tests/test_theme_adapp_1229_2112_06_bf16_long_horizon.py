"""Regression gates for the long-horizon BF16 VJP error envelope."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_TOOL_PATH = (
    Path(__file__).resolve().parents[1] / "tools" / "theme_adapp_1229_2112_06_bf16_long_horizon.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "theme_adapp_1229_2112_06_bf16_long_horizon", _TOOL_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)


@pytest.fixture(scope="module")
def result():
    return _TOOL.run_probe()


def test_schema_seeds_and_checkpoints_are_exact(result):
    assert result["schema"] == _TOOL.SCHEMA
    assert result["contract"]["seeds"] == [8201, 8202, 8203]
    assert result["contract"]["checkpoints"] == [1, 10, 40, 80, 160, 320]
    assert result["contract"]["shape"] == [6, 6, 6]
    assert result["contract"]["tau"] == 0.9
    assert result["summary"]["case_count"] == 18


def test_predeclared_contract_reports_the_heldout_failure(result):
    assert not result["summary"]["all_pass"]
    failed = [(case["seed"], case["steps"]) for case in result["cases"] if not case["pass"]]
    assert failed == [(8202, 320)]


def test_forward_losses_are_bitwise_equal(result):
    assert all(case["loss_bitwise_equal"] for case in result["cases"])


def test_all_final_states_and_gradients_are_finite(result):
    for case in result["cases"]:
        for diagnostics in case["diagnostics"].values():
            assert diagnostics["final_finite"]
            assert diagnostics["all_gradients_finite"]


def test_mass_and_momentum_conservation_gates(result):
    for case in result["cases"]:
        for diagnostics in case["diagnostics"].values():
            assert diagnostics["mass_abs_drift"] < _TOOL.MASS_DRIFT_LIMIT
            assert diagnostics["momentum_abs_drift"] < _TOOL.MOMENTUM_DRIFT_LIMIT


def test_split_fp64_stays_inside_predeclared_empirical_envelope(result):
    for case in result["cases"]:
        assert case["relative_l2"]["split_bf16_fp64"] <= case["split_envelope"]


def test_split_fp32_also_stays_inside_predeclared_empirical_envelope(result):
    for case in result["cases"]:
        assert case["relative_l2"]["split_bf16_fp32"] <= case["split_envelope"]


def test_fp32_accumulation_gate_catches_the_predeclared_320_step_failure(result):
    assert result["summary"]["accumulation_first_limit_failure_step"] == 320
    assert result["summary"]["max_accumulation_delta_relative_l2"] > _TOOL.ACCUMULATION_DELTA_LIMIT
    failed = [case for case in result["cases"] if not case["pass"]]
    assert len(failed) == 1
    assert failed[0]["seed"] == 8202
    assert failed[0]["steps"] == 320
    assert failed[0]["split_fp32_vs_fp64_accumulation_relative_l2"] == pytest.approx(
        0.00065128298929384, rel=1.0e-12
    )


def test_triple_split_recovers_long_horizon_gradient(result):
    for case in result["cases"]:
        assert case["relative_l2"]["triple_bf16_fp64"] <= _TOOL.TRIPLE_RELATIVE_LIMIT


def test_single_bf16_negative_control_fails_by_step_40(result):
    at_40 = [case for case in result["cases"] if case["steps"] == 40]
    assert len(at_40) == 3
    assert all(
        case["relative_l2"]["single_bf16_fp64"] > _TOOL.SINGLE_CONTROL_LIMIT for case in at_40
    )
    assert result["summary"]["single_bf16_first_control_failure_step"] == 40


def test_no_split_or_triple_failure_is_observed_through_320(result):
    assert result["summary"]["split_bf16_first_envelope_failure_step"] is None
    assert result["summary"]["triple_bf16_first_limit_failure_step"] is None


def test_absolute_errors_are_recorded_alongside_relative_errors(result):
    for case in result["cases"]:
        assert set(case["absolute_l2"]) == {
            "single_bf16_fp64",
            "split_bf16_fp64",
            "split_bf16_fp32",
            "triple_bf16_fp64",
        }
        assert all(value >= 0.0 for value in case["absolute_l2"].values())


def test_result_is_finite_json_and_source_bound(result):
    text = json.dumps(result, allow_nan=False)
    assert json.loads(text)["schema"] == _TOOL.SCHEMA
    hashes = result["source_sha256"]
    assert "src/tensorlbm/gemm_step.py" in hashes
    assert "src/tensorlbm/mixed_ad.py" in hashes
    assert all(len(value) == 64 for value in hashes.values())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": (2, 6, 6)},
        {"shape": (6, 6)},
        {"seeds": ()},
        {"seeds": (1, 1)},
        {"checkpoints": ()},
        {"checkpoints": (10, 1)},
        {"checkpoints": (1, 1)},
        {"tau": 0.5},
        {"tau": float("nan")},
    ],
)
def test_invalid_probe_contract_is_rejected(kwargs):
    with pytest.raises(ValueError):
        _TOOL.run_probe(**kwargs)


def test_split_envelope_rejects_invalid_steps():
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            _TOOL.split_envelope(value)
