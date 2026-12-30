"""Contract tests for the public SUBOFF AD geometry epsilon validation fix."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import tensorlbm.suboff_ad as suboff_ad
from tensorlbm.diff_voxelize import DiffParams
from tensorlbm.suboff_ad import SuboffAdGeometry, suboff_fluid_weight
from tensorlbm.suboff_fast_cpu import SuboffGrid
from tools.theme_adapp_1230_2130_94_epsilon_contract_probe import (
    INVALID_CASES,
    _compare_controls,
    _gradient_case,
    _valid_controls,
    run_probe,
)


@pytest.mark.parametrize(
    "name,factory", INVALID_CASES, ids=[name for name, _ in INVALID_CASES]
)
def test_geometry_rejects_invalid_epsilon_at_construction(
    name: str, factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_sdf(*args, **kwargs):
        raise AssertionError("invalid epsilon must be rejected before SDF evaluation")

    monkeypatch.setattr(suboff_ad, "suboff_component_sdfs", forbidden_sdf)
    with pytest.raises(ValueError, match="epsilon"):
        SuboffAdGeometry(
            SuboffGrid.big(4.0),
            {},
            epsilon=factory(),
            device="cpu",
            dtype=torch.float64,
            weight_dtype=None,
        )


@pytest.mark.parametrize(
    "name,factory", INVALID_CASES, ids=[name for name, _ in INVALID_CASES]
)
def test_function_rejects_invalid_epsilon_before_sdf(
    name: str, factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_sdf(*args, **kwargs):
        raise AssertionError("invalid epsilon must be rejected before SDF evaluation")

    monkeypatch.setattr(suboff_ad, "suboff_component_sdfs", forbidden_sdf)
    params = DiffParams.from_values({}, requires_grad=True, dtype=torch.float64)
    with pytest.raises(ValueError, match="epsilon"):
        suboff_fluid_weight(
            SuboffGrid.big(4.0), params, factory(), device="cpu", dtype=torch.float64
        )


def test_invalid_inventory_is_unique_and_covers_scalar_and_tensor_contracts() -> None:
    names = [name for name, _ in INVALID_CASES]
    assert len(names) == len(set(names)) == 16
    assert {"zero", "negative", "nan", "positive_infinity", "negative_infinity"} <= set(names)
    assert {"boolean_true", "string", "none", "complex"} <= set(names)
    assert {"tensor_zero", "tensor_vector", "tensor_boolean", "tensor_complex"} <= set(names)


def test_valid_controls_are_bitwise_identical_to_pre_repair_baseline() -> None:
    baseline_path = (
        Path(__file__).resolve().parents[1]
        / "docs/theme_adapp_1230_2130_94/epsilon_contract_before.json"
    )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    comparison = _compare_controls(_valid_controls(), baseline)
    assert comparison["total"] == 10
    assert comparison["bitwise_equal"] == 10
    assert comparison["sha256_equal"] == 10
    assert comparison["passed"] is True


@pytest.mark.parametrize("entrypoint", ["geometry", "function"])
def test_valid_tensor_epsilon_gradient_matches_central_difference(entrypoint: str) -> None:
    result = _gradient_case(entrypoint)
    assert result["grad_ad"] != 0.0
    assert result["relative_error"] <= 1e-6
    assert result["passed"] is True


def test_full_probe_rejects_all_invalid_cases_and_preserves_valid_controls() -> None:
    baseline_path = (
        Path(__file__).resolve().parents[1]
        / "docs/theme_adapp_1230_2130_94/epsilon_contract_before.json"
    )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    result = run_probe(baseline)
    assert result["invalid_summary"]["geometry"] == {
        "total": 16,
        "accepted": 0,
        "accepted_names": [],
        "value_error_rejected": 16,
        "other_error_rejected": 0,
    }
    assert result["invalid_summary"]["function"] == {
        "total": 16,
        "accepted": 0,
        "accepted_names": [],
        "value_error_rejected": 16,
        "other_error_rejected": 0,
    }
    assert result["baseline_comparison"]["passed"] is True
    assert result["contract"] == {
        "all_invalid_rejected_with_value_error": True,
        "all_tensor_gradients_passed": True,
        "valid_controls_match_baseline": True,
        "passed": True,
    }
