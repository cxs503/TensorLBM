"""Tests for the distributed split-BF16 AD consistency probe."""

from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path

import pytest

_TOOL_PATH = (
    Path(__file__).resolve().parents[1] / "tools" / "theme_adapp_1229_1943_39_distributed_bf16.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "theme_adapp_1229_1943_39_distributed_bf16", _TOOL_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)


@pytest.fixture(scope="module")
def payload() -> dict:
    return _TOOL.run_probe()


def test_verifier_accepts_real_gloo_evidence(payload: dict) -> None:
    verdict = _TOOL.verify_payload(payload)
    assert verdict == {
        "pass": True,
        "world_sizes": [2, 3],
        "review_status": "pending_independent_review",
    }
    assert payload["verdict"]["pass"] is True


def test_plain_distributed_matches_single_process_fp64(payload: dict) -> None:
    for world_size in _TOOL.WORLD_SIZES:
        metrics = payload["comparisons"][str(world_size)]["plain_vs_reference"]
        assert metrics["finite"] is True
        assert metrics["max_scalar_relative_error"] <= _TOOL.PLAIN_TOL
        assert metrics["gradient_relative_l2"] <= _TOOL.PLAIN_TOL


def test_split_bf16_meets_predeclared_accuracy_gate(payload: dict) -> None:
    for world_size in _TOOL.WORLD_SIZES:
        metrics = payload["comparisons"][str(world_size)]["split_vs_reference"]
        assert metrics["finite"] is True
        assert metrics["max_scalar_relative_error"] <= _TOOL.PLAIN_TOL
        assert metrics["gradient_relative_l2"] <= _TOOL.BF16_TOL


def test_split_bf16_forward_is_bitwise_at_same_world_size(payload: dict) -> None:
    for world_size in _TOOL.WORLD_SIZES:
        comparison = payload["comparisons"][str(world_size)]
        assert comparison["split_vs_plain_forward_bitwise"] is True
        assert comparison["halo_calls"] == {
            "plain": 2 * _TOOL.STEPS + 2,
            "split_bf16": 2 * _TOOL.STEPS + 2,
        }
        assert comparison["split_backend_calls"]["matmul_calls"] > 0
        assert comparison["split_backend_calls"]["hook_calls"] > 0


def test_strict_roundoff_diagnostic_records_noncommuting_quantization(payload: dict) -> None:
    for world_size in _TOOL.WORLD_SIZES:
        comparison = payload["comparisons"][str(world_size)]
        delta = comparison["split_vs_single_split"]["gradient_relative_l2"]
        assert comparison["strict_distribution_delta_pass"] is False
        assert delta > _TOOL.STRICT_DISTRIBUTION_DELTA_TOL
        assert delta <= _TOOL.BF16_TOL


def test_negative_control_exceeds_limit(payload: dict) -> None:
    negative = payload["negative_control"]
    assert negative["rejected"] is True
    assert negative["relative_l2"] == pytest.approx(1.0e-2, rel=1.0e-12)
    assert negative["relative_l2"] > _TOOL.BF16_TOL
    assert len(negative["active_parameters"]) == 4
    assert len(negative["structurally_absent_parameters"]) == 3


def test_verifier_rejects_one_percent_gradient_tamper(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    grads = tampered["runs"]["2"]["split_bf16"]["grads"]
    grads["r_over_l"] *= 1.01
    with pytest.raises(ValueError, match="stored comparison does not match"):
        _TOOL.verify_payload(tampered)


def test_verifier_rejects_threshold_tamper(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["config"]["split_bf16_tolerance"] = 1.0
    with pytest.raises(ValueError, match="configuration or thresholds"):
        _TOOL.verify_payload(tampered)


def test_verifier_rejects_missing_world_size(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["runs"].pop("3")
    with pytest.raises(ValueError, match="world-size coverage"):
        _TOOL.verify_payload(tampered)


def test_verifier_rejects_nonfinite_record(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["runs"]["2"]["plain"]["loss"] = math.nan
    with pytest.raises(ValueError):
        _TOOL.verify_payload(tampered)


def test_verifier_rejects_overstated_verdict(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["verdict"]["pass"] = False
    with pytest.raises(ValueError, match="verdict mismatch"):
        _TOOL.verify_payload(tampered)


def test_markdown_is_generated_from_verified_evidence(payload: dict) -> None:
    markdown = _TOOL.render_markdown(payload)
    assert "Distributed split-BF16 AD consistency probe" in markdown
    assert "2.510e-06" in markdown
    assert "5.580e-06" in markdown
    assert "strict" in markdown.lower()
    assert "Independent review is pending" in markdown
    assert len(markdown.encode("utf-8")) < 5_000_000


def test_gradient_none_semantics_are_explicit() -> None:
    keys = tuple(_TOOL.DIFF_PARAM_NAMES)
    left = {key: None for key in keys}
    right = {key: None for key in keys}
    assert _TOOL._gradient_relative_l2(left, right) == 0.0
    right[keys[0]] = 1.0
    assert math.isinf(_TOOL._gradient_relative_l2(left, right))
