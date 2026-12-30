"""Regression tests for the differentiable GEMM fluid-weight tensor contract."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import tensorlbm.gemm_step as gemm_step
from tensorlbm.gemm_step import differentiable_step_gemm

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-adapp-1230-1842-68_fluid_weight_contract_probe.py"
SPEC = importlib.util.spec_from_file_location("fluid_weight_contract_probe", PROBE_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - defensive guard
    raise ImportError("cannot load the fluid-weight contract probe")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

BASELINE_PATH = ROOT / "docs" / "theme_adapp_1230_1842_68" / "pre_fix_results.json"
INVALID_NAMES = [case["name"] for case in probe._invalid_cases()]
VALID_NAMES = [case["name"] for case in probe._valid_cases()]


@pytest.fixture(scope="module")
def payload() -> dict:
    return probe.run_probe(BASELINE_PATH)


def test_schema_and_predeclared_case_grid(payload: dict) -> None:
    assert payload["schema"] == probe.SCHEMA
    assert payload["task_key"] == probe.TASK_KEY
    assert payload["config"]["invalid_cases"] == 14
    assert payload["config"]["valid_cases"] == 10
    assert [row["name"] for row in payload["invalid"]] == INVALID_NAMES
    assert [row["name"] for row in payload["valid"]] == VALID_NAMES


def test_pre_fix_evidence_reproduces_eight_silent_accepts() -> None:
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert baseline["summary"]["pass"] is False
    assert baseline["summary"]["silent_accept_count"] == 8
    assert baseline["summary"]["silent_accept_names"] == [
        "direct_complex64",
        "direct_complex128",
        "direct_bool",
        "direct_int64",
        "direct_wrong_z",
        "direct_wrong_y",
        "direct_wrong_x",
        "soft_wrong_z",
    ]


@pytest.mark.parametrize("name", INVALID_NAMES)
def test_invalid_fluid_weight_is_controlled_and_warning_free(payload: dict, name: str) -> None:
    row = next(item for item in payload["invalid"] if item["name"] == name)
    assert row["accepted"] is False
    assert row["controlled_rejection"] is True
    assert row["raised"] in ("TypeError", "ValueError")
    assert row["warning_count"] == 0
    if name in ("direct_list", "direct_python_float"):
        assert row["raised"] == "TypeError"
        assert "torch.Tensor" in row["message"]
    elif "sparse" in name:
        assert "dense strided" in row["message"]
    elif "wrong" in name:
        assert "shape" in row["message"]
    else:
        assert "real floating-point" in row["message"]


@pytest.mark.parametrize("name", VALID_NAMES)
def test_valid_fluid_weight_is_bitwise_unchanged(payload: dict, name: str) -> None:
    row = next(item for item in payload["valid"] if item["name"] == name)
    assert row["finite"] is True
    assert row["output_shape"] == [19, *probe.SHAPE]
    assert row["bitwise_equal_to_baseline"] is True
    assert row["output_sha256"] == row["baseline_output_sha256"]


def test_fp64_weight_gradient_matches_fd_and_pre_fix_baseline(payload: dict) -> None:
    gradient = payload["gradient"]
    assert gradient["gradient_finite"] is True
    assert gradient["fd_finite"] is True
    assert gradient["relative_l2_error"] <= probe.FD_LIMIT
    assert gradient["within_limit"] is True
    assert gradient["bitwise_equal_to_baseline"] is True
    assert gradient["gradient_sha256"] == gradient["baseline_gradient_sha256"]


def test_summary_gate_passes(payload: dict) -> None:
    assert payload["summary"]["silent_accept_count"] == 0
    assert payload["summary"]["controlled_rejection_count"] == 14
    assert payload["summary"]["valid_bitwise_equal_count"] == 10
    assert payload["summary"]["pre_fix_silent_accept_count"] == 8
    assert payload["summary"]["pass"] is True


@pytest.mark.parametrize("kind", ["direct_complex", "direct_wrong_shape", "soft_wrong_shape"])
def test_invalid_tensor_contract_is_rejected_before_band_planning(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    def forbidden_band_plan(_solid):
        raise AssertionError("band planning must not run for an invalid fluid weight")

    monkeypatch.setattr(gemm_step, "band_plan", forbidden_band_plan)
    if kind == "direct_complex":
        kwargs = {"weight": probe._full(0.5 + 0.5j, probe.torch.complex128)}
    elif kind == "direct_wrong_shape":
        kwargs = {"weight": probe.torch.ones((1, 3, 4), dtype=probe.torch.float64)}
    else:
        kwargs = {"soft": probe._Soft(probe.torch.ones((1, 3, 4), dtype=probe.torch.float64))}
    with pytest.raises(ValueError):
        differentiable_step_gemm(probe._state(), tau=probe.TAU, **kwargs)
