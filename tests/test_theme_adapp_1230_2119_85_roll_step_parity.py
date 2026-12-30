"""Regression tests for roll-stream/reference GEMM-step contract parity."""

from __future__ import annotations

import importlib.util
import inspect
import json
import warnings
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.theme_adapp_1230_0850_71_roll_step import differentiable_step_gemm_roll

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme_adapp_1230_2119_85_roll_step_parity.py"
SPEC = importlib.util.spec_from_file_location("roll_step_parity", TOOL)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)
DOCS = ROOT / "docs" / "theme_adapp_1230_2119_85"
BASELINE = json.loads((DOCS / "baseline.json").read_text(encoding="utf-8"))
RESULTS = json.loads((DOCS / "results.json").read_text(encoding="utf-8"))


def test_baseline_records_four_roll_false_accepts_and_missing_sgs_entry() -> None:
    summary = BASELINE["summary"]
    assert summary["pass"] is False
    assert summary["roll_invalid_weight_false_accepts"] == 4
    assert summary["valid_weight_bitwise_equal"] == 8
    assert summary["cumulant_sgs_bitwise_equal"] == 0
    assert summary["invalid_sgs_contract_equal"] == 0
    assert all(row["exception"] == "TypeError" for row in BASELINE["cumulant_sgs"])


def test_fixed_probe_summary_is_complete() -> None:
    summary = RESULTS["summary"]
    assert summary["checks"] == 6
    assert summary["passed"] == 6
    assert summary["pass"] is True
    assert summary["roll_invalid_weight_false_accepts"] == 0
    assert summary["valid_weight_bitwise_equal"] == 8
    assert summary["cumulant_sgs_bitwise_equal"] == 3
    assert summary["invalid_sgs_contract_equal"] == 16


def test_probe_source_hashes_match_current_tree() -> None:
    for relpath, digest in RESULTS["source_sha256"].items():
        assert digest == probe._sha256(ROOT / relpath)


def test_roll_signature_exposes_reference_sgs_coefficients() -> None:
    parameters = inspect.signature(differentiable_step_gemm_roll).parameters
    for name in ("C_s", "C_w", "C_v"):
        assert name in parameters
        assert parameters[name].default == 0.0


@pytest.mark.parametrize("name", sorted(probe._invalid_weights()))
def test_invalid_fluid_weight_contract_matches_reference(name: str) -> None:
    weight = probe._invalid_weights()[name]
    reference = probe._observe_invalid_weight(differentiable_step_gemm, weight)
    roll = probe._observe_invalid_weight(differentiable_step_gemm_roll, weight)
    assert reference["accepted"] is False
    assert roll == reference
    assert roll["exception"] in ("TypeError", "ValueError")
    assert roll["warning_count"] == 0


@pytest.mark.parametrize("name", sorted(probe._invalid_weights()))
def test_invalid_fluid_weight_is_rejected_before_band_planning(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_band_plan(_solid):
        raise AssertionError("band planning must not run for an invalid fluid weight")

    monkeypatch.setattr("tensorlbm.gemm_step.band_plan", forbidden_band_plan)
    with pytest.raises((TypeError, ValueError)):
        differentiable_step_gemm_roll(
            probe._state(), probe.TAU, weight=probe._invalid_weights()[name]
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scope", ["none", "band", "full", "noncontiguous"])
def test_valid_fluid_weight_forward_vjp_hvp_are_bitwise(
    dtype: torch.dtype, scope: str
) -> None:
    weight = probe._valid_weight(scope, dtype)
    reference = probe._forward_backward_hvp(
        differentiable_step_gemm, dtype=dtype, weight=weight
    )
    roll = probe._forward_backward_hvp(
        differentiable_step_gemm_roll, dtype=dtype, weight=weight
    )
    assert probe._compare(reference, roll)["bitwise_equal"] is True


@pytest.mark.parametrize("closure", probe.CLOSURES)
def test_cumulant_sgs_forward_vjp_hvp_are_bitwise(closure: tuple[str, float]) -> None:
    weight = probe._valid_weight("band", torch.float64)
    reference = probe._forward_backward_hvp(
        differentiable_step_gemm,
        dtype=torch.float64,
        weight=weight,
        closure=closure,
    )
    roll = probe._forward_backward_hvp(
        differentiable_step_gemm_roll,
        dtype=torch.float64,
        weight=weight,
        closure=closure,
    )
    assert probe._compare(reference, roll)["bitwise_equal"] is True


@pytest.mark.parametrize("closure", probe.CLOSURES)
def test_cumulant_sgs_float32_forward_vjp_hvp_are_bitwise(
    closure: tuple[str, float],
) -> None:
    weight = probe._valid_weight("band", torch.float32)
    reference = probe._forward_backward_hvp(
        differentiable_step_gemm,
        dtype=torch.float32,
        weight=weight,
        closure=closure,
    )
    roll = probe._forward_backward_hvp(
        differentiable_step_gemm_roll,
        dtype=torch.float32,
        weight=weight,
        closure=closure,
    )
    assert probe._compare(reference, roll)["bitwise_equal"] is True


@pytest.mark.parametrize("label,collision,kwargs", probe._invalid_sgs_cases())
def test_invalid_sgs_contract_matches_reference(
    label: str, collision: str, kwargs: dict
) -> None:
    del label
    reference = probe._observe_invalid_sgs(differentiable_step_gemm, collision, kwargs)
    roll = probe._observe_invalid_sgs(differentiable_step_gemm_roll, collision, kwargs)
    assert reference["accepted"] is False
    assert roll == reference
    assert roll["exception"] == "ValueError"


class _SoftWeight:
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight

    def fluid_weight(self, nz: int, ny: int, nx: int, *, dtype, device):
        del nz, ny, nx, dtype
        return self.weight.to(device=device)


def _observe_soft(step, soft: _SoftWeight) -> dict:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            step(probe._state(), probe.TAU, soft=soft)
        except Exception as exc:
            return {
                "accepted": False,
                "exception": type(exc).__name__,
                "message": str(exc),
                "warning_count": len(caught),
            }
    return {
        "accepted": True,
        "exception": None,
        "message": "accepted",
        "warning_count": len(caught),
    }


@pytest.mark.parametrize("name", sorted(probe._invalid_weights()))
def test_soft_geometry_invalid_fluid_weight_contract_matches_reference(name: str) -> None:
    soft = _SoftWeight(probe._invalid_weights()[name])
    reference = _observe_soft(differentiable_step_gemm, soft)
    roll = _observe_soft(differentiable_step_gemm_roll, soft)
    assert reference["accepted"] is False
    assert roll == reference


@pytest.mark.parametrize("value", [0.5, [0.5]])
def test_non_tensor_fluid_weight_is_a_controlled_type_error(value: object) -> None:
    with pytest.raises(TypeError, match="torch.Tensor"):
        differentiable_step_gemm_roll(probe._state(), probe.TAU, weight=value)
