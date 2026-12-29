"""Regression tests for the differentiable GEMM fluid-weight contract."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tensorlbm.gemm_step as gemm_step
from tensorlbm.gemm_step import differentiable_step_gemm
from tools.theme_adapp_1229_2015_66_fluid_weight_contract import (
    FD_LIMIT,
    INVALID_VALUES,
    SHAPE,
    TAU,
    VALID_VALUES,
    _legacy_weight_validation,
    _state,
    _weight,
    render_markdown,
    run_probe,
    verify_payload,
)

EVIDENCE = ROOT / "docs/evidence/theme_adapp_1229_2015_66/results.json"
PRE_FIX_EVIDENCE = ROOT / "docs/evidence/theme_adapp_1229_2015_66/pre_fix_results.json"


@pytest.fixture(scope="module")
def payload() -> dict:
    return run_probe()


@pytest.mark.parametrize("token", INVALID_VALUES)
@pytest.mark.parametrize("placement", ["full", "single"])
def test_invalid_fluid_weight_is_rejected(token: str, placement: str) -> None:
    message = "finite" if token in ("nan", "+inf", "-inf") else r"\[0, 1\]"
    with pytest.raises(ValueError, match=message):
        differentiable_step_gemm(_state(), tau=TAU, weight=_weight(token, placement))


def test_legacy_emulation_reproduces_all_pre_fix_acceptances(payload: dict) -> None:
    assert payload["summary"]["current_rejected"] == 10
    assert payload["summary"]["legacy_emulated_accepted"] == 10
    assert all(row["current"]["raised"] is not None for row in payload["invalid"])
    assert all(row["legacy_emulated"]["raised"] is None for row in payload["invalid"])


@pytest.mark.parametrize("value", VALID_VALUES)
def test_valid_fluid_weight_forward_is_bitwise_unchanged(value: float) -> None:
    weight = torch.full(SHAPE, value, dtype=torch.float64)
    current = differentiable_step_gemm(_state(), tau=TAU, weight=weight)
    with _legacy_weight_validation():
        legacy = differentiable_step_gemm(_state(), tau=TAU, weight=weight)
    assert torch.equal(current, legacy)
    assert bool(torch.isfinite(current).all())


@pytest.mark.parametrize("index", range(3))
def test_valid_fluid_weight_gradient_matches_centered_difference(payload: dict, index: int) -> None:
    row = payload["gradients"][index]
    assert row["gradient_finite"] is True
    assert row["gradient_bitwise_equal"] is True
    assert row["relative_error"] <= FD_LIMIT
    assert row["pass"] is True


@pytest.mark.parametrize("value", [-1.0e-4, 1.0 + 1.0e-4])
def test_tiny_boundary_perturbations_remain_accepted(value: float) -> None:
    weight = torch.full(SHAPE, value, dtype=torch.float64)
    out = differentiable_step_gemm(_state(), tau=TAU, weight=weight)
    assert bool(torch.isfinite(out).all())


@pytest.mark.parametrize("value", [-2.0e-3, 1.0 + 2.0e-3])
def test_materially_out_of_range_weight_is_rejected(value: float) -> None:
    weight = torch.full(SHAPE, value, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        differentiable_step_gemm(_state(), tau=TAU, weight=weight)


def test_soft_geometry_output_is_validated() -> None:
    class InvalidSoftGeometry:
        def fluid_weight(self, nz, ny, nx, dtype, device):
            return torch.full((nz, ny, nx), float("nan"), dtype=dtype, device=device)

    with pytest.raises(ValueError, match="finite"):
        differentiable_step_gemm(_state(), tau=TAU, soft=InvalidSoftGeometry())


def test_validation_does_not_mutate_weight_or_create_gradient() -> None:
    weight = torch.full(SHAPE, 0.5, dtype=torch.float64, requires_grad=True)
    before = weight.detach().clone()
    differentiable_step_gemm(_state(), tau=TAU, weight=weight)
    assert torch.equal(weight.detach(), before)
    assert weight.grad is None


def test_invalid_weight_is_rejected_before_band_planning(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden_band_plan(_solid: torch.Tensor):
        raise AssertionError("band planning must not run for an invalid fluid weight")

    monkeypatch.setattr(gemm_step, "band_plan", forbidden_band_plan)
    with pytest.raises(ValueError, match="finite"):
        differentiable_step_gemm(_state(), tau=TAU, weight=_weight("nan", "single"))


def test_archived_fixed_evidence_passes_verifier() -> None:
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert verify_payload(payload) == []
    assert payload["summary"]["pass"] is True


def test_pre_fix_capture_is_failure_closed_evidence() -> None:
    payload = json.loads(PRE_FIX_EVIDENCE.read_text(encoding="utf-8"))
    assert payload["summary"]["current_rejected"] == 0
    assert payload["summary"]["legacy_emulated_accepted"] == 10
    assert payload["summary"]["pass"] is False
    assert all(row["current"]["raised"] is None for row in payload["invalid"])


def test_pre_fix_capture_matches_post_fix_legacy_emulation(payload: dict) -> None:
    pre_fix = json.loads(PRE_FIX_EVIDENCE.read_text(encoding="utf-8"))
    assert [row["name"] for row in pre_fix["invalid"]] == [row["name"] for row in payload["invalid"]]
    for before, after in zip(pre_fix["valid"], payload["valid"], strict=True):
        assert before["name"] == after["name"]
        assert before["current_sha256"] == after["legacy_emulated_sha256"]
        assert before["current_sum"] == after["current_sum"]


def test_verifier_rejects_tampered_current_acceptance(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["invalid"][0]["current"]["raised"] = None
    assert any("accepted an invalid" in problem for problem in verify_payload(tampered))


def test_verifier_rejects_tampered_gradient_metric(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["gradients"][0]["relative_error"] = 1.0
    assert any("finite-difference gate failed" in problem for problem in verify_payload(tampered))


def test_verifier_rejects_tampered_summary(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["summary"]["current_rejected"] = 9
    assert any("summary current_rejected" in problem for problem in verify_payload(tampered))


def test_markdown_is_generated_from_evidence(payload: dict) -> None:
    markdown = render_markdown(payload)
    assert "Current rejected: 10/10" in markdown
    assert "legacy emulation accepted: 10/10" in markdown
    assert "Maximum gradient relative error:" in markdown
    assert "no field map is applicable" in markdown
