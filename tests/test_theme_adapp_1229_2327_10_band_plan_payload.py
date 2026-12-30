"""Regression tests for the numerical payload contract of precomputed band plans."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_step import band_plan, differentiable_step_gemm
from tools.theme_adapp_1229_2327_10_band_plan_payload import (
    DEFAULT_OUTPUT,
    FD_LIMIT,
    ROOT,
    TAU,
    _geometry,
    _state,
    collect,
    invalid_cases,
    render_markdown,
    summarize,
    verify_payload,
)

PRE_FIX_EVIDENCE = ROOT / "docs" / "theme-adapp-1229-2327-10" / "pre_fix_results.json"


@pytest.fixture(scope="module")
def payload() -> dict:
    result = collect()
    result["phase"] = "fixed"
    result["summary"] = summarize(result)
    return result


@pytest.mark.parametrize(
    "name,plan,fragment",
    invalid_cases(),
    ids=[case[0] for case in invalid_cases()],
)
def test_invalid_band_payload_fails_closed(name, plan, fragment) -> None:
    del name
    f, _ = _state()
    _, weight, _ = _geometry("mix")
    with pytest.raises(ValueError, match=re.escape(fragment)):
        differentiable_step_gemm(f, TAU, weight=weight, band=plan)


def test_pre_fix_evidence_reproduces_all_18_acceptances() -> None:
    evidence = json.loads(PRE_FIX_EVIDENCE.read_text(encoding="utf-8"))
    assert evidence["phase"] == "pre-fix"
    assert evidence["summary"]["invalid_total"] == 18
    assert evidence["summary"]["invalid_accepted"] == 18
    assert evidence["summary"]["invalid_contract_pass"] == 0
    assert evidence["summary"]["pass"] is False


def test_fixed_evidence_passes_verifier(payload: dict) -> None:
    assert verify_payload(payload) == []
    assert payload["summary"]["pass"] is True


def test_archived_fixed_evidence_passes_verifier() -> None:
    evidence = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    assert verify_payload(evidence) == []


def test_valid_mix_and_full_controls_are_bitwise(payload: dict) -> None:
    for case in payload["valid"].values():
        assert case["forward_bitwise"] is True
        assert case["objective_bitwise"] is True
        assert case["gradient_bitwise"] is True
        assert case["finite"] is True


def test_valid_controls_meet_finite_difference_gate(payload: dict) -> None:
    for case in payload["valid"].values():
        assert case["ad_fd_relative_error"] <= FD_LIMIT


def test_small_boundary_perturbations_remain_accepted() -> None:
    f, _ = _state()
    solid = torch.zeros((4, 4, 4), dtype=torch.float64)
    solid[1:3, 1:3, 1:3] = 0.4
    solid[1, 1, 1] = -1.0e-4
    weight = 1.0 - solid
    plan = band_plan(solid)
    out = differentiable_step_gemm(f, TAU, weight=weight, band=plan)
    assert bool(torch.isfinite(out).all())


def test_validation_does_not_mutate_plan_or_create_gradient() -> None:
    f, _ = _state()
    solid = torch.zeros((4, 4, 4), dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        solid[1:3, 1:3, 1:3] = 0.4
    weight = 1.0 - solid
    plan = band_plan(solid)
    before = tuple(value.detach().clone() for value in (plan.w_bb, plan.s_bb))
    differentiable_step_gemm(f, TAU, weight=weight, band=plan)
    assert torch.equal(plan.w_bb.detach(), before[0])
    assert torch.equal(plan.s_bb.detach(), before[1])
    assert solid.grad is None


def test_verifier_rejects_tampered_acceptance(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["invalid"][0]["accepted"] = True
    assert any("accepted an invalid payload" in problem for problem in verify_payload(tampered))


def test_verifier_rejects_tampered_summary(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["summary"]["invalid_contract_pass"] = 17
    assert any("summary does not match" in problem for problem in verify_payload(tampered))


def test_verifier_rejects_tampered_finite_difference_error(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["valid"]["mix"]["ad_fd_relative_error"] = 1.0
    assert any("finite-difference gate failed" in problem for problem in verify_payload(tampered))


def test_markdown_is_generated_from_evidence(payload: dict) -> None:
    markdown = render_markdown(payload)
    assert "Invalid cases: 18" in markdown
    assert "Expected fail-closed contracts: 18/18" in markdown
    assert "Maximum AD/FD relative error:" in markdown
    assert "Independent review is pending" in markdown
    assert len(markdown.encode("utf-8")) < 5_000_000
