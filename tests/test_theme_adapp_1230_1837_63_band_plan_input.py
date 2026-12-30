"""Regression tests for the public ``band_plan`` solid-weight input contract."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_step import band_plan

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "theme_adapp_1230_1837_63_band_plan_input.py"
SPEC = importlib.util.spec_from_file_location("band_plan_input_contract", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

BASELINE_OUTPUT = TOOL.BASELINE_OUTPUT
DEFAULT_OUTPUT = TOOL.DEFAULT_OUTPUT
FD_LIMIT = TOOL.FD_LIMIT
INVALID_TOTAL = TOOL.INVALID_TOTAL
invalid_cases = TOOL.invalid_cases
collect = TOOL.collect
render_markdown = TOOL.render_markdown
verify_payload = TOOL.verify_payload


@pytest.fixture(scope="module")
def payload() -> dict:
    result = collect("fixed")
    assert result["summary"]["pass"] is True
    return result


@pytest.mark.parametrize(
    "name,factory,error_type,fragment",
    invalid_cases(),
    ids=[case[0] for case in invalid_cases()],
)
def test_invalid_solid_weight_fails_closed(name, factory, error_type, fragment) -> None:
    del name
    with pytest.raises(error_type, match=re.escape(fragment)):
        band_plan(factory())


def test_pre_fix_evidence_reproduces_the_residual() -> None:
    evidence = json.loads(BASELINE_OUTPUT.read_text(encoding="utf-8"))
    assert evidence["phase"] == "pre-fix"
    assert evidence["summary"]["invalid_total"] == INVALID_TOTAL
    assert evidence["summary"]["invalid_accepted"] == 11
    assert evidence["summary"]["invalid_accepted_or_backend"] == 14
    assert evidence["summary"]["invalid_contract_pass"] == 0
    assert evidence["summary"]["pass"] is False


def test_fixed_evidence_passes_verifier(payload: dict) -> None:
    assert verify_payload(payload) == []
    assert payload["summary"]["invalid_contract_pass"] == INVALID_TOTAL
    assert payload["summary"]["invalid_accepted"] == 0
    assert payload["summary"]["invalid_accepted_or_backend"] == 0


def test_archived_fixed_evidence_passes_verifier() -> None:
    evidence = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    assert verify_payload(evidence) == []


def test_valid_controls_match_the_pre_fix_baseline(payload: dict) -> None:
    assert payload["summary"]["baseline_match"] is True
    assert payload["summary"]["valid_finite"] == payload["summary"]["valid_total"]
    for row in payload["valid"].values():
        assert row["finite"] is True


def test_valid_controls_meet_finite_difference_gate(payload: dict) -> None:
    errors = [
        row["ad_fd_relative_error"]
        for row in payload["valid"].values()
        if row["ad_fd_relative_error"] is not None
    ]
    assert errors
    assert max(errors) <= FD_LIMIT


def test_validation_does_not_mutate_or_detach_valid_weights() -> None:
    solid = torch.zeros((4, 4, 4), dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        solid[1:3, 1:3, 1:3] = 0.4
    before = solid.detach().clone()
    plan = band_plan(solid)
    assert torch.equal(solid.detach(), before)
    assert solid.grad is None
    assert plan.s_bb.requires_grad
    assert plan.w_bb.requires_grad


def test_small_boundary_perturbations_remain_accepted() -> None:
    solid = torch.zeros((4, 4, 4), dtype=torch.float64)
    solid[1:3, 1:3, 1:3] = 0.4
    solid[1, 1, 1] = -1.0e-4
    plan = band_plan(solid)
    assert not plan.empty


def test_verifier_rejects_tampered_acceptance(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["invalid"][0]["accepted"] = True
    tampered["invalid"][0]["contract_pass"] = True
    assert any("invalid inputs were accepted" in problem for problem in verify_payload(tampered))


def test_verifier_rejects_tampered_summary(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["summary"]["invalid_contract_pass"] = INVALID_TOTAL - 1
    assert any("summary does not match" in problem for problem in verify_payload(tampered))


def test_verifier_rejects_tampered_baseline(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["summary"]["baseline_match"] = False
    assert any("pre-fix baseline" in problem for problem in verify_payload(tampered))


def test_verifier_rejects_tampered_finite_difference(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    row = next(row for row in tampered["valid"].values() if row["ad_fd_relative_error"] is not None)
    row["ad_fd_relative_error"] = 1.0
    assert any("finite-difference" in problem for problem in verify_payload(tampered))


def test_markdown_is_generated_from_evidence(payload: dict) -> None:
    markdown = render_markdown(payload)
    assert "Invalid inputs: 16" in markdown
    assert "Declared contract passes: 16/16" in markdown
    assert "Pre-fix bitwise baseline match: True" in markdown
    assert "Independent review is pending" in markdown
    assert len(markdown.encode("utf-8")) < 5_000_000
