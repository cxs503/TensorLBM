#!/usr/bin/env python3
"""Regression tests for the X187 audit of the X145 GEMM completion claim."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x187_x145_gemm_audit", ROOT / "tools/suboff_accuracy/x187_x145_gemm_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
x187 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x187)


@pytest.fixture(scope="module")
def evidence():
    return x187.strict_load(x187.EVIDENCE_PATH)


@pytest.fixture(scope="module")
def micro_probe():
    return x187.controlled_case(8.0, 5)


def test_target_commit_is_exact(evidence):
    assert evidence["target"]["commit"] == x187.TARGET_COMMIT


def test_target_tool_hash_is_exact(evidence):
    assert evidence["target"]["tool_sha256"] == x187.TARGET_TOOL_SHA256


def test_target_test_hash_is_exact(evidence):
    assert evidence["target"]["test_sha256"] == x187.TARGET_TEST_SHA256


def test_prereg_hash_is_exact(evidence):
    assert evidence["prereg"]["sha256"] == x187.PREREG_SHA256
    assert x187._semantic_sha256(evidence["prereg"]["document"]) == x187.PREREG_SHA256


def test_x145_test_has_no_reference_call_site(evidence):
    assert evidence["x145"]["static"]["test_reference_call_sites"] == 0
    assert evidence["x145"]["static"]["test_call_sites"]["differentiable_step_gemm"] == 0
    assert evidence["x145"]["static"]["test_call_sites"]["_mm"] == 0
    assert evidence["x145"]["static"]["test_call_sites"]["_mm_out"] == 0


def test_x145_timing_assertion_is_constant_true(evidence):
    assert evidence["x145"]["static"]["test_pass_timing_constant_true"] is True


def test_x145_force_parser_is_wrong(evidence):
    assert evidence["x145"]["static"]["test_fx_parser_startswith_FX_calls"] == 1
    assert evidence["x145"]["static"]["test_log_every_equals_steps"] is True


def test_x145_script_never_populates_reference_force(evidence):
    assert evidence["x145"]["static"]["script_fx_ref_append_calls"] == 0
    assert evidence["x145"]["static"]["script_force_history_populated"] is False


def test_x145_pytest_baseline_is_failure(evidence):
    result = evidence["x145"]["pytest"]
    assert result["rc"] == 1
    assert result["counts"] == {"passed": 0, "failed": 1, "errors": 3, "skipped": 1}


def test_x145_script_first_failure_is_missing_dump(evidence):
    result = evidence["x145"]["run_audit"]
    assert result["exception_type"] == "FileNotFoundError"
    assert result["fast_steps_completed"] == 50
    assert result["reference_steps_completed"] == 0


def test_x145_inlet_keyword_is_invalid(evidence):
    assert evidence["x145"]["inlet_spec_probe"]["exception_type"] == "TypeError"


def test_strict_loader_accepts_canonical(evidence):
    text = json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2)
    assert x187.strict_load_text(text) == evidence


def test_strict_loader_accepts_key_reordering(evidence):
    text = json.dumps(evidence, ensure_ascii=False, sort_keys=False, separators=(",", ":"))
    assert x187.strict_load_text(text) == evidence


def test_strict_loader_rejects_duplicate_keys():
    with pytest.raises(x187.AuditError, match="duplicate JSON key"):
        x187.strict_load_text('{"schema":"x","schema":"y"}')


def test_strict_loader_rejects_nan_even_when_overwritten():
    with pytest.raises(x187.AuditError, match="non-finite JSON constant"):
        x187.strict_load_text('{"schema":"x","schema":NaN}')


def test_strict_loader_rejects_infinity_even_when_overwritten():
    with pytest.raises(x187.AuditError, match="non-finite JSON constant"):
        x187.strict_load_text('{"schema":"x","schema":Infinity}')


def test_strict_loader_rejects_overflow_float():
    with pytest.raises(x187.AuditError, match="duplicate JSON key"):
        x187.strict_load_text('{"schema":"x","schema":1e400}')


def test_canonical_evidence_validates(evidence):
    x187.validate_semantics(evidence)


def test_canonical_evidence_hash_matches(evidence):
    assert x187._semantic_sha256(evidence) == x187.EXPECTED_EVIDENCE_SHA256


def test_mutation_campaign_rejects_all(evidence):
    campaign = x187.mutation_campaign(evidence)
    assert campaign["predeclared_count"] == 18
    assert campaign["rejected"] == 18
    assert campaign["accepted"] == 0


def test_legal_controls_accept_all(evidence):
    controls = x187.legal_controls(evidence)
    assert controls["count"] == 4
    assert controls["accepted"] == 4


def test_target_commit_mutation_is_rejected(evidence):
    changed = copy.deepcopy(evidence)
    changed["target"]["commit"] = "0" * 40
    with pytest.raises(x187.AuditError, match="target commit drift"):
        x187.validate_semantics(changed, check_hash=False)


def test_prereg_mutation_is_rejected(evidence):
    changed = copy.deepcopy(evidence)
    changed["prereg"]["sha256"] = "0" * 64
    with pytest.raises(x187.AuditError, match="prereg hash drift"):
        x187.validate_semantics(changed, check_hash=False)


def test_physical_claim_injection_is_rejected(evidence):
    changed = copy.deepcopy(evidence)
    changed["verdict"]["physical_C_T_claim"] = True
    with pytest.raises(x187.AuditError, match="unsupported physical or engineering claim"):
        x187.validate_semantics(changed, check_hash=False)


def test_steps_bool_alias_is_rejected(evidence):
    changed = copy.deepcopy(evidence)
    changed["controlled"][0]["steps"] = True
    with pytest.raises(x187.AuditError, match="steps must be int"):
        x187.validate_semantics(changed, check_hash=False)


def test_tolerance_breach_is_rejected(evidence):
    changed = copy.deepcopy(evidence)
    changed["controlled"][0]["fast_vs_mm_out"]["field_max_rel"] = 2.0e-6
    with pytest.raises(x187.AuditError, match="exceeds"):
        x187.validate_semantics(changed, check_hash=False)


def test_raw_field_hash_rebind_is_rejected(evidence):
    changed = copy.deepcopy(evidence)
    changed["controlled"][0]["fast_final_sha256"] = "0" * 64
    with pytest.raises(x187.AuditError, match="fast_final_sha256 drift"):
        x187.validate_semantics(changed, check_hash=False)


@pytest.mark.parametrize("index", [0, 1])
def test_controlled_fast_reference_within_threshold(evidence, index):
    case = evidence["controlled"][index]
    assert case["fast_vs_mm_out"]["field_max_rel"] <= x187.REL_TOL
    assert case["fast_vs_mm_out"]["force_max_rel"] <= x187.REL_TOL
    assert case["fast_vs_mm_out"]["weight_max_rel"] <= x187.REL_TOL


@pytest.mark.parametrize("index", [0, 1])
def test_controlled_mm_route_within_threshold(evidence, index):
    case = evidence["controlled"][index]
    assert case["mm_vs_mm_out"]["field_max_rel"] <= x187.REL_TOL
    assert case["mm_vs_mm_out"]["force_max_rel"] <= x187.REL_TOL
    assert case["mm_vs_mm_out"]["weight_max_rel"] <= x187.REL_TOL


@pytest.mark.parametrize("index", [0, 1])
def test_controlled_force_history_is_complete(evidence, index):
    case = evidence["controlled"][index]
    assert case["steps"] == 50
    assert case["fast_force_steps"] == 50
    assert case["reference_force_steps"] == 50
    assert case["routed_force_steps"] == 50


@pytest.mark.parametrize("index", [0, 1])
def test_routed_mm_call_count_is_two_per_step(evidence, index):
    assert evidence["controlled"][index]["routed_mm_calls"] == 100
    assert evidence["controlled"][index]["fast_mm_out_calls_in_reference"] == 0


def test_micro_probe_reproduces_fast_path(micro_probe):
    assert micro_probe["fast_vs_mm_out"]["field_max_rel"] <= x187.REL_TOL
    assert micro_probe["fast_vs_mm_out"]["force_max_rel"] <= x187.REL_TOL


def test_micro_probe_mm_route_matches_mm_out(micro_probe):
    assert micro_probe["mm_vs_mm_out"]["field_max_rel"] <= x187.REL_TOL
    assert micro_probe["mm_vs_mm_out"]["force_max_rel"] <= x187.REL_TOL
    assert micro_probe["routed_mm_calls"] == 10


def test_no_physical_or_engineering_claim(evidence):
    assert evidence["verdict"]["physical_C_T_claim"] is False
    assert evidence["verdict"]["engineering_acceptance_claim"] is False
    assert evidence["verdict"]["x145_completion_claim_supported"] is False


def test_markdown_has_disposition_and_numbers(evidence):
    text = x187.render_markdown(evidence)
    assert "REQUEST_CHANGES_TO_X145" in text
    assert "7.064e-08" in text
    assert "18/18 rejected" in text
    assert "4/4 accepted" in text


def test_site_gate_new_files():
    sg = pytest.importorskip("site_gate")
    for path in (
        ROOT / "tools/suboff_accuracy/x187_x145_gemm_audit.py",
        ROOT / "tools/suboff_accuracy/x187_test_x145_gemm_audit.py",
        ROOT / "docs/suboff_accuracy/X187_prereg.json",
        ROOT / "docs/suboff_accuracy/X187_x145_gemm_audit.json",
        ROOT / "docs/suboff_accuracy/X187_x145_gemm_audit.md",
    ):
        assert sg.scan_strict(path.read_text(encoding="utf-8")) == []
