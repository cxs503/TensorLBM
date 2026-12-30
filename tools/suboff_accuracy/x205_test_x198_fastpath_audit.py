"""Regression tests for the X205 X198 fast-path GEMM claim audit."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.suboff_accuracy import x205_x198_fastpath_audit as audit  # noqa: E402


@pytest.fixture(scope="module")
def document():
    return audit.validate_evidence_file()


@pytest.fixture(scope="module")
def source():
    return audit.load_target_source()[1]


def test_target_snapshot_identity():
    snapshot, source = audit.load_target_source()
    assert snapshot["target_commit"] == audit.TARGET_COMMIT
    assert snapshot["target_path"] == audit.TARGET_PATH
    assert hashlib.sha256(source.encode("utf-8")).hexdigest() == snapshot["source_sha256"]


def test_prereg_is_bound():
    document = audit.validate_evidence_file()
    assert document["prereg"]["sha256"] == audit._sha256_file(audit.PREREG_PATH)


def test_static_direct_mm_call_count_is_zero(document):
    assert document["static"]["direct_call_counts"]["_mm"] == 0


def test_static_direct_mm_out_call_count_is_zero(document):
    assert document["static"]["direct_call_counts"]["_mm_out"] == 0


def test_static_geometry_calls_are_zero(document):
    counts = document["static"]["direct_call_counts"]
    assert counts["fluid_weight_slab"] == 0
    assert counts["band_plan"] == 0
    assert counts["soft_mix_into"] == 0
    assert counts["soft_bounce_into"] == 0


def test_static_boundary_and_force_calls_are_zero(document):
    counts = document["static"]["direct_call_counts"]
    assert counts["apply_boundaries_"] == 0
    assert counts["band_momentum"] == 0
    assert counts["soft_force"] == 0
    assert counts["drag_coefficient"] == 0


def test_static_production_executor_is_not_reached(document):
    assert document["static"]["production_executor_reached"] is False
    assert document["static"]["direct_call_counts"]["run_suboff_fast"] == 0


def test_timing_assertion_is_identified_as_tautological(document):
    static = document["static"]
    assert static["timing_assertion_tautological"] is True
    assert static["timing_assertions"] == [{"test": "test_timing_positive", "assertion": "dt > 0.0"}]


def test_target_contains_six_tests(document):
    assert document["static"]["test_count"] == 6
    assert len(document["static"]["test_functions"]) == 6


def test_dynamic_canonical_mm_count_matches_warmup(document):
    dynamic = document["dynamic_target_probe"]
    assert dynamic["runtime_call_counts"]["_mm"] == 16
    assert dynamic["expected_canonical_mm_calls"] == 16
    assert dynamic["target_warmup_steps"] == 5


def test_dynamic_target_does_not_reach_production_semantics(document):
    runtime = document["dynamic_target_probe"]["runtime_call_counts"]
    for name in ("_mm_out", "band_plan", "soft_mix_into", "soft_bounce_into", "band_momentum", "apply_boundaries_"):
        assert runtime[name] == 0


def test_dynamic_target_probe_reproduces(source):
    dynamic = audit.dynamic_target_probe(source, steps=3)
    assert dynamic["target_result"]["pass"] is True
    assert dynamic["target_result"]["max_rel_diff"] == 0.0
    assert dynamic["runtime_call_counts"]["_mm"] == 16


def test_target_pytest_replay_passed_six(document):
    replay = document["target_pytest_replay"]
    assert replay["rc"] == 0
    assert replay["counts"] == {"passed": 6, "failed": 0, "errors": 0, "skipped": 0}


def test_controlled_ladder_is_frozen(document):
    assert [case["L"] for case in document["controlled"]] == [12.0, 20.0]
    assert all(case["steps"] == 50 for case in document["controlled"])


@pytest.mark.parametrize("index", [0, 1])
def test_production_reference_field_error(document, index):
    metrics = document["controlled"][index]["production_vs_mm_out"]
    assert metrics["field_max_rel"] <= audit.REL_TOL
    assert metrics["weight_max_rel"] <= audit.REL_TOL


@pytest.mark.parametrize("index", [0, 1])
def test_production_reference_force_error(document, index):
    metrics = document["controlled"][index]["production_vs_mm_out"]
    assert metrics["force_max_rel"] <= audit.REL_TOL


@pytest.mark.parametrize("index", [0, 1])
def test_routed_mm_is_bitwise_equivalent(document, index):
    metrics = document["controlled"][index]["mm_vs_mm_out"]
    assert metrics["field_max_rel"] == 0.0
    assert metrics["force_max_rel"] == 0.0
    assert metrics["weight_max_rel"] == 0.0


@pytest.mark.parametrize("index", [0, 1])
def test_force_histories_are_complete(document, index):
    case = document["controlled"][index]
    assert case["production_force_steps"] == 50
    assert case["reference_force_steps"] == 50
    assert case["routed_force_steps"] == 50


@pytest.mark.parametrize("index", [0, 1])
def test_routed_mm_call_count(document, index):
    case = document["controlled"][index]
    assert case["production_mm_out_calls_in_reference"] == 0
    assert case["routed_mm_calls"] == 100


@pytest.mark.parametrize("index", [0, 1])
def test_micro_probes_are_unstationary(document, index):
    case = document["controlled"][index]
    assert case["stationary"] is False
    assert case["physical_C_T_claim"] is False
    assert case["ct_normalization"] is None


@pytest.mark.parametrize("index", [0, 1])
def test_case_hashes_are_frozen(document, index):
    case = document["controlled"][index]
    expected = audit.EXPECTED_CASE_HASHES[f"{case['L']:.1f}"]
    for key, value in expected.items():
        assert case[key] == value


def test_mutation_campaign_rejects_all(document):
    campaign = document["mutation_campaign"]
    assert campaign["total"] == 17
    assert campaign["rejected"] == 17
    assert all(row["rejected"] is True for row in campaign["results"])


def test_legal_controls_all_pass(document):
    controls = document["legal_controls"]
    assert controls["total"] == 4
    assert controls["accepted"] == 4
    assert all(row["accepted"] is True for row in controls["results"])


def test_strict_loader_rejects_duplicate_keys():
    with pytest.raises(audit.AuditError, match="duplicate JSON key"):
        audit.strict_load_text('{"a": 1, "a": 2}')


def test_strict_loader_rejects_nonfinite_constant():
    with pytest.raises(audit.AuditError, match="non-finite"):
        audit.strict_load_text('{"a": NaN}')


def test_typed_equality_rejects_bool_int_alias():
    with pytest.raises(audit.AuditError, match="type"):
        audit._typed_equal(True, 1)


def test_evidence_file_hash_matches(document):
    assert audit._sha256_file(audit.EVIDENCE_PATH) == audit.EXPECTED_EVIDENCE_SHA256
    assert document["schema"] == audit.SCHEMA


def test_semantics_reject_physical_claim_injection(document):
    changed = copy.deepcopy(document)
    changed["verdict"]["physical_C_T_claim"] = True
    with pytest.raises(audit.AuditError, match="must not claim"):
        audit.validate_semantics(changed, check_hash=False, check_campaigns=False)


def test_semantics_reject_force_hash_rebind(document):
    changed = copy.deepcopy(document)
    changed["controlled"][0]["routed_force_sha256"] = "0" * 64
    with pytest.raises(audit.AuditError, match="not bound"):
        audit.validate_semantics(changed, check_hash=False, check_campaigns=False)


def test_markdown_contains_disposition_and_key_numbers():
    text = audit.MARKDOWN_PATH.read_text(encoding="utf-8")
    assert "REQUEST_CHANGES_TO_X198" in text
    assert "17/17 rejected" in text
    assert "4/4 accepted" in text
    assert "3.457e-08" in text
    assert "4.030e-08" in text
    assert "未定常" in text


def test_report_json_is_strictly_loadable():
    document = audit.strict_load(audit.EVIDENCE_PATH)
    assert isinstance(document, dict)
    assert document["verdict"]["independent_review"] == "pending"
