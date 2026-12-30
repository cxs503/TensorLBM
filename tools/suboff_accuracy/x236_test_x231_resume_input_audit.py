"""Invariant tests for the X236 resume-input contract audit."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x236_x231_resume_input_audit as x236

EVIDENCE_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs/suboff_accuracy/X236_resume_input_audit.json"
)
EVIDENCE = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
SAME = EVIDENCE["inputs"]["same_resume"]


@pytest.fixture(scope="module")
def mutation_cases():
    return x236._mutation_cases(SAME["previous"], SAME["raw_current"])


def test_target_source_and_artifact_hashes():
    x236.verify_target_sources()
    assert EVIDENCE["target"]["all_hashes_ok"] is True
    assert EVIDENCE["target"]["commit"] == x236.TARGET_COMMIT
    assert EVIDENCE["target"]["blob"] == x236.TARGET_BLOB


def test_campaign_summary_is_exact():
    assert EVIDENCE["summary"] == {
        "mutation_total": 12,
        "x231_false_accepts": 12,
        "x236_mutation_rejections": 12,
        "legal_control_total": 6,
        "x231_legal_control_accepts": 6,
        "x236_legal_control_accepts": 6,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


@pytest.mark.parametrize(
    "case", EVIDENCE["mutation_campaign"], ids=lambda case: case["name"]
)
def test_predeclared_invalid_input_is_false_accepted_by_x231(case):
    assert case["x231"]["accepted"] is True
    assert case["x231"]["error"] is None


@pytest.mark.parametrize(
    "case", EVIDENCE["mutation_campaign"], ids=lambda case: case["name"]
)
def test_predeclared_invalid_input_is_rejected_by_x236(case):
    assert case["x236"]["accepted"] is False
    assert case["x236"]["error"]


@pytest.mark.parametrize(
    "case", EVIDENCE["legal_controls"], ids=lambda case: case["name"]
)
def test_legal_control_remains_accepted(case):
    assert case["x231"]["accepted"] is True
    assert case["x236"]["accepted"] is True
    assert case["x236"]["error"] is None
    assert case["x236"]["n_samples"] == 4
    assert case["x236"]["steps"] == [1, 2, 3, 4]


def test_override_mutations_are_really_embedded_identity_conflicts(mutation_cases):
    for case in mutation_cases[:4]:
        assert case["current_meta"] == case["previous"]["benchmark_meta"]
        assert case["current_meta"] != case["current"]["benchmark_meta"]
        assert case["current_config"] is None


def test_config_override_mutations_are_really_embedded_conflicts(mutation_cases):
    for case in mutation_cases[4:6]:
        assert case["current_config"] == case["previous"]["configuration"]
        assert case["current_config"] != case["current"]["configuration"]
        assert case["current_meta"] is None


def test_x231_outputs_previous_identity_for_conflicting_override(mutation_cases):
    case = mutation_cases[0]
    merged, mode = x236.x231.merge_resume_artifacts(
        case["previous"],
        case["current"],
        current_meta=case["current_meta"],
        current_config=case["current_config"],
    )
    assert mode == "append_new_chunk"
    assert case["current"]["benchmark_meta"]["run_id"] == "S0-A9"
    assert merged["benchmark_meta"]["run_id"] == "S0-A1"


def test_x231_accepts_missing_current_schema(mutation_cases):
    case = mutation_cases[6]
    merged, _ = x236.x231.merge_resume_artifacts(case["previous"], case["current"])
    assert "schema" not in merged


def test_x231_accepts_missing_current_wall_scheme(mutation_cases):
    case = mutation_cases[7]
    merged, _ = x236.x231.merge_resume_artifacts(case["previous"], case["current"])
    assert "wall_traction_source_scheme" not in merged


def test_x231_hides_previous_divergence(mutation_cases):
    case = mutation_cases[8]
    merged, _ = x236.x231.merge_resume_artifacts(case["previous"], case["current"])
    assert case["previous"]["result"]["diverged_at_step"] == 2
    assert merged["result"]["diverged_at_step"] is None


def test_x231_overwrites_current_nonfinite_flag(mutation_cases):
    case = mutation_cases[10]
    merged, _ = x236.x231.merge_resume_artifacts(case["previous"], case["current"])
    assert case["current"]["result"]["finite"] is False
    assert merged["result"]["finite"] is True


def test_x231_preserves_boolean_reference_area(mutation_cases):
    case = mutation_cases[11]
    merged, _ = x236.x231.merge_resume_artifacts(case["previous"], case["current"])
    assert merged["result"]["reference_area"] is True


def test_strict_gate_accepts_consistent_overrides():
    merged, mode = x236.strict_merge_resume_artifacts(
        SAME["previous"],
        SAME["raw_current"],
        current_meta=copy.deepcopy(SAME["raw_current"]["benchmark_meta"]),
        current_config=copy.deepcopy(SAME["raw_current"]["configuration"]),
    )
    assert mode == "append_new_chunk"
    assert merged["result"]["Ct_cv"] == 0.21409243202530356


def test_strict_gate_rejects_override_missing_identity_key():
    meta = copy.deepcopy(SAME["raw_current"]["benchmark_meta"])
    del meta["run_id"]
    with pytest.raises(ValueError, match="run_id"):
        x236.strict_merge_resume_artifacts(
            SAME["previous"], SAME["raw_current"], current_meta=meta
        )


@pytest.mark.parametrize("value", [True, False, "505", None, float("nan"), float("inf"), 0.0, -1.0])
def test_reference_area_validator_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        x236._positive_finite_real("reference_area", value)


def test_reference_area_validator_accepts_finite_positive_values():
    assert x236._positive_finite_real("reference_area", 505) == 505.0
    assert x236._positive_finite_real("reference_area", 505.25) == 505.25


def test_validate_evidence_accepts_canonical():
    assert x236.validate_evidence(EVIDENCE) == []


def test_validate_evidence_rejects_summary_mutation():
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x231_false_accepts"] = 11
    assert x236.validate_evidence(changed)


def test_validate_evidence_rejects_input_series_mutation():
    changed = copy.deepcopy(EVIDENCE)
    changed["inputs"]["same_resume"]["raw_current"]["ct_time_series"][0]["ct_cv"] += 1.0
    assert x236.validate_evidence(changed)


def test_validate_evidence_rejects_extra_top_level_key():
    changed = copy.deepcopy(EVIDENCE)
    changed["engineering_acceptance"] = "PASS"
    assert x236.validate_evidence(changed)


def test_target_hash_mismatch_fails_closed(monkeypatch):
    monkeypatch.setitem(
        x236.TARGET_SHA256,
        "tools/suboff_accuracy/x231_resume_merge_guard.py",
        "0" * 64,
    )
    with pytest.raises(ValueError, match="target source hash mismatch"):
        x236.verify_target_sources()


def test_build_is_deterministic():
    assert x236._strict_equal(x236.build_from_target(), EVIDENCE)


def test_strict_float_comparison_is_bit_exact():
    assert x236._strict_equal(1.0, 1.0)
    assert not x236._strict_equal(1.0, math.nextafter(1.0, math.inf))
    assert not x236._strict_equal(float("nan"), float("nan"))


@pytest.mark.parametrize("artifact_key", ["previous", "current"])
@pytest.mark.parametrize("result_key", ["finite", "diverged_at_step"])
def test_strict_gate_rejects_missing_state_keys(artifact_key, result_key):
    previous = copy.deepcopy(SAME["previous"])
    current = copy.deepcopy(SAME["raw_current"])
    target = previous if artifact_key == "previous" else current
    del target["result"][result_key]
    with pytest.raises(ValueError, match=result_key):
        x236.strict_merge_resume_artifacts(previous, current)


def test_strict_gate_does_not_mutate_inputs():
    previous = copy.deepcopy(SAME["previous"])
    current = copy.deepcopy(SAME["raw_current"])
    before = copy.deepcopy((previous, current))
    x236.strict_merge_resume_artifacts(previous, current)
    assert (previous, current) == before
