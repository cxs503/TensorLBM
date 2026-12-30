from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x241_x236_override_binding_audit as x241

EVIDENCE = x241.build_from_target()
INPUTS = EVIDENCE["inputs"]["same_resume"]
PREVIOUS = INPUTS["previous"]
RAW_CURRENT = INPUTS["raw_current"]
PRODUCTION = INPUTS["production"]
MUTATION_NAMES = [
    "meta_chunks_cleared",
    "meta_chunks_count_tampered",
    "meta_steps_shifted",
    "meta_n_series_samples_shifted",
    "config_warmup_steps_shifted",
    "config_warmup_steps_bool",
    "config_resumed_from_step_shifted",
    "config_resumed_from_step_null",
    "config_steps_shifted",
    "meta_extra_approval",
    "config_extra_verification",
    "meta_extra_stationarity_claim",
]
CONTROL_NAMES = [
    "canonical_safe_merge",
    "json_roundtrip",
    "reordered_keys",
    "runner_carried_prefix",
    "one_then_three_chunks",
    "benign_audit_note",
]


def _case(name: str) -> dict:
    return next(case for case in x241._mutation_cases(PREVIOUS, RAW_CURRENT) if case["name"] == name)


def _control(name: str) -> dict:
    return next(
        case
        for case in x241._control_cases(PREVIOUS, RAW_CURRENT, PRODUCTION)
        if case["name"] == name
    )


def test_predeclared_mutation_names_are_exact() -> None:
    assert [row["name"] for row in EVIDENCE["mutation_campaign"]] == MUTATION_NAMES


def test_predeclared_control_names_are_exact() -> None:
    assert [row["name"] for row in EVIDENCE["legal_controls"]] == CONTROL_NAMES


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_x236_accepts_each_predeclared_nonidentity_override(name: str) -> None:
    result = x241._evaluate_case(_case(name), strict=False)
    assert result["accepted"] is True
    assert result["crashed"] is False
    assert result["n_samples"] == 4
    assert result["steps"] == [1, 2, 3, 4]


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_x241_rejects_each_predeclared_nonidentity_override(name: str) -> None:
    result = x241._evaluate_case(_case(name), strict=True)
    assert result["accepted"] is False
    assert result["crashed"] is False
    assert result["error_type"] == "ValueError"
    assert "override" in result["error"] or "keys differ" in result["error"]


@pytest.mark.parametrize("name", CONTROL_NAMES)
def test_legal_control_is_accepted_by_both_gates(name: str) -> None:
    case = _control(name)
    old = x241._evaluate_case(case, strict=False)
    new = x241._evaluate_case(case, strict=True)
    assert old["accepted"] is True
    assert new["accepted"] is True
    assert old["crashed"] is False
    assert new["crashed"] is False
    assert old["steps"] == new["steps"] == [1, 2, 3, 4]


def test_summary_matches_predeclared_counts() -> None:
    assert EVIDENCE["summary"] == {
        "gpu_jobs": 0,
        "legal_control_total": 6,
        "mutation_total": 12,
        "node_hours": 0.0,
        "remote_jobs": 0,
        "solver_steps": 0,
        "x236_crashes": 0,
        "x236_false_accepts": 12,
        "x236_legal_control_accepts": 6,
        "x236_persisted_output_mutations": 9,
        "x241_crashes": 0,
        "x241_legal_control_accepts": 6,
        "x241_mutation_rejections": 12,
    }


def test_nine_mutations_persist_into_merged_output() -> None:
    persisted = {
        row["name"]
        for row in EVIDENCE["mutation_campaign"]
        if row["x236"]["output_differs_from_canonical"]
    }
    assert persisted == {
        "meta_chunks_cleared",
        "meta_chunks_count_tampered",
        "config_warmup_steps_shifted",
        "config_warmup_steps_bool",
        "config_resumed_from_step_shifted",
        "config_resumed_from_step_null",
        "meta_extra_approval",
        "config_extra_verification",
        "meta_extra_stationarity_claim",
    }


def test_three_mutations_are_normalized_by_x231_recompute() -> None:
    normalized = {
        row["name"]
        for row in EVIDENCE["mutation_campaign"]
        if not row["x236"]["output_differs_from_canonical"]
    }
    assert normalized == {
        "meta_steps_shifted",
        "meta_n_series_samples_shifted",
        "config_steps_shifted",
    }


@pytest.mark.parametrize("kind", ["meta", "config", "both"])
def test_consistent_full_overrides_are_accepted(kind: str) -> None:
    meta = copy.deepcopy(RAW_CURRENT["benchmark_meta"]) if kind in ("meta", "both") else None
    config = copy.deepcopy(RAW_CURRENT["configuration"]) if kind in ("config", "both") else None
    merged, mode = x241.strict_merge_resume_artifacts(
        PREVIOUS, RAW_CURRENT, current_meta=meta, current_config=config
    )
    assert mode == "append_new_chunk"
    assert merged["benchmark_meta"]["chunks"] == RAW_CURRENT["benchmark_meta"]["chunks"]
    assert merged["configuration"]["warmup_steps"] == 0
    assert merged["configuration"]["resumed_from_step"] == 2


def test_override_bool_int_equivalence_is_rejected() -> None:
    meta = copy.deepcopy(RAW_CURRENT["benchmark_meta"])
    meta["n_series_samples"] = True
    with pytest.raises(ValueError, match="n_series_samples"):
        x241.strict_merge_resume_artifacts(PREVIOUS, RAW_CURRENT, current_meta=meta)


def test_override_extra_key_is_rejected() -> None:
    config = copy.deepcopy(RAW_CURRENT["configuration"])
    config["engineering_acceptance"] = "PASS"
    with pytest.raises(ValueError, match="extra"):
        x241.strict_merge_resume_artifacts(PREVIOUS, RAW_CURRENT, current_config=config)


def test_override_missing_key_is_rejected() -> None:
    meta = copy.deepcopy(RAW_CURRENT["benchmark_meta"])
    del meta["chunks"]
    with pytest.raises(ValueError, match="missing"):
        x241.strict_merge_resume_artifacts(PREVIOUS, RAW_CURRENT, current_meta=meta)


def test_strict_gate_does_not_mutate_inputs() -> None:
    previous = copy.deepcopy(PREVIOUS)
    current = copy.deepcopy(RAW_CURRENT)
    meta = copy.deepcopy(current["benchmark_meta"])
    config = copy.deepcopy(current["configuration"])
    before = copy.deepcopy((previous, current, meta, config))
    x241.strict_merge_resume_artifacts(
        previous, current, current_meta=meta, current_config=config
    )
    assert (previous, current, meta, config) == before


def test_build_is_deterministic() -> None:
    assert x241.x236._strict_equal(x241.build_from_target(), EVIDENCE)


def test_validate_evidence_accepts_canonical() -> None:
    assert x241.validate_evidence(EVIDENCE) == []


def test_validate_evidence_accepts_json_roundtrip() -> None:
    assert x241.validate_evidence(json.loads(json.dumps(EVIDENCE))) == []


def test_validate_evidence_rejects_summary_mutation() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x236_false_accepts"] = 11
    assert x241.validate_evidence(changed)


def test_validate_evidence_rejects_input_series_mutation() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["inputs"]["same_resume"]["raw_current"]["ct_time_series"][0]["ct_cv"] += 1.0
    assert x241.validate_evidence(changed)


def test_validate_evidence_rejects_extra_top_level_key() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["engineering_acceptance"] = "PASS"
    assert x241.validate_evidence(changed)


def test_target_hash_mismatch_fails_closed(monkeypatch) -> None:
    monkeypatch.setitem(
        x241.TARGET_SHA256,
        "tools/suboff_accuracy/x236_x231_resume_input_audit.py",
        "0" * 64,
    )
    with pytest.raises(ValueError, match="target source hash mismatch"):
        x241.verify_target_sources()


def test_output_projection_detects_extra_meta_field() -> None:
    merged, _ = x241.x236.strict_merge_resume_artifacts(PREVIOUS, RAW_CURRENT)
    merged["benchmark_meta"]["engineering_acceptance"] = "PASS"
    assert "engineering_acceptance" in x241._output_projection(merged)["meta_extra_keys"]


def test_no_remote_or_solver_resources_were_used() -> None:
    assert EVIDENCE["summary"]["solver_steps"] == 0
    assert EVIDENCE["summary"]["remote_jobs"] == 0
    assert EVIDENCE["summary"]["gpu_jobs"] == 0
    assert EVIDENCE["summary"]["node_hours"] == 0.0


def test_repository_paths_are_relative() -> None:
    assert all(not Path(path).is_absolute() for path in x241.TARGET_SHA256)
