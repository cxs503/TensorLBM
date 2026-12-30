from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x246_x241_coherent_resume_audit as x246

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = json.loads(
    (REPO / "docs/suboff_accuracy/X246_x241_coherent_resume_audit.json").read_text(
        encoding="utf-8"
    )
)
INPUTS = EVIDENCE["inputs"]["same_resume"]
PREVIOUS = INPUTS["previous"]
RAW_CURRENT = INPUTS["raw_current"]
PRODUCTION = INPUTS["production"]
MUTATION_NAMES = [
    "coherent_warmup_shift",
    "coherent_warmup_bool",
    "coherent_resumed_shift",
    "coherent_resumed_null",
    "coherent_config_steps_shift",
    "coherent_meta_steps_shift",
    "coherent_meta_n_series_shift",
    "coherent_chunks_cleared",
    "coherent_chunks_n_series",
    "coherent_chunks_resumed_from_step",
    "coherent_chunks_steps",
    "coherent_chunk_extra_approval",
    "coherent_meta_extra_approval",
    "coherent_config_extra_verification",
    "coherent_meta_extra_stationarity",
    "inconsistent_one_then_three_legacy_control",
]
CONTROL_NAMES = [
    "canonical_safe_merge",
    "json_roundtrip",
    "reordered_keys",
    "runner_carried_prefix",
    "valid_one_then_three_chunks",
    "inherited_benign_note",
]


def _case(name: str) -> dict:
    return next(row for row in EVIDENCE["mutation_campaign"] if row["name"] == name)


def _control(name: str) -> dict:
    return next(row for row in EVIDENCE["legal_controls"] if row["name"] == name)


def test_summary_matches_predeclared_counts() -> None:
    assert EVIDENCE["summary"] == {
        "gpu_jobs": 0,
        "legal_control_total": 6,
        "mutation_total": 16,
        "node_hours": 0.0,
        "remote_jobs": 0,
        "solver_steps": 0,
        "x241_crashes": 0,
        "x241_false_accepts": 16,
        "x241_legal_control_accepts": 6,
        "x241_persisted_output_mutations": 12,
        "x246_crashes": 0,
        "x246_legal_control_accepts": 6,
        "x246_mutation_rejections": 16,
    }


def test_mutation_names_are_exactly_predeclared() -> None:
    assert [row["name"] for row in EVIDENCE["mutation_campaign"]] == MUTATION_NAMES


def test_control_names_are_exactly_predeclared() -> None:
    assert [row["name"] for row in EVIDENCE["legal_controls"]] == CONTROL_NAMES


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_x241_false_accepts_and_x246_rejects_each_mutation(name: str) -> None:
    row = _case(name)
    assert row["x241"]["accepted"] is True
    assert row["x241"]["crashed"] is False
    assert row["x246"]["accepted"] is False
    assert row["x246"]["crashed"] is False
    assert row["x246"]["error_type"] == "ValueError"


@pytest.mark.parametrize("name", CONTROL_NAMES)
def test_both_gates_accept_each_legal_control(name: str) -> None:
    row = _control(name)
    assert row["x241"]["accepted"] is True
    assert row["x246"]["accepted"] is True
    assert row["x241"]["crashed"] is False
    assert row["x246"]["crashed"] is False
    assert row["x246"]["steps"] == [1, 2, 3, 4]


def test_twelve_mutations_persist_into_merged_output() -> None:
    persisted = {
        row["name"]
        for row in EVIDENCE["mutation_campaign"]
        if row["x241"].get("output_differs_from_canonical")
    }
    assert persisted == {
        "coherent_warmup_shift",
        "coherent_warmup_bool",
        "coherent_resumed_shift",
        "coherent_resumed_null",
        "coherent_chunks_cleared",
        "coherent_chunks_n_series",
        "coherent_chunks_resumed_from_step",
        "coherent_chunks_steps",
        "coherent_chunk_extra_approval",
        "coherent_meta_extra_approval",
        "coherent_config_extra_verification",
        "coherent_meta_extra_stationarity",
    }


def test_four_mutations_are_normalized_by_summary_recomputation() -> None:
    normalized = {
        row["name"]
        for row in EVIDENCE["mutation_campaign"]
        if not row["x241"].get("output_differs_from_canonical")
    }
    assert normalized == {
        "coherent_config_steps_shift",
        "coherent_meta_steps_shift",
        "coherent_meta_n_series_shift",
        "inconsistent_one_then_three_legacy_control",
    }


def test_valid_one_then_three_chunks_has_consistent_provenance() -> None:
    row = _control("valid_one_then_three_chunks")
    assert row["x246"]["mode"] == "append_new_chunk"
    assert row["x246"]["output"]["meta_chunks"] == [
        {"resumed_from_step": None, "steps": 2, "n_series": 1}
    ]
    assert row["x246"]["output"]["config_resumed_from_step"] == 1
    assert row["x246"]["output"]["meta_n_series_samples"] == 4


def test_inherited_benign_note_is_accepted() -> None:
    row = _control("inherited_benign_note")
    assert row["x246"]["accepted"] is True
    assert "audit_note" in row["x246"]["output"]["meta_extra_keys"]


def test_current_only_unknown_meta_field_is_rejected() -> None:
    current = copy.deepcopy(RAW_CURRENT)
    current["benchmark_meta"]["engineering_acceptance"] = "PASS"
    with pytest.raises(ValueError, match="keys differ"):
        x246.strict_merge_resume_artifacts(
            PREVIOUS,
            current,
            current_meta=copy.deepcopy(current["benchmark_meta"]),
            current_config=copy.deepcopy(current["configuration"]),
        )


def test_strict_gate_does_not_mutate_inputs() -> None:
    previous = copy.deepcopy(PREVIOUS)
    current = copy.deepcopy(RAW_CURRENT)
    meta = copy.deepcopy(current["benchmark_meta"])
    config = copy.deepcopy(current["configuration"])
    before = copy.deepcopy((previous, current, meta, config))
    x246.strict_merge_resume_artifacts(
        previous, current, current_meta=meta, current_config=config
    )
    assert (previous, current, meta, config) == before


def test_build_is_deterministic() -> None:
    assert x246.x241.x236._strict_equal(x246.build_from_target(), EVIDENCE)


def test_validate_evidence_accepts_canonical() -> None:
    assert x246.validate_evidence(EVIDENCE) == []


def test_validate_evidence_accepts_json_roundtrip() -> None:
    assert x246.validate_evidence(json.loads(json.dumps(EVIDENCE))) == []


def test_validate_evidence_rejects_summary_mutation() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x241_false_accepts"] = 15
    assert x246.validate_evidence(changed)


def test_validate_evidence_rejects_input_series_mutation() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["inputs"]["same_resume"]["raw_current"]["ct_time_series"][0]["ct_cv"] += 1.0
    assert x246.validate_evidence(changed)


def test_validate_evidence_rejects_extra_top_level_key() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["engineering_acceptance"] = "PASS"
    assert x246.validate_evidence(changed)


def test_target_hash_mismatch_fails_closed(monkeypatch) -> None:
    monkeypatch.setitem(
        x246.TARGET_SHA256,
        "tools/suboff_accuracy/x241_x236_override_binding_audit.py",
        "0" * 64,
    )
    with pytest.raises(ValueError, match="target source hash mismatch"):
        x246.verify_target_sources()


def test_output_projection_detects_extra_meta_field() -> None:
    merged, _ = x246.x241.strict_merge_resume_artifacts(PREVIOUS, RAW_CURRENT)
    merged["benchmark_meta"]["engineering_acceptance"] = "PASS"
    assert "engineering_acceptance" in x246._output_projection(merged)["meta_extra_keys"]


def test_no_remote_or_solver_resources_were_used() -> None:
    assert EVIDENCE["summary"]["solver_steps"] == 0
    assert EVIDENCE["summary"]["remote_jobs"] == 0
    assert EVIDENCE["summary"]["gpu_jobs"] == 0
    assert EVIDENCE["summary"]["node_hours"] == 0.0


def test_repository_paths_are_relative() -> None:
    assert all(not Path(path).is_absolute() for path in x246.TARGET_SHA256)
