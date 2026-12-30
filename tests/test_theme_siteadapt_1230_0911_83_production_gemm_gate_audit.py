"""Tests for the production GEMM provenance gate adversarial audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "theme_siteadapt_1230_0911_83_production_gemm_gate_audit.py"
EVIDENCE = REPO / "docs" / "theme_siteadapt_1230_0911_83_reviewed_evidence.json"
PREREG = REPO / "docs" / "theme_siteadapt_1230_0911_83_production_gemm_gate_audit_prereg.json"


def _load_tool():
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_0911_83_gate_audit", TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def audit_tool():
    return _load_tool()


@pytest.fixture(scope="module")
def canonical(audit_tool):
    return audit_tool._load_canonical()


@pytest.fixture(scope="module")
def anchors(audit_tool):
    return audit_tool._load_prereg()["canonical_anchors"]


@pytest.fixture(scope="module")
def audit_result(audit_tool):
    return audit_tool.run_audit()


def test_preregistration_matches_implemented_mutations(audit_tool) -> None:
    prereg = audit_tool._load_prereg()
    assert tuple(prereg["predeclared_mutations"]) == audit_tool.MUTATION_NAMES
    assert len(audit_tool.MUTATION_NAMES) == 20


def test_canonical_bundle_passes_strict_gate(audit_tool, canonical, anchors) -> None:
    assert audit_tool.validate_strict(canonical, anchors) == []


def test_canonical_bundle_passes_reviewed_gate(audit_tool, canonical) -> None:
    assert audit_tool.old_gate_outcome(canonical)["outcome"] == "accept"


def test_audit_summary_meets_preregistered_thresholds(audit_result) -> None:
    summary = audit_result["summary"]
    assert summary["mutations_total"] == 20
    assert summary["old_gate_false_accepts"] >= 12
    assert summary["old_gate_crashes"] == 0
    assert summary["strict_gate_rejections"] == 20
    assert summary["legal_controls_accepted"] == 4


def test_audit_does_not_claim_physical_or_engineering_validation(audit_result) -> None:
    assert audit_result["scope"]["solver_rerun"] is False
    assert audit_result["scope"]["physical_accuracy_claim"] is False
    assert audit_result["scope"]["engineering_acceptance_claim"] is False
    assert audit_result["scope"]["raw_final_state_arrays_available"] is False


def test_audit_records_raw_state_and_sres_limitations(audit_result) -> None:
    text = "\n".join(audit_result["limitations"])
    assert "final-state arrays" in text
    assert "SRES object" in text


@pytest.mark.parametrize("name", (
    "force_value_finite_drift",
    "force_step_drift",
    "force_hash_rebound",
    "source_commit_forged",
    "source_commit_nonhex",
    "extra_root_claim",
    "extra_arm_claim",
    "versions_extra_key",
    "config_extra_key",
    "config_type_coercion",
    "zero_error_with_distinct_state_hash",
    "dispatch_ok_flags_forged",
    "native_pid_not_worker",
    "native_return_unpaired",
    "worker_rank_drift",
    "disabled_force_drift",
    "mutation_row_extra_claim",
    "duplicate_json_key",
    "nonfinite_json_constant",
    "comparison_extra_claim",
))
def test_strict_gate_rejects_every_predeclared_mutation(audit_tool, canonical, anchors, name: str) -> None:
    payload = audit_tool.apply_mutation(canonical, name)
    result = audit_tool.strict_outcome(payload, anchors)
    assert result["outcome"] == "reject", name
    assert result["error_count"] >= 1


@pytest.mark.parametrize(
    "name",
    (
        "force_value_finite_drift",
        "force_step_drift",
        "force_hash_rebound",
        "source_commit_forged",
        "source_commit_nonhex",
        "extra_root_claim",
        "dispatch_ok_flags_forged",
        "duplicate_json_key",
        "nonfinite_json_constant",
    ),
)
def test_reviewed_gate_false_accepts_material_mutations(audit_tool, canonical, name: str) -> None:
    payload = audit_tool.apply_mutation(canonical, name)
    assert audit_tool.old_gate_outcome(payload)["outcome"] == "accept"


@pytest.mark.parametrize("name", ("canonical_json", "sorted_keys", "pretty_whitespace", "ascii_escaped"))
def test_strict_gate_accepts_serialization_controls(audit_tool, canonical, anchors, name: str) -> None:
    text = audit_tool._legal_control_texts(canonical)[name]
    assert audit_tool.strict_outcome(text, anchors)["outcome"] == "accept"


def test_force_history_hash_is_recomputed(audit_tool, canonical, anchors) -> None:
    mutated = copy.deepcopy(canonical)
    mutated["arms"]["cpu_torch"]["force_history"][0][1] += 0.01
    errors = audit_tool.validate_strict(mutated, anchors)
    assert any("raw history hash mismatch" in error for error in errors)


def test_force_history_rebound_hash_is_anchor_rejected(audit_tool, canonical, anchors) -> None:
    mutated = audit_tool.apply_mutation(canonical, "force_hash_rebound")
    errors = audit_tool.validate_strict(mutated, anchors)
    assert any("canonical anchor mismatch" in error for error in errors)


def test_source_commit_is_bound_to_subject_file_bytes(audit_tool, canonical, anchors) -> None:
    mutated = audit_tool.apply_mutation(canonical, "source_commit_forged")
    errors = audit_tool.validate_strict(mutated, anchors)
    assert sum("source commit is not bound" in error for error in errors) == 4


def test_nonhex_source_commit_is_rejected(audit_tool, canonical, anchors) -> None:
    mutated = audit_tool.apply_mutation(canonical, "source_commit_nonhex")
    errors = audit_tool.validate_strict(mutated, anchors)
    assert any("lowercase hexadecimal" in error for error in errors)


def test_dispatch_ok_semantics_are_bound(audit_tool, canonical, anchors) -> None:
    mutated = audit_tool.apply_mutation(canonical, "dispatch_ok_flags_forged")
    errors = audit_tool.validate_strict(mutated, anchors)
    assert any("dispatch ok semantics mismatch" in error for error in errors)


def test_native_pid_must_belong_to_a_worker(audit_tool, canonical, anchors) -> None:
    mutated = audit_tool.apply_mutation(canonical, "native_pid_not_worker")
    errors = audit_tool.validate_strict(mutated, anchors)
    assert any("pid is not a worker pid" in error for error in errors)


def test_native_returns_must_be_paired(audit_tool, canonical, anchors) -> None:
    mutated = audit_tool.apply_mutation(canonical, "native_return_unpaired")
    errors = audit_tool.validate_strict(mutated, anchors)
    assert any("unpaired native return" in error for error in errors)


def test_worker_ranks_are_bound(audit_tool, canonical, anchors) -> None:
    mutated = audit_tool.apply_mutation(canonical, "worker_rank_drift")
    errors = audit_tool.validate_strict(mutated, anchors)
    assert any("worker ranks mismatch" in error for error in errors)


def test_extra_root_claim_is_rejected(audit_tool, canonical, anchors) -> None:
    mutated = audit_tool.apply_mutation(canonical, "extra_root_claim")
    errors = audit_tool.validate_strict(mutated, anchors)
    assert any("root: key mismatch" in error for error in errors)


def test_config_type_coercion_is_rejected(audit_tool, canonical, anchors) -> None:
    mutated = audit_tool.apply_mutation(canonical, "config_type_coercion")
    errors = audit_tool.validate_strict(mutated, anchors)
    assert any("config.threads: type or value mismatch" in error for error in errors)


def test_duplicate_json_key_is_rejected(audit_tool, canonical, anchors) -> None:
    payload = audit_tool.apply_mutation(canonical, "duplicate_json_key")
    result = audit_tool.strict_outcome(payload, anchors)
    assert result["outcome"] == "reject"
    assert "duplicate JSON key" in result["errors"][0]


def test_nonfinite_json_constant_is_rejected(audit_tool, canonical, anchors) -> None:
    payload = audit_tool.apply_mutation(canonical, "nonfinite_json_constant")
    result = audit_tool.strict_outcome(payload, anchors)
    assert result["outcome"] == "reject"
    assert "non-finite JSON constant" in result["errors"][0]


def test_zero_error_comparison_requires_equal_hashes(audit_tool, canonical, anchors) -> None:
    mutated = audit_tool.apply_mutation(canonical, "zero_error_with_distinct_state_hash")
    errors = audit_tool.validate_strict(mutated, anchors)
    assert any("final-state hashes differ" in error for error in errors)


def test_reviewed_evidence_hash_matches_preregistered_anchor(audit_tool, anchors) -> None:
    assert audit_tool._sha256_file(EVIDENCE) == anchors["evidence_sha256"]


def test_subject_hashes_match_source_commit(audit_tool, anchors) -> None:
    commit = anchors["source_commit"]
    for name, expected in anchors["subject_sha256"].items():
        assert audit_tool._git_file_sha256(commit, f"src/tensorlbm/{name}") == expected


def test_force_steps_are_exact(audit_tool, canonical) -> None:
    for arm in canonical["arms"].values():
        assert [row[0] for row in arm["force_history"]] == [1.0, 2.0, 3.0]


def test_cli_check_accepts_canonical(audit_tool) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--check", "--evidence", str(EVIDENCE)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["verdict"] == "PASS"
    assert payload["validation_errors"] == []


def test_cli_mutation_returns_nonzero(audit_tool) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--mutation", "force_value_finite_drift"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert payload["outcome"] == "reject"


def test_audit_json_is_generated_from_results(audit_result) -> None:
    path = REPO / "docs" / "theme_siteadapt_1230_0911_83_production_gemm_gate_audit.json"
    archived = json.loads(path.read_text(encoding="utf-8"))
    assert archived["summary"] == audit_result["summary"]
    assert archived["mutations"] == audit_result["mutations"]
    assert archived["legal_controls"] == audit_result["legal_controls"]
