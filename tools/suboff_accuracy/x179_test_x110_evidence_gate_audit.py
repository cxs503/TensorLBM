from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x179_x110_evidence_gate_audit.py"
TARGET = ROOT / "docs/suboff_accuracy/X110_nested_mass_root_cause.json"
EVIDENCE = ROOT / "docs/suboff_accuracy/X179_x110_evidence_gate_audit.json"
MARKDOWN = ROOT / "docs/suboff_accuracy/X179_x110_evidence_gate_audit.md"

spec = importlib.util.spec_from_file_location("x179_audit_under_test", TOOL)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load X179 audit tool")
audit = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = audit
spec.loader.exec_module(audit)


@pytest.fixture(scope="module")
def target() -> dict:
    return audit.strict_load(TARGET)


@pytest.fixture(scope="module")
def evidence() -> dict:
    return audit.strict_load(EVIDENCE)


def test_target_artifact_hash_is_frozen() -> None:
    assert audit._sha256_file(TARGET) == audit.EXPECTED_TARGET_SHA256


def test_target_tool_hash_is_frozen() -> None:
    assert audit._sha256_file(audit.TARGET_TOOL) == audit.EXPECTED_TOOL_SHA256


def test_original_target_passes_strict_gate(target: dict) -> None:
    assert audit.validate_target(target) == []


def test_independent_recompute_covers_full_factorial(target: dict) -> None:
    result = audit.recompute_target(target)
    assert result["cases_checked"] == 20
    assert result["periodic_controls_checked"] == 3
    assert result["comparisons_checked"] == 4
    assert result["derived_values_checked"] == 346


def test_independent_recompute_is_within_tolerance(target: dict) -> None:
    result = audit.recompute_target(target)
    assert result["max_relative_error"] <= 1.0e-12
    assert result["max_absolute_error"] <= 1.0e-15


def test_committed_recompute_matches_fresh_recompute(target: dict, evidence: dict) -> None:
    assert evidence["independent_recompute"] == audit.recompute_target(target)


@pytest.mark.parametrize("name", [row[0] for row in audit.MUTATIONS])
def test_each_predeclared_mutation_is_rejected(name: str, target: dict) -> None:
    mutated = audit.apply_mutation(target, name)
    failures = audit.validate_target(mutated)
    assert failures
    assert all("binding" in failure or "mass" in failure for failure in failures)


def test_apply_mutation_does_not_mutate_input(target: dict) -> None:
    original = copy.deepcopy(target)
    audit.apply_mutation(target, audit.MUTATIONS[0][0])
    assert target == original


def test_unknown_mutation_name_is_rejected(target: dict) -> None:
    with pytest.raises(KeyError):
        audit.apply_mutation(target, "not_a_mutation")


def test_committed_campaign_has_twelve_classes(evidence: dict) -> None:
    rows = evidence["mutation_campaign"]
    assert len(rows) == 12
    assert {row["mutation"] for row in rows} == {row[0] for row in audit.MUTATIONS}


def test_committed_campaign_reproduces_twelve_false_accepts(evidence: dict) -> None:
    rows = evidence["mutation_campaign"]
    assert all(row["x110_check_rc"] == 0 for row in rows)
    assert all(row["x110_check_accepted"] is True for row in rows)
    assert all(row["x179_strict_accepted"] is False for row in rows)
    assert all(row["x179_rejection_reason"] for row in rows)


def test_committed_campaign_summary_is_exact(evidence: dict) -> None:
    assert evidence["summary"] == {
        "mutation_classes": 12,
        "x110_mutations_accepted": 12,
        "x179_mutations_rejected": 12,
        "legal_controls": 4,
        "legal_controls_accepted": 4,
        "original_strict_accepted": True,
        "prediction_confirmed": True,
    }


def test_legal_controls_are_all_accepted(evidence: dict) -> None:
    rows = evidence["controls"]
    assert len(rows) == 4
    assert all(row["x110_check_rc"] == 0 for row in rows)
    assert all(row["x179_strict_accepted"] is True for row in rows)


def test_reversed_cases_are_semantically_legal(target: dict) -> None:
    control = copy.deepcopy(target)
    control["cases"].reverse()
    assert audit.validate_target(control) == []


def test_reversed_comparisons_are_semantically_legal(target: dict) -> None:
    control = copy.deepcopy(target)
    control["comparisons"].reverse()
    assert audit.validate_target(control) == []


def test_rejection_reasons_are_specific(evidence: dict) -> None:
    rows = {row["mutation"]: row for row in evidence["mutation_campaign"]}
    assert "root_mass_delta" in rows["case_initial_mass_rebind"]["x179_rejection_reason"]
    assert "root_mass_delta" in rows["case_final_mass_rebind"]["x179_rejection_reason"]
    assert "coarse_advance_mass_delta" in rows["raw_collision_history_rebind"]["x179_rejection_reason"]
    assert "coarse_advance_mass_delta" in rows["raw_stream_history_rebind"]["x179_rejection_reason"]
    assert "restriction_rounding_mass_delta" in rows["raw_restriction_history_rebind"]["x179_rejection_reason"]
    assert "outer_restriction_replacement_mass_delta" in rows["raw_replacement_history_rebind"]["x179_rejection_reason"]
    assert "outer_reflux_mass_delta" in rows["raw_reflux_history_rebind"]["x179_rejection_reason"]
    assert "reflux_mass_residual_sum" in rows["raw_residual_history_rebind"]["x179_rejection_reason"]
    assert "baseline_drift_rel" in rows["comparison_baseline_rebind"]["x179_rejection_reason"]
    assert "collision_fp64_drift_rel" in rows["comparison_collision_drift_rebind"]["x179_rejection_reason"]
    assert "max_mass_drift_rel" in rows["periodic_history_rebind"]["x179_rejection_reason"]
    assert "mass_drift_rel" in rows["periodic_final_mass_rebind"]["x179_rejection_reason"]


def test_markdown_is_reproducible(evidence: dict) -> None:
    assert MARKDOWN.read_text(encoding="utf-8") == audit.render_markdown(evidence)


def test_markdown_contains_key_numbers_and_disposition(evidence: dict) -> None:
    text = audit.render_markdown(evidence)
    assert "12/12" in text
    assert "4/4" in text
    assert f"{evidence['independent_recompute']['max_relative_error']:.3e}" in text
    assert "请求修改 X110 证据门" in text
    assert "待独立复核" in text


def test_prereg_hash_is_bound(evidence: dict) -> None:
    assert re.fullmatch(r"[0-9a-f]{64}", evidence["prereg_sha256"])


def test_resources_record_no_solver_or_remote_work(evidence: dict) -> None:
    assert evidence["resources"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_disposition_requests_evidence_gate_changes(evidence: dict) -> None:
    assert evidence["disposition"] == "REQUEST_CHANGES_TO_EVIDENCE_GATE"
    assert evidence["summary"]["prediction_confirmed"] is True


def test_overstated_claims_are_bounded(evidence: dict) -> None:
    assert "not the untouched X110 numerical result" in evidence["overstated_claims"]
    assert "No SUBOFF C_T" in evidence["overstated_claims"]


def test_serialized_evidence_contains_no_nonfinite_values(evidence: dict) -> None:
    text = json.dumps(evidence, allow_nan=False)
    assert "NaN" not in text
    assert "Infinity" not in text


def test_strict_loader_accepts_canonical_json(target: dict) -> None:
    text = json.dumps(target, ensure_ascii=False, sort_keys=True, allow_nan=False)
    assert audit.strict_load_text(text) == target


def test_strict_loader_rejects_duplicate_keys() -> None:
    with pytest.raises(audit.AuditError, match="duplicate JSON key"):
        audit.strict_load_text('{"a": 1, "a": 2}')


def test_strict_loader_rejects_nonfinite_constant() -> None:
    with pytest.raises(audit.AuditError, match="non-finite JSON constant"):
        audit.strict_load_text('{"a": NaN}')


def test_strict_loader_rejects_invalid_json() -> None:
    with pytest.raises(audit.AuditError, match="invalid JSON"):
        audit.strict_load_text('{"a":')


def test_finite_number_rejects_bool() -> None:
    assert audit._finite_number(True) is False
    assert audit._finite_number(1) is True
    assert audit._finite_number(math.nan) is False


def test_extra_top_level_key_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["unexpected"] = 1
    assert "key set drift" in audit.validate_target(mutated)[0]


def test_missing_case_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["cases"].pop()
    assert audit.validate_target(mutated)


def test_duplicate_case_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["cases"].append(copy.deepcopy(mutated["cases"][0]))
    assert audit.validate_target(mutated)


def test_duplicate_comparison_level_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["comparisons"][1]["levels"] = mutated["comparisons"][0]["levels"]
    assert audit.validate_target(mutated)


def test_periodic_history_length_drift_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["periodic_controls"]["float32"]["history"].pop()
    assert audit.validate_target(mutated)


def test_nonfinite_case_history_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["cases"][0]["coarse_collision_delta_history"][0] = math.nan
    assert audit.validate_target(mutated)


def test_settings_drift_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["settings"]["root_size"] = 9
    assert "settings drift" in audit.validate_target(mutated)[0]


def test_tool_hash_drift_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["tool_sha256"] = "0" * 64
    assert "tool hash" in audit.validate_target(mutated)[0]


def test_input_hash_drift_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["input_sha256_fp32"] = "0" * 64
    assert "input hash" in audit.validate_target(mutated)[0]


def test_code_commit_drift_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["code_commit"] = "0" * 40
    assert "code commit" in audit.validate_target(mutated)[0]


def test_embedded_validation_drift_is_rejected(target: dict) -> None:
    mutated = copy.deepcopy(target)
    mutated["validation"]["status"] = "FAIL"
    assert "embedded validation" in audit.validate_target(mutated)[0]


def test_cli_check_passes() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--check",
            "--output",
            str(EVIDENCE),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    payload = json.loads(completed.stdout)
    assert payload == {"status": "PASS", "failures": []}
