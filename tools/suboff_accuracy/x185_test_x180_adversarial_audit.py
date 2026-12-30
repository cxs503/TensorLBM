"""Invariant and adversarial regression tests for the X185 audit gate."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools/suboff_accuracy/x185_x180_adversarial_audit.py"
JSON_PATH = ROOT / "docs/suboff_accuracy/X185_x180_adversarial_audit.json"
MD_PATH = ROOT / "docs/suboff_accuracy/X185_x180_adversarial_audit.md"


def _load_tool():
    spec = importlib.util.spec_from_file_location("x185_tested_tool", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tool():
    return _load_tool()


@pytest.fixture(scope="module")
def payload(tool):
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def context(tool):
    x143 = tool._load_module(ROOT, "x185_test_x143", tool.X143_PATH)
    anchor = tool._canonical_anchor(ROOT)
    specs = {spec["id"]: spec for spec in tool._mutation_specs(ROOT, anchor, x143)}
    return x143, anchor, specs


def _mutated_payload(tool, context, mutation_id):
    x143, anchor, specs = context
    payload = tool._base_payload(ROOT, anchor, x143)
    specs[mutation_id]["mutate"](payload)
    return payload


def test_reviewed_commit_and_schema(payload):
    assert payload["schema"] == "suboff-x180-adversarial-audit/v1"
    assert payload["tool"] == "X185"
    assert payload["target"] == "X180"
    assert payload["reviewed_commit"] == "999ccd261932333ab622ad04b40e2a8d5761ee89"


def test_all_declared_invariants_hold(payload):
    assert payload["invariants"] == {
        "all_16_correct": True,
        "all_16_strict_mutations_rejected": True,
        "all_16_x180_false_accepts_reproduced": True,
        "all_8_legal_controls_accepted": True,
        "canonical_archive_accepted": True,
        "independent_recompute_exact": True,
    }


def test_no_physical_accuracy_claim(payload):
    assert payload["cfd_validation"] is False
    assert payload["physical_C_T_accuracy_evaluated"] is False
    assert "physical C_T accuracy or stationarity" in payload["checks_not_run"]
    assert any("No archived or synthetic candidate" in item for item in payload["overstated_claims_avoided"])


def test_source_hashes_match(tool, payload):
    for relative, expected in payload["source_sha256"].items():
        assert tool._sha256(ROOT / relative) == expected


def test_canonical_archive_is_accepted_without_candidates(payload):
    canonical = payload["canonical"]
    assert canonical["n_rows"] == 5
    assert canonical["accepted"] is True
    assert canonical["strict"]["eligible_count"] == 0
    assert canonical["strict"]["selected_id"] is None
    assert canonical["strict"]["group_count"] == 0


def test_independent_recompute_is_exact(payload):
    independent = payload["independent_recompute"]
    assert independent["all_exact"] is True
    assert independent["target_anchor_max_rel_diff"] == 0.0
    assert independent["budget_identity_max_rel_diff"] == 0.0
    assert independent["independent_mutation_predicate_matches"] == 16
    assert independent["strict_status_exact_matches"] == 16
    assert independent["max_relative_diff"] == 0.0


def test_check_evidence(tool):
    ok, rebuilt = tool.check_evidence(ROOT, JSON_PATH, MD_PATH)
    assert ok is True
    assert rebuilt["invariants"]["all_16_correct"] is True


def test_selftest(tool, capsys):
    assert tool.main(["--repo", str(ROOT), "--selftest"]) == 0
    assert "X185 SELFTEST PASS" in capsys.readouterr().out


@pytest.mark.parametrize("mutation_id", [f"M{index:02d}" for index in range(1, 17)])
def test_each_predeclared_mutation_is_reproduced(payload, mutation_id):
    row = next(item for item in payload["mutations"]["rows"] if item["id"] == mutation_id)
    assert row["expected_x180"] == "FALSE_ACCEPT"
    assert row["x180_false_accept"] is True
    assert row["strict_ok"] is True
    assert row["independent_predicate"] is True
    assert row["correct"] is True


@pytest.mark.parametrize("control_id", [f"L{index:02d}" for index in range(1, 9)])
def test_each_legal_control_is_accepted(payload, control_id):
    row = next(item for item in payload["legal_controls"]["rows"] if item["id"] == control_id)
    assert row["expected"] == "ELIGIBLE"
    assert row["accepted"] is True
    assert row["observation"]["eligible_count"] == 1
    assert row["observation"]["selected_id"] is not None


def test_m01_consistent_target_re_rebinding_is_rejected(tool, context):
    mutated = _mutated_payload(tool, context, "M01")
    with pytest.raises(ValueError, match="target_anchor differs"):
        tool.strict_repair_payload(ROOT, mutated)


def test_m02_target_ct_change_is_rejected(tool, context):
    mutated = _mutated_payload(tool, context, "M02")
    with pytest.raises(ValueError, match="target_anchor differs"):
        tool.strict_repair_payload(ROOT, mutated)


def test_m03_missing_target_anchor_is_rejected(tool, context):
    mutated = _mutated_payload(tool, context, "M03")
    with pytest.raises(ValueError, match="target_anchor must be an object"):
        tool.strict_repair_payload(ROOT, mutated)


@pytest.mark.parametrize("mutation_id", ["M04", "M05", "M06", "M07", "M08"])
def test_reserved_categorical_values_are_rejected(tool, context, mutation_id):
    mutated = _mutated_payload(tool, context, mutation_id)
    repaired = tool.strict_repair_payload(ROOT, mutated)
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert repaired["evidence_rows"][0]["selection_status"] == "WITHHELD"


def test_extra_mock_coverage_dimension_is_rejected(tool, context):
    mutated = _mutated_payload(tool, context, "M09")
    repaired = tool.strict_repair_payload(ROOT, mutated)
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "coverage turbulence" in repaired["evidence_rows"][0]["selection_reason"]


def test_readme_source_substitution_is_rejected(tool, context):
    mutated = _mutated_payload(tool, context, "M10")
    repaired = tool.strict_repair_payload(ROOT, mutated)
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "allowlist" in repaired["evidence_rows"][0]["selection_reason"]



def test_unregistered_allowed_file_substitution_is_rejected(tool, context):
    x143, anchor, _ = context
    row = x143._valid_row(ROOT)
    substitute = ROOT / "docs/suboff_accuracy/X180_confirm_budget_repair.json"
    row["source_files"] = [{"path": "docs/suboff_accuracy/X180_confirm_budget_repair.json", "sha256": tool._sha256(substitute)}]
    payload = {"target_anchor": copy.deepcopy(anchor), "evidence_rows": [row]}
    repaired = tool.strict_repair_payload(ROOT, payload)
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "registered row manifest" in repaired["evidence_rows"][0]["selection_reason"]

def test_resolved_path_alias_duplicate_is_rejected(tool, context):
    mutated = _mutated_payload(tool, context, "M11")
    repaired = tool.strict_repair_payload(ROOT, mutated)
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "canonical" in repaired["evidence_rows"][0]["selection_reason"]


def test_row_nodes_and_procs_mismatch_is_rejected(tool, context):
    mutated = _mutated_payload(tool, context, "M12")
    repaired = tool.strict_repair_payload(ROOT, mutated)
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "metadata contradicts budget" in repaired["evidence_rows"][0]["selection_reason"]


def test_row_s_per_step_mismatch_is_rejected(tool, context):
    mutated = _mutated_payload(tool, context, "M13")
    repaired = tool.strict_repair_payload(ROOT, mutated)
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "s_per_step metadata contradicts budget" in repaired["evidence_rows"][0]["selection_reason"]


def test_zero_measured_steps_is_rejected(tool, context):
    mutated = _mutated_payload(tool, context, "M16")
    repaired = tool.strict_repair_payload(ROOT, mutated)
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "measured_steps" in repaired["evidence_rows"][0]["selection_reason"]


def test_hardware_classes_are_separate_groups(tool, context):
    mutated = _mutated_payload(tool, context, "M14")
    repaired = tool.strict_repair_payload(ROOT, mutated)
    gate = repaired["selection_gate"]
    assert gate["eligible_count"] == 2
    assert len(gate["comparability_groups"]) == 2
    assert gate["selected_id"] is None
    assert gate["cross_resolution_blocked"] is True


def test_multiple_groups_block_global_selection_even_if_one_is_uncosted(tool, context):
    mutated = _mutated_payload(tool, context, "M15")
    repaired = tool.strict_repair_payload(ROOT, mutated)
    gate = repaired["selection_gate"]
    assert gate["eligible_count"] == 2
    assert len(gate["comparability_groups"]) == 2
    assert gate["selected_id"] is None
    assert gate["cross_resolution_blocked"] is True


def test_valid_control_is_accepted(tool, context):
    x143, anchor, _ = context
    row = x143._valid_row(ROOT)
    payload = {"target_anchor": copy.deepcopy(anchor), "evidence_rows": [row]}
    repaired = tool.strict_repair_payload(ROOT, payload)
    assert repaired["selection_gate"]["eligible_count"] == 1
    assert repaired["selection_gate"]["selected_id"] == row["id"]


def test_budget_identity_max_diff_is_zero(payload):
    assert all(row["budget_identity_max_rel_diff"] == 0.0 for row in payload["mutations"]["rows"])


def test_markdown_contains_key_numbers():
    text = MD_PATH.read_text(encoding="utf-8")
    assert "**16/16**" in text
    assert "**8/8**" in text
    assert "**0.000e+00**" in text
    assert "REQUEST_CHANGES" in text
    assert "待独立复核" in text


def test_no_absolute_container_paths_in_repo_artifacts():
    for path in (TOOL_PATH, JSON_PATH, MD_PATH):
        text = path.read_text(encoding="utf-8")
        assert "/root/" not in text
        assert "lingsheng" not in text.lower()


def test_preregistration_snapshot_precedes_results(payload):
    prereg = payload["prereg"]
    assert prereg["lane"] == "X185"
    assert prereg["kind"] == "audit"
    assert prereg["predicted_x180_false_accepts"] == 16
    assert prereg["predicted_strict_rejections"] == 16
    assert prereg["created_at"].endswith("+00:00")


def test_findings_are_severity_ranked(payload):
    severities = [finding["severity"] for finding in payload["findings"]]
    assert severities == ["high", "high", "high", "high", "medium"]
    assert payload["disposition"] == "REQUEST_CHANGES"


def test_checks_not_run_are_explicit(payload):
    checks = payload["checks_not_run"]
    assert "flow solver execution" in checks
    assert "remote or accelerator jobs" in checks
    assert "independent model or human review" in checks
    assert "concurrency, permissions, rollback, and resource-exhaustion testing" in checks
