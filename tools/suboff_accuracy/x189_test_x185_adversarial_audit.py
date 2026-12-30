"""Regression tests for the X189 adversarial audit of X185."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools/suboff_accuracy/x189_x185_adversarial_audit.py"
JSON_PATH = ROOT / "docs/suboff_accuracy/X189_x185_adversarial_audit.json"
MD_PATH = ROOT / "docs/suboff_accuracy/X189_x185_adversarial_audit.md"


def _load_tool():
    spec = importlib.util.spec_from_file_location("x189_test_module", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tool():
    return _load_tool()


@pytest.fixture(scope="module")
def payload(tool):
    return tool.build_payload(ROOT)


@pytest.fixture(scope="module")
def context(tool):
    x143 = tool._load_module(ROOT, "x189_test_x143", tool.X143_PATH)
    anchor = tool._independent_anchor(ROOT)
    return tool, x143, anchor


def _mutated_payload(context, mutation_id):
    tool, x143, anchor = context
    spec = next(item for item in tool._mutation_specs() if item["id"] == mutation_id)
    payload = tool._base_payload(ROOT, anchor, x143)
    spec["mutate"](payload)
    return payload


def test_all_invariants_hold(payload):
    assert payload["invariants"] == {
        "all_10_x185_false_accepts_reproduced": True,
        "all_10_x189_mutations_rejected": True,
        "all_10_correct": True,
        "canonical_archive_accepted": True,
        "all_8_legal_controls_accepted": True,
        "independent_recompute_exact": True,
    }


def test_reviewed_commit_and_scope_are_frozen(payload):
    assert payload["reviewed_commit"] == "abf6d81686afc46c70ba8869c0e942e500c126a2"
    assert payload["cfd_validation"] is False
    assert payload["physical_C_T_accuracy_evaluated"] is False
    assert payload["disposition"] == "REQUEST_CHANGES"


def test_independent_recompute_is_exact(payload):
    independent = payload["independent_recompute"]
    assert independent["all_exact"] is True
    assert independent["archived_anchor_max_rel_diff"] == 0.0
    assert independent["budget_identity_max_rel_diff"] == 0.0
    assert independent["independent_mutation_predicate_matches"] == 10
    assert independent["strict_status_exact_matches"] == 10
    assert independent["max_relative_diff"] == 0.0


def test_canonical_archive_has_no_eligible_candidate(payload):
    canonical = payload["canonical"]
    assert canonical["accepted"] is True
    assert canonical["x189"]["eligible_count"] == 0
    assert canonical["x189"]["selected_id"] is None
    assert canonical["x189"]["group_count"] == 0


@pytest.mark.parametrize("mutation_id", [f"M{index:02d}" for index in range(1, 11)])
def test_each_predeclared_mutation_is_reproduced(payload, mutation_id):
    row = next(item for item in payload["mutations"]["rows"] if item["id"] == mutation_id)
    assert row["expected_x185"] == "FALSE_ACCEPT"
    assert row["x185_false_accept"] is True
    assert row["x185"]["selected_id"] is not None
    assert row["strict_rejected"] is True
    assert row["x189"]["selected_id"] is None
    assert row["independent_predicate"] is True
    assert row["correct"] is True


@pytest.mark.parametrize("control_id", [f"L{index:02d}" for index in range(1, 9)])
def test_each_legal_control_remains_accepted(payload, control_id):
    row = next(item for item in payload["legal_controls"]["rows"] if item["id"] == control_id)
    assert row["expected"] == "ELIGIBLE"
    assert row["accepted"] is True
    assert row["x189"]["eligible_count"] == 1
    assert row["x189"]["selected_id"] is not None


def test_unregistered_row_id_is_rejected(tool, context):
    repaired = tool.strict_repair_payload(ROOT, _mutated_payload(context, "M01"))
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "not registered" in repaired["evidence_rows"][0]["selection_reason"]


@pytest.mark.parametrize("mutation_id", ["M02", "M03"])
def test_extra_coverage_semantics_are_rejected(tool, context, mutation_id):
    repaired = tool.strict_repair_payload(ROOT, _mutated_payload(context, mutation_id))
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "coverage turbulence" in repaired["evidence_rows"][0]["selection_reason"]


def test_measured_steps_must_match_budget(tool, context):
    repaired = tool.strict_repair_payload(ROOT, _mutated_payload(context, "M04"))
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "measured_steps differs" in repaired["evidence_rows"][0]["selection_reason"]


def test_repeat_count_must_match_completed_runs(tool, context):
    repaired = tool.strict_repair_payload(ROOT, _mutated_payload(context, "M05"))
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "n_repeats differs" in repaired["evidence_rows"][0]["selection_reason"]


def test_reserved_hardware_label_is_rejected(tool, context):
    repaired = tool.strict_repair_payload(ROOT, _mutated_payload(context, "M06"))
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "hardware_class" in repaired["evidence_rows"][0]["selection_reason"]


def test_unregistered_plan_field_is_rejected(tool, context):
    repaired = tool.strict_repair_payload(ROOT, _mutated_payload(context, "M07"))
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "protocol_plan contains unregistered fields" in repaired["evidence_rows"][0]["selection_reason"]


def test_false_reviewed_commit_is_rejected(tool, context):
    with pytest.raises(ValueError, match="reviewed_commit differs"):
        tool.strict_repair_payload(ROOT, _mutated_payload(context, "M08"))


def test_unregistered_coverage_item_field_is_rejected(tool, context):
    repaired = tool.strict_repair_payload(ROOT, _mutated_payload(context, "M09"))
    assert repaired["selection_gate"]["eligible_count"] == 0
    assert "exactly status and value" in repaired["evidence_rows"][0]["selection_reason"]


def test_incomplete_same_group_cost_blocks_selection(tool, context):
    repaired = tool.strict_repair_payload(ROOT, _mutated_payload(context, "M10"))
    gate = repaired["selection_gate"]
    assert gate["eligible_count"] == 2
    assert gate["selected_id"] is None
    assert len(gate["incomplete_cost_groups"]) == 1
    assert gate["incomplete_cost_groups"][0] in {item["key"] for item in gate["comparability_groups"]}


def test_target_observation_records_exact_row_reasons(payload):
    for row in payload["mutations"]["rows"]:
        assert row["x185"]["exception"] is None
        assert row["x185"]["eligible_count"] >= 1
        assert row["x185"]["selected_id"] is not None


def test_check_evidence(tool):
    ok, rebuilt = tool.check_evidence(ROOT, JSON_PATH, MD_PATH)
    assert ok is True
    assert rebuilt["invariants"]["all_10_correct"] is True


def test_selftest(tool, capsys):
    assert tool.main(["--repo", str(ROOT), "--selftest"]) == 0
    assert "X189 SELFTEST PASS" in capsys.readouterr().out


def test_payload_is_not_mutated_by_strict_gate(tool, context):
    mutated = _mutated_payload(context, "M04")
    before = copy.deepcopy(mutated)
    tool.strict_repair_payload(ROOT, mutated)
    assert mutated == before
