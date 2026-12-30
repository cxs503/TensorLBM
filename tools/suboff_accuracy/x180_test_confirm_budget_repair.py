"""Invariant and adversarial regression tests for the X180 repair gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x180_confirm_budget_repair.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("x180_confirm_budget_repair", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def tool():
    return _load_tool()


@pytest.fixture(scope="session")
def payload(tool):
    return tool.build_payload(ROOT)


@pytest.fixture(scope="session")
def x143(tool):
    return tool._load_module(ROOT, "x180_test_x143", tool.SOURCE_MODULES[4])


def _set_cost(row: dict, s_per_step: float) -> None:
    budget = row["budget"]
    budget["s_per_step"] = s_per_step
    budget["wall_s"] = s_per_step * budget["steps"]
    budget["wall_h"] = budget["wall_s"] / 3600.0
    budget["node_hours"] = budget["wall_h"] * budget["nodes"]
    budget["rank_hours"] = budget["wall_h"] * budget["procs"]


def test_current_archive_has_five_rows_and_zero_eligible(payload):
    archive = payload["current_archive"]
    assert archive["n_rows"] == 5
    assert archive["status_counts"] == {"ELIGIBLE": 0, "WITHHELD": 4, "NOT_SUPPORTED": 1}
    assert archive["selected_id"] is None


def test_all_declared_invariants_hold(payload):
    assert payload["invariants"] == {
        "all_12_new_mutations_rejected": True,
        "all_63_existing_cases_correct": True,
        "all_8_legal_controls_accepted": True,
        "current_archive_has_no_selected_candidate": True,
        "current_archive_has_zero_eligible": True,
    }


def test_no_physical_accuracy_claim_is_made(payload):
    assert payload["cfd_validation"] is False
    assert payload["physical_C_T_accuracy_evaluated"] is False
    assert "physical C_T accuracy or stationarity" in payload["checks_not_run"]


def test_source_hashes_match_repository(tool, payload):
    assert len(payload["source_sha256"]) == 5
    for relative, digest in payload["source_sha256"].items():
        assert tool._sha256(ROOT / relative) == digest


@pytest.mark.parametrize("family", ["X125", "X135", "X141", "X143"])
def test_existing_replay_family_is_fully_correct(payload, family):
    result = payload["existing_case_replay"]["families"][family]
    assert result["n_cases"] == result["n_correct"]
    assert all(row["correct"] is True for row in result["rows"])
    assert all(row["repair"]["status"] == row["expected"] for row in result["rows"])


def test_existing_replay_totals_and_legacy_false_accepts(payload):
    replay = payload["existing_case_replay"]
    assert replay["n_cases"] == 63
    assert replay["n_correct"] == 63
    assert replay["n_legacy_false_accepts"] == 9


@pytest.mark.parametrize("case_id", [f"L{index:02d}" for index in range(1, 9)])
def test_each_fully_bound_legal_control_is_accepted(payload, case_id):
    row = next(item for item in payload["legal_controls"]["rows"] if item["id"] == case_id)
    assert row["repair"]["status"] == "ELIGIBLE"
    assert row["correct"] is True


@pytest.mark.parametrize("case_id", [f"N{index:02d}" for index in range(1, 13)])
def test_each_new_mutation_is_rejected(payload, case_id):
    row = next(item for item in payload["new_mutations"]["rows"] if item["id"] == case_id)
    assert row["correct"] is True
    assert row["repair"]["status"] in {"WITHHELD", "NOT_SUPPORTED", "REJECTED"}


def test_duplicate_id_mutation_blocks_both_rows(payload):
    row = next(item for item in payload["new_mutations"]["rows"] if item["id"] == "N01")
    assert row["repair"]["status"] == "REJECTED"
    assert row["repair"]["reason"] == "duplicate_row_id"
    assert row["repair"]["detail"] == ["x143_valid_control"]


def test_cross_resolution_mutation_has_two_groups_and_no_global_selection(payload):
    row = next(item for item in payload["new_mutations"]["rows"] if item["id"] == "N02")
    assert row["repair"]["status"] == "REJECTED"
    assert row["repair"]["reason"] == "multiple_comparability_groups"
    assert len(row["repair"]["detail"]) == 2
    assert {group["selected_id"] for group in row["repair"]["detail"]} == {"valid_l120", "valid_l240"}


def test_valid_row_is_eligible(tool, x143):
    row = x143._valid_row(ROOT)
    assert tool.selection_status(row, float(x143.TARGET_RE), ROOT) == "ELIGIBLE"


def test_missing_protocol_plan_is_withheld(tool, x143):
    row = x143._valid_row(ROOT)
    row.pop("protocol_plan")
    assert tool.selection_status(row, float(x143.TARGET_RE), ROOT) == "WITHHELD"


def test_repair_does_not_mutate_input_payload(tool, x143):
    row = x143._valid_row(ROOT)
    source = {"target_anchor": {"Re": float(x143.TARGET_RE)}, "evidence_rows": [row]}
    before = copy.deepcopy(source)
    repaired = tool.repair_payload(ROOT, source)
    assert source == before
    assert repaired is not source
    assert repaired["evidence_rows"][0]["selection_status"] == "ELIGIBLE"


def test_single_comparable_group_selects_cheapest(tool, x143):
    first = x143._valid_row(ROOT)
    first["id"] = "expensive"
    second = x143._valid_row(ROOT)
    second["id"] = "cheap"
    _set_cost(second, 0.2)
    payload = tool.repair_payload(
        ROOT,
        {"target_anchor": {"Re": float(x143.TARGET_RE)}, "evidence_rows": [first, second]},
    )
    assert payload["selection_gate"]["eligible_count"] == 2
    assert payload["selection_gate"]["selected_id"] == "cheap"
    assert payload["selection_gate"]["cross_resolution_blocked"] is False


def test_equal_cost_tie_is_ambiguous(tool, x143):
    first = x143._valid_row(ROOT)
    first["id"] = "tie_a"
    second = x143._valid_row(ROOT)
    second["id"] = "tie_b"
    payload = tool.repair_payload(
        ROOT,
        {"target_anchor": {"Re": float(x143.TARGET_RE)}, "evidence_rows": [first, second]},
    )
    assert payload["selection_gate"]["selected_id"] is None
    assert len(payload["selection_gate"]["ambiguous_groups"]) == 1


def test_non_object_row_rejects_whole_catalog(tool, x143):
    row = x143._valid_row(ROOT)
    with pytest.raises(ValueError, match="evidence_rows entries must be objects"):
        tool.repair_payload(
            ROOT,
            {"target_anchor": {"Re": float(x143.TARGET_RE)}, "evidence_rows": [row, None]},
        )


def test_missing_evidence_rows_is_rejected(tool):
    with pytest.raises(ValueError, match="evidence_rows"):
        tool.repair_payload(ROOT, {"target_anchor": {"Re": tool.TARGET_RE}})


@pytest.mark.parametrize(
    "L, expected_nx, expected_ftt",
    [(0.3, 2, 34), (240.0, 1440, 24000), (240.1, 1441, 24017)],
)
def test_grid_flow_through_uses_rounded_streamwise_cells(tool, L, expected_nx, expected_ftt):
    assert tool.production_grid_shape(L)[2] == expected_nx
    assert tool.grid_flow_through_steps(L) == expected_ftt


def test_continuous_length_flow_through_plan_is_rejected(tool, x143):
    row = x143._valid_row(ROOT)
    plan = x143._make_plan(0.3, ftt_mode="x141")
    x143._set_plan(row, plan)
    assert tool.selection_status(row, float(x143.TARGET_RE), ROOT) == "WITHHELD"


@pytest.mark.parametrize("value", [-0.1, 0.25, 1.0, math.nan, math.inf, True])
def test_invalid_mach_values_are_rejected(tool, x143, value):
    row = x143._valid_row(ROOT)
    row["coverage"]["Ma"]["value"] = value
    assert tool.selection_status(row, float(x143.TARGET_RE), ROOT) == "WITHHELD"


@pytest.mark.parametrize("value", [0.0, 0.19, 1.01, math.nan, True])
def test_invalid_sample_fractions_are_rejected(tool, x143, value):
    row = x143._valid_row(ROOT)
    row["protocol_plan"]["sample_fraction"] = value
    assert tool.selection_status(row, float(x143.TARGET_RE), ROOT) == "WITHHELD"


@pytest.mark.parametrize(
    "mutation",
    [
        lambda b: b.update(nodes=None),
        lambda b: b.update(node_hours=None),
        lambda b: b.update(nodes=0),
        lambda b: b.update(procs=None),
        lambda b: b.update(rank_hours=None),
        lambda b: b.update(procs=True),
    ],
)
def test_invalid_budget_count_cost_pairings_are_rejected(tool, x143, mutation):
    row = x143._valid_row(ROOT)
    mutation(row["budget"])
    assert tool.selection_status(row, float(x143.TARGET_RE), ROOT) == "WITHHELD"


def test_source_symlink_escape_is_rejected(tool, x143, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    inside = repo / "inside.json"
    inside.write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (repo / "escape.json").symlink_to(outside)
    row = x143._valid_row(ROOT)
    row["source_files"] = [{"path": "escape.json", "sha256": tool._sha256(inside)}]
    with pytest.raises(ValueError, match="escapes the repository"):
        tool.validate_sources(row, repo)


def test_check_evidence_matches_committed_artifacts(tool):
    ok, rebuilt = tool.check_evidence(ROOT)
    assert ok is True
    assert rebuilt["invariants"]["all_63_existing_cases_correct"] is True


def test_json_artifact_is_strict_and_finite(payload):
    text = json.dumps(payload, allow_nan=False, sort_keys=True)
    assert "NaN" not in text
    assert "Infinity" not in text
