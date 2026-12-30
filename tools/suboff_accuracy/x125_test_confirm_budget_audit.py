"""Tests for the X125 adversarial audit of the X119 budget gate."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x125_confirm_budget_audit", ROOT / "tools/suboff_accuracy/x125_confirm_budget_audit.py"
)
assert SPEC.loader is not None
x125 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x125)


@pytest.fixture(scope="module")
def audit() -> dict:
    return x125.build_audit(ROOT)


@pytest.fixture(scope="module")
def x119():
    return x125._load_x119(ROOT)


def test_all_five_evidence_rows_reproduced(audit: dict) -> None:
    assert audit["reproduction"]["all_five_rows_reproduced"] is True
    assert len(audit["reproduction"]["rows"]) == 5


def test_all_four_budget_rows_reproduced(audit: dict) -> None:
    assert audit["reproduction"]["four_budget_rows_reproduced"] is True
    assert sum(1 for row in audit["reproduction"]["rows"] if row["budget_reproduced"]) == 5


def test_overall_relative_difference_within_gate(audit: dict) -> None:
    assert audit["reproduction"]["overall_max_rel_diff"] <= 1e-12
    assert audit["reproduction"]["target_anchor_max_rel_diff"] <= 1e-12


def test_current_zero_eligible_conclusion_reproduced(audit: dict) -> None:
    assert audit["reproduction"]["current_zero_eligible_reproduced"] is True


def test_all_source_hashes_match(audit: dict) -> None:
    assert all(row["source_hashes_match"] for row in audit["reproduction"]["rows"])


def test_reviewed_commit_is_full_identity(audit: dict) -> None:
    assert len(audit["reviewed_commit"]) == 40
    int(audit["reviewed_commit"], 16)


def test_target_last_commit_is_bound(audit: dict) -> None:
    assert len(audit["target_last_commit"]) == 40
    int(audit["target_last_commit"], 16)


def test_raw_evidence_hashes_are_bound(audit: dict) -> None:
    assert "docs/evidence/bench_l2401/node-A.json" in audit["source_sha256"]
    assert "docs/evidence/mn_r3/summary_mnr3a_17.json" in audit["source_sha256"]
    assert "docs/evidence/ad_opt120/timing.json" in audit["source_sha256"]
    assert all(len(value) == 64 for value in audit["source_sha256"].values())


def test_target_anchor_values(audit: dict) -> None:
    target = x125.independent_recompute(ROOT)["target_anchor"]
    assert target["Re"] == pytest.approx(11_647_265.09120281, rel=1e-12)
    assert target["C_T_case_wsa"] == pytest.approx(0.0031420662705313055, rel=1e-12)
    assert target["resistance_n"] == pytest.approx(87.4)


def test_table14_ast_extraction_is_complete(x119) -> None:
    points = x125._table14_points(ROOT / "src/tensorlbm/suboff_reference_data.py")
    assert len(points) == 12
    assert sum(point["hull_type"] == "bare_hull" for point in points) == 6
    assert x119.REQUIRED_SELECTION_DIMENSIONS


@pytest.mark.parametrize(
    "row_id,expected_s,expected_steps",
    [
        ("l240_single_node_six_repeats", 0.615219, 240000),
        ("l240_two_node_carried_over", 0.384829, 240000),
        ("l240_fast_reference_failed_probe", 0.244847, 240000),
        ("l120_ad_timed_loop", 0.437192, 120000),
    ],
)
def test_independent_budget_values(row_id: str, expected_s: float, expected_steps: int) -> None:
    row = x125.independent_recompute(ROOT)["rows"][row_id]
    assert row["s_per_step"] == pytest.approx(expected_s, rel=1e-12)
    assert row["budget"]["steps"] == expected_steps


def test_root_step_pilot_has_no_lattice_budget() -> None:
    row = x125.independent_recompute(ROOT)["rows"]["l90_mixed_precision_pilot"]
    assert row["budget"] is None
    assert row["measured_steps"] == 180


def test_nine_predeclared_probes_present(audit: dict) -> None:
    assert [probe["id"] for probe in audit["probes"]["probes"]] == [
        f"P{i}" for i in range(1, 10)
    ]


@pytest.mark.parametrize("index", range(9))
def test_x119_false_accepts_each_predeclared_case(audit: dict, index: int) -> None:
    assert audit["probes"]["probes"][index]["x119_accepted"] is True


@pytest.mark.parametrize("index", range(9))
def test_strict_reference_rejects_each_predeclared_case(audit: dict, index: int) -> None:
    assert audit["probes"]["probes"][index]["strict_rejected"] is True


def test_false_accept_and_strict_reject_counts(audit: dict) -> None:
    assert audit["probes"]["false_accept_count"] == 9
    assert audit["probes"]["strict_reject_count"] == 9


def test_strict_reference_accepts_valid_minimum_plan(x119) -> None:
    x125.strict_validate_plan(x119.protocol_plan(240.0))


@pytest.mark.parametrize("index", range(5))
def test_strict_reference_rejects_inconsistent_plans(x119, index: int) -> None:
    plan = x119.protocol_plan(240.0)
    if index == 0:
        plan["total_steps"] = 1
    elif index == 1:
        plan["warmup_steps"] = 0
    elif index == 2:
        plan["sample_steps"] = 0
    elif index == 3:
        plan["sample_fraction"] = 1.5
    else:
        plan.pop("steps_per_flow_through")
    with pytest.raises(ValueError):
        x125.strict_validate_plan(plan)


def test_strict_reference_rejects_low_sample_fraction(x119) -> None:
    plan = x119.protocol_plan(240.0)
    plan["sample_fraction"] = 0.1
    with pytest.raises(ValueError, match="sample fraction"):
        x125.strict_validate_plan(plan)


def test_strict_reference_rejects_five_flow_plan(x119) -> None:
    plan = x119.protocol_plan(240.0)
    plan["total_flow_throughs"] = 5.0
    with pytest.raises(ValueError, match="ten total"):
        x125.strict_validate_plan(plan)


def test_strict_reference_rejects_one_flow_warmup(x119) -> None:
    plan = x119.protocol_plan(240.0)
    plan["warmup_flow_throughs"] = 1.0
    with pytest.raises(ValueError, match="warmup"):
        x125.strict_validate_plan(plan)


def test_cross_resolution_selection_reproduced(audit: dict) -> None:
    cross = audit["probes"]["cross_resolution"]
    assert cross["eligible_ids"] == ["eligible_l120", "eligible_l240"]
    assert cross["x119_validated_cheapest"] == "eligible_l120"
    assert cross["x119_selected_L"] == 120.0
    assert cross["cross_resolution_selection_reproduced"] is True


def test_strict_reference_withholds_cross_resolution_choice(audit: dict) -> None:
    cross = audit["probes"]["cross_resolution"]
    assert cross["strict_comparability_groups"] == [
        [120.0, "lattice_step"],
        [240.0, "lattice_step"],
    ]
    assert cross["strict_validated_cheapest"] is None


def test_strict_selection_accepts_valid_lattice_row(x119) -> None:
    target_re = 11_647_265.09120281
    row = x125._synthetic_row(
        x119, row_id="valid", L=240.0, wall_h=20.0, target_re=target_re
    )
    assert x125.strict_selection_status(row, target_re, x119) == "ELIGIBLE"


def test_strict_selection_rejects_root_step(x119) -> None:
    target_re = 11_647_265.09120281
    row = x125._synthetic_row(
        x119,
        row_id="root",
        L=90.0,
        wall_h=1.0,
        target_re=target_re,
        step_semantics="root_step",
    )
    assert x125.strict_selection_status(row, target_re, x119) == "NOT_SUPPORTED"


def test_strict_selection_rejects_null_real_value(x119) -> None:
    target_re = 11_647_265.09120281
    row = x125._synthetic_row(
        x119, row_id="null", L=240.0, wall_h=20.0, target_re=target_re
    )
    row["coverage"]["Ma"]["value"] = None
    assert x125.strict_selection_status(row, target_re, x119) == "WITHHELD"


def test_strict_selection_rejects_source_hash_mismatch(x119) -> None:
    target_re = 11_647_265.09120281
    row = x125._synthetic_row(
        x119, row_id="hash", L=240.0, wall_h=20.0, target_re=target_re
    )
    row["source_hash_match"] = False
    assert x125.strict_selection_status(row, target_re, x119) == "WITHHELD"


def test_strict_selection_rejects_failed_probe(x119) -> None:
    target_re = 11_647_265.09120281
    row = x125._synthetic_row(
        x119, row_id="failed", L=240.0, wall_h=20.0, target_re=target_re
    )
    row["completed_runs"] = 0
    row["rc"] = 255
    assert x125.strict_selection_status(row, target_re, x119) == "WITHHELD"


def test_strict_selection_rejects_re_mismatch(x119) -> None:
    target_re = 11_647_265.09120281
    row = x125._synthetic_row(
        x119, row_id="re", L=240.0, wall_h=20.0, target_re=target_re * 2
    )
    assert x125.strict_selection_status(row, target_re, x119) == "WITHHELD"


def test_strict_selection_rejects_grade_c(x119) -> None:
    target_re = 11_647_265.09120281
    row = x125._synthetic_row(
        x119, row_id="grade", L=240.0, wall_h=20.0, target_re=target_re
    )
    row["budget_grade"] = "C"
    assert x125.strict_selection_status(row, target_re, x119) == "WITHHELD"


def test_hypothesis_supported_and_target_gate_failed(audit: dict) -> None:
    assert audit["hypothesis_supported"] is True
    assert audit["target_gate_pass"] is False


def test_disposition_requests_changes(audit: dict) -> None:
    assert audit["disposition"] == "REQUEST_CHANGES"
    assert len(audit["findings"]) == 5
    assert sum(f["severity"] == "HIGH" and f["blocking"] for f in audit["findings"]) == 4


def test_markdown_contains_key_numbers(audit: dict) -> None:
    text = x125.render_markdown(audit)
    assert "9/9" in text
    assert "eligible_l120" in text
    assert "L=120" in text
    assert "REQUEST_CHANGES" in text


def test_no_site_or_mission_identity_in_render(audit: dict) -> None:
    text = json.dumps(audit, ensure_ascii=False) + x125.render_markdown(audit)
    assert "/root/" not in text
    assert "m36404" not in text
    assert "tp_worker" not in text


def test_evidence_is_strict_json_without_infinity(audit: dict) -> None:
    text = x125._serialize(audit)

    def reject_constant(value: str) -> None:
        raise ValueError(value)

    parsed = json.loads(text, parse_constant=reject_constant)
    assert parsed["tool"] == "X125"


def test_compare_values_detects_material_mismatch() -> None:
    rel, paths = x125._compare_values({"x": 1.0}, {"x": 1.1})
    assert rel > 1e-12
    assert paths == ["x"]


def test_cli_check_reproduces_and_returns_expected_defect_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_path = tmp_path / "audit.json"
    md_path = tmp_path / "audit.md"
    assert x125.main(["--repo", str(ROOT), "--output", str(json_path), "--markdown", str(md_path)]) == 0
    capsys.readouterr()
    assert x125.main(["--repo", str(ROOT), "--output", str(json_path), "--markdown", str(md_path), "--check"]) == 1
    assert "evidence reproduced" in capsys.readouterr().out


def test_cli_check_rejects_tampered_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_path = tmp_path / "audit.json"
    md_path = tmp_path / "audit.md"
    assert x125.main(["--repo", str(ROOT), "--output", str(json_path), "--markdown", str(md_path)]) == 0
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    doc["target_gate_pass"] = True
    json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    capsys.readouterr()
    assert x125.main(["--repo", str(ROOT), "--output", str(json_path), "--markdown", str(md_path), "--check"]) == 1
    assert "differs" in capsys.readouterr().out


def test_deepcopy_does_not_mutate_audit(audit: dict) -> None:
    cloned = copy.deepcopy(audit)
    cloned["probes"]["probes"][0]["x119_accepted"] = False
    assert audit["probes"]["probes"][0]["x119_accepted"] is True


@pytest.mark.parametrize("field,value", [("rc", "0"), ("rc", 0.5), ("completed_runs", True), ("completed_runs", "1")])
def test_strict_selection_rejects_non_integer_run_metadata(x119, field: str, value: object) -> None:
    target_re = 11_647_265.09120281
    row = x125._synthetic_row(
        x119, row_id="bad_metadata", L=240.0, wall_h=20.0, target_re=target_re
    )
    row[field] = value
    assert x125.strict_selection_status(row, target_re, x119) == "WITHHELD"
