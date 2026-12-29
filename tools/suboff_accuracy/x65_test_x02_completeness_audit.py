"""Tests for the independent X65 audit of the X02 literature table."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x65_x02_completeness_audit as x65

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def table():
    return json.loads((ROOT / x65.X02_TABLE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def evidence():
    return x65.build_evidence()


def test_real_x02_table_is_semantically_valid(table):
    assert x65.validate_table(table, ROOT) == []


def test_scan_meets_declared_corpus_contract(evidence):
    summary = evidence["corpus_scan"]["summary"]
    assert summary["files_scanned"] >= 300
    assert summary["files_parse_failed"] == 0
    assert summary["scalar_candidates"] >= 900
    assert summary["positive_simulation_candidates"] >= 700
    assert summary["x02_covered_pointers"] == 26


def test_all_x02_rows_are_covered_by_scan(evidence):
    candidates = evidence["corpus_scan"]["candidates"]
    covered = {(item["path"], item["pointer"]) for item in candidates if item["covered_by_x02"]}
    table = json.loads((ROOT / x65.X02_TABLE).read_text(encoding="utf-8"))
    expected = {(row["source"]["path"], row["source"]["pointer"]) for row in table["simulation_rows"]}
    assert covered == expected


def test_result_like_omissions_are_material_and_reproducible(evidence):
    summary = evidence["corpus_scan"]["summary"]
    assert summary["primary_result_like_pointers"] >= 60
    assert summary["primary_result_like_files"] >= 15
    assert summary["omitted_pointers"] >= 700
    assert summary["omitted_source_files"] >= 70
    assert summary["same_file_duplicate_values"] >= 1


def test_omitted_primary_files_have_resolvable_pointers(evidence):
    for item in evidence["corpus_scan"]["omitted_primary_result_files"]:
        data = json.loads((ROOT / item["path"]).read_text(encoding="utf-8"))
        for candidate in item["pointers"]:
            assert x65._resolve_pointer(data, candidate["pointer"]) == candidate["value"]


def test_nan_stationarity_false_pass_is_reproduced(evidence):
    probe = evidence["x02_stationarity_defect_reproduction"]["nan_stationarity"]
    assert probe["status"] == "定常"
    assert probe["failed_checks"] == []
    assert probe["missing_checks"] == []
    assert probe["gate_eligible_after_finalize"] is True


def test_boolean_stationarity_false_pass_is_reproduced(evidence):
    probe = evidence["x02_stationarity_defect_reproduction"]["boolean_stationarity"]
    assert probe["status"] == "定常"
    assert probe["failed_checks"] == []
    assert probe["missing_checks"] == []


def test_validator_rejects_negative_ct(table):
    mutated = copy.deepcopy(table)
    mutated["simulation_rows"][0]["C_T"] = -0.001
    findings = x65.validate_table(mutated, ROOT)
    assert any(item["check_id"] == "rows.ct" for item in findings)


def test_validator_rejects_boolean_ct(table):
    mutated = copy.deepcopy(table)
    mutated["simulation_rows"][0]["C_T"] = True
    findings = x65.validate_table(mutated, ROOT)
    assert any(item["check_id"] == "rows.ct" for item in findings)


def test_validator_rejects_source_traversal(table):
    mutated = copy.deepcopy(table)
    mutated["simulation_rows"][0]["source"]["path"] = "../outside.json"
    findings = x65.validate_table(mutated, ROOT)
    assert any(item["check_id"] == "rows.source_path" for item in findings)


def test_mutation_audit_is_complete_and_fail_closed(evidence):
    audit = evidence["mutation_audit"]
    assert audit["n_mutations"] == 24
    assert audit["n_rejected"] == 24
    assert audit["n_setup_errors"] == 0
    assert audit["n_validator_errors"] == 0
    assert all(item["rejected"] for item in audit["results"])


@pytest.mark.parametrize("mutation_id,description,mutate", x65.MUTATIONS, ids=[item[0] for item in x65.MUTATIONS])
def test_each_predeclared_mutation_is_rejected(table, mutation_id, description, mutate):
    mutated = copy.deepcopy(table)
    mutate(mutated)
    findings = x65.validate_table(mutated, ROOT)
    assert findings, mutation_id


def test_committed_artifacts_match_deterministic_render(evidence):
    assert (ROOT / x65.DEFAULT_OUTPUT).read_text(encoding="utf-8") == x65.render_json(evidence)
    assert (ROOT / x65.DEFAULT_MARKDOWN).read_text(encoding="utf-8") == x65.render_md(evidence)


def test_evidence_json_is_standard_and_finite(evidence):
    text = x65.render_json(evidence)
    parsed = json.loads(text)
    assert x65._walk_nonfinite(parsed) == []
    assert parsed["schema"] == x65.SCHEMA


def test_validator_fail_closed_on_malformed_row_id(table):
    mutated = copy.deepcopy(table)
    mutated["simulation_rows"][0]["row_id"] = "malformed"
    findings = x65.validate_table(mutated, ROOT)
    assert findings
    assert any(item["check_id"] == "hazards.discrepancy_rows" for item in findings)


def test_validator_fail_closed_on_missing_relative_error(table):
    mutated = copy.deepcopy(table)
    del mutated["simulation_rows"][0]["rel_err_pct"]
    findings = x65.validate_table(mutated, ROOT)
    assert any(item["check_id"] == "rows.rel_err" for item in findings)


def test_validator_fail_closed_on_unhashable_source_path(table):
    mutated = copy.deepcopy(table)
    mutated["simulation_rows"][0]["source"]["path"] = ["not", "a", "path"]
    mutated["sources"][0]["path"] = ["not", "a", "path"]
    findings = x65.validate_table(mutated, ROOT)
    assert any(item["check_id"] == "rows.source_path" for item in findings)


def test_unmodified_x02_checker_rejects_all_mutated_artifacts(evidence):
    checker = evidence["x02_checker_mutation_comparison"]
    assert checker["n_mutations"] == 24
    assert checker["n_rejected"] == 24
    assert all(item["x02_check_rc"] != 0 for item in checker["results"])
