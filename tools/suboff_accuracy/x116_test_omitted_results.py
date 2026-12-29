from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x116_omitted_results.py"
EVIDENCE = ROOT / "docs/suboff_accuracy/X116_omitted_result_closure.json"
MARKDOWN = ROOT / "docs/suboff_accuracy/X116_omitted_result_closure.md"
VERIFICATION = ROOT / "docs/suboff_accuracy/X116_verification.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


x116 = _load("x116_under_test", TOOL)


@pytest.fixture(scope="module")
def evidence():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_scope_matches_predeclared_counts(evidence):
    expected = {
        "n_files": 19,
        "n_pointers": 67,
        "n_unique_run_units": 20,
        "n_run_summary_rows": 20,
        "n_duplicate_archive_summary_rows": 3,
        "n_subwindow_rows": 44,
        "n_cross_file_duplicate_groups": 3,
        "n_within_run_duplicate_groups": 14,
        "n_exact_duplicate_groups": 17,
        "n_unique_numeric_values": 50,
        "n_gate_eligible_rows": 0,
    }
    for key, value in expected.items():
        assert evidence["summary"][key] == value


def test_all_source_hashes_match_x65_snapshot(evidence):
    assert evidence["summary"]["n_x65_hash_matches"] == 19
    assert all(item["x65_hash_match"] for item in evidence["source_files"])
    assert all(item["sha256"] == item["x65_sha256"] for item in evidence["source_files"])


def test_all_pointers_are_independently_bound(evidence):
    assert evidence["summary"]["n_x65_value_matches"] == 67
    for row in evidence["rows"]:
        source = ROOT / row["source"]["path"]
        data = json.loads(source.read_text(encoding="utf-8"))
        value = x116._resolve_pointer(data, row["source"]["pointer"])
        assert value == row["C_T"]
        assert x116._sha256_file(source) == row["source"]["sha256"]
        assert row["x65_value_match"] is True


def test_no_omitted_pointer_was_already_covered_by_x02(evidence):
    assert evidence["summary"]["n_x02_covered_pointers"] == 0
    assert all(row["covered_by_x02"] is False for row in evidence["rows"])


def test_unique_run_stationarity_counts(evidence):
    assert evidence["summary"]["n_stationary_unique_run_units"] == 0
    assert evidence["summary"]["n_withheld_unique_run_units"] == 4
    assert evidence["summary"]["n_not_stationary_unique_run_units"] == 16
    statuses = [row["stationarity"] for row in evidence["unique_run_units"]]
    assert statuses.count("WITHHELD") == 4
    assert statuses.count("未定常") == 16


def test_no_row_is_comparable_or_gate_eligible(evidence):
    assert evidence["summary"]["n_comparable_main_anchor_rows"] == 0
    assert evidence["summary"]["n_gate_eligible_rows"] == 0
    for row in evidence["rows"]:
        assert row["comparable_to_main_anchor"] is False
        assert row["gate_eligible"] is False
        assert row["comparability_reasons"]


def test_subwindows_are_not_independent_runs(evidence):
    subwindows = [row for row in evidence["rows"] if row["record_role"] == "subwindow_diagnostic"]
    assert len(subwindows) == 44
    for row in subwindows:
        assert row["stationarity"]["status"] == "not_applicable_subwindow"
        assert row["gate_eligible"] is False
        assert "record is not the canonical run summary" in row["comparability_reasons"]


def test_duplicate_archive_rows_are_not_canonical(evidence):
    duplicates = [row for row in evidence["rows"] if row["record_role"] == "duplicate_archive_summary"]
    assert len(duplicates) == 3
    for row in duplicates:
        assert row["gate_eligible"] is False
        assert row["canonical_row_id"] != row["row_id"]


def test_duplicate_group_taxonomy(evidence):
    groups = evidence["duplicate_groups"]
    assert sum(group["kind"] == "cross_file_archive_duplicate" for group in groups) == 3
    assert sum(group["kind"] == "within_run_repeated_window" for group in groups) == 14
    for group in groups:
        assert group["n_rows"] == 2
        assert group["canonical_row_id"] in group["row_ids"]
        assert len(group["source_pointers"]) == 2


def test_relative_error_arithmetic_is_exact(evidence):
    gate = evidence["reference"]["gate_C_T"]
    for row in evidence["rows"]:
        expected = (row["C_T"] - gate) / gate * 100.0
        assert row["rel_err_pct"] == expected
        assert row["within_5pct_arithmetic"] == (abs(expected) <= 5.0)
        assert row["within_3pct_arithmetic"] == (abs(expected) <= 3.0)
    assert evidence["summary"]["n_arithmetic_within_5pct"] == 0
    assert evidence["summary"]["n_arithmetic_within_3pct"] == 0


def test_baseline_semantic_validation_passes(evidence):
    assert x116.validate_evidence(evidence, ROOT) == []


def test_validation_ignores_timestamp_and_dictionary_key_order(evidence):
    legal = copy.deepcopy(evidence)
    legal["generated_utc"] = "2000-01-01T00:00:00+00:00"
    legal = dict(reversed(list(legal.items())))
    assert x116.validate_evidence(legal, ROOT) == []


@pytest.mark.parametrize("mutation_id", x116.MUTATION_IDS)
def test_predeclared_mutations_are_rejected_without_crash(evidence, mutation_id):
    mutated = x116.apply_mutation(evidence, mutation_id)
    findings = x116.validate_evidence(mutated, ROOT)
    assert findings, mutation_id
    assert all(item["severity"] == "HIGH" for item in findings)


def test_mutation_audit_summary(evidence):
    audit = x116.run_mutation_audit(evidence, ROOT)
    assert audit["n_cases"] == 22
    assert audit["n_rejected"] == 22
    assert audit["n_crashes"] == 0


def test_cli_check_passes():
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--check"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["n_findings"] == 0
    assert payload["summary"]["n_pointers"] == 67


def test_markdown_contains_machine_summary(evidence):
    text = MARKDOWN.read_text(encoding="utf-8")
    assert "reduce to 20 unique run units" in text
    assert "arithmetic pass count is 0" in text
    assert "No solver step" in text
    assert evidence["summary"]["closest_arithmetic_row"]["row_id"] in text



def test_verification_receipt_is_current_and_complete():
    receipt = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    assert receipt["ok"] is True
    assert receipt["n_semantic_findings"] == 0
    assert receipt["mutation_audit"]["n_cases"] == 22
    assert receipt["mutation_audit"]["n_rejected"] == 22
    assert receipt["mutation_audit"]["n_crashes"] == 0
    reviewed = receipt["reviewed"]
    assert reviewed["tool_sha256"] == x116._sha256_file(TOOL)
    assert reviewed["evidence_sha256"] == x116._sha256_file(EVIDENCE)
    assert reviewed["markdown_sha256"] == x116._sha256_file(MARKDOWN)
    assert reviewed["test_sha256"] == x116._sha256_file(Path(__file__))

def test_strict_json_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x116._load_json_strict(path)


def test_nonfinite_walker_detects_nested_nan():
    found = x116._walk_nonfinite({"a": [1.0, float("nan")]})
    assert len(found) == 1
    assert found[0][0] == "/a/1"
    assert math.isnan(found[0][1])


def test_source_path_traversal_is_rejected():
    with pytest.raises(ValueError, match="escapes repository root"):
        x116._safe_source(ROOT, "../outside.json")
