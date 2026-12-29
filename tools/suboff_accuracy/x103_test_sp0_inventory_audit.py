from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO / "tools/suboff_accuracy/x103_sp0_inventory_audit.py"
SPEC = importlib.util.spec_from_file_location("x103_sp0_inventory_audit", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
X103 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(X103)


@pytest.fixture(scope="module")
def audit() -> dict:
    return X103.build_audit(REPO)


def test_source_binding_is_complete(audit: dict) -> None:
    binding = audit["source_binding"]
    assert audit["source_commit"] == "57007604ee42"
    assert binding["records_checked"] == 317
    assert binding["sha256_match"] == 317
    assert binding["size_match"] == 317
    assert binding["missing_paths"] == []
    assert binding["mismatches"] == []


def test_scope_reconstruction_is_exact(audit: dict) -> None:
    scope = audit["scope"]
    assert scope["saved_file_count"] == 317
    assert scope["snapshot_expanded_file_count"] == 317
    assert scope["missing_from_inventory"] == []
    assert scope["extra_in_inventory"] == []
    assert scope["category_counts_match"] is True
    assert scope["recomputed_counts_by_type"] == scope["saved_counts_by_type"]


def test_undeclared_scope_pattern_is_isolated(audit: dict) -> None:
    scope = audit["scope"]
    assert scope["undeclared_patterns"] == ["benchmarks/suboff_*/**/*"]
    assert scope["declared_not_implemented"] == []
    assert scope["undeclared_pattern_file_count"] == 39
    assert len(scope["undeclared_pattern_files"]) == 39
    assert all(path.startswith("benchmarks/suboff_") for path in scope["undeclared_pattern_files"])


def test_semantic_mismatch_totals(audit: dict) -> None:
    semantic = audit["semantic"]
    assert semantic["solver_records_checked"] == 4
    assert semantic["solver_records_with_mismatch"] == 4
    assert semantic["field_mismatch_count"] == 16
    assert semantic["fields"] == ["C_T", "C_T_ref", "rel_err", "ci95_pct"]
    assert all(row["mismatch_count"] == 4 for row in semantic["records"])


def test_every_mismatch_is_bound_to_legacy_pointer(audit: dict) -> None:
    for record in audit["semantic"]["records"]:
        assert record["mismatch_count"] == 4
        for mismatch in record["mismatches"]:
            assert mismatch["legacy_source_match"] is True
            assert mismatch["inventory_pointer"] == X103.LEGACY_POINTERS[mismatch["field"]]
            assert mismatch["inventory_value"] != mismatch["authoritative_value"]


def test_s0_a1_exact_counterexample(audit: dict) -> None:
    row = next(r for r in audit["semantic"]["records"] if r["run_id"] == "S0-A1")
    values = {m["field"]: m for m in row["mismatches"]}
    assert values["C_T"]["inventory_value"] == 0.07815020425913304
    assert values["C_T"]["authoritative_value"] == 0.08798992992151564
    assert values["C_T_ref"]["inventory_value"] == 0.003667
    assert values["C_T_ref"]["authoritative_value"] == 0.0031420662705313055
    assert values["rel_err"]["inventory_value"] == 2031.1754638432787
    assert values["rel_err"]["authoritative_value"] == 2700.3842804574915
    assert values["ci95_pct"]["inventory_value"] == 116.60415644082596
    assert values["ci95_pct"]["authoritative_value"] == 32.600038588372186


def test_s0_a5_has_largest_ct_relative_difference(audit: dict) -> None:
    rows = audit["semantic"]["records"]
    ct_rows = [
        (record["run_id"], mismatch["relative_difference"])
        for record in rows
        for mismatch in record["mismatches"]
        if mismatch["field"] == "C_T"
    ]
    assert min(ct_rows, key=lambda item: item[1])[0] == "S0-A5"
    assert abs(min(ct_rows, key=lambda item: item[1])[1] - (-0.45411291)) < 1.0e-8


def test_candidate_duplication_and_conflict(audit: dict) -> None:
    candidates = audit["candidates"]
    assert candidates["rows"] == 11
    assert candidates["unique_run_ids"] == 4
    assert candidates["duplicate_rows"] == 7
    assert candidates["rows_with_semantic_mismatch"] == 4
    assert candidates["rows_matching_authoritative_present_fields"] == 7
    assert candidates["conflicting_duplicate_run_ids"] == ["S0-A1", "S0-A1-G0", "S0-A3", "S0-A5"]
    assert candidates["by_run_id"] == {"S0-A1": 3, "S0-A1-G0": 2, "S0-A3": 3, "S0-A5": 3}
    assert len(candidates["details"]) == 11


def test_verdict_separates_passed_and_failed_checks(audit: dict) -> None:
    assert audit["checks"] == {
        "hash_binding_pass": True,
        "scope_reconstruction_pass": True,
        "scope_metadata_pass": False,
        "semantic_pass": False,
        "candidate_uniqueness_pass": False,
    }
    assert audit["verdict"] == "REQUEST_CHANGES"


def test_strict_comparator_accepts_timestamp_change(audit: dict) -> None:
    changed = copy.deepcopy(audit)
    changed["generated_utc"] = "2000-01-01T00:00:00+00:00"
    X103.strict_compare_reports(changed, audit)


def test_strict_comparator_accepts_key_reordering(audit: dict) -> None:
    def reverse_dicts(value):
        if isinstance(value, dict):
            return {key: reverse_dicts(value[key]) for key in reversed(list(value))}
        if isinstance(value, list):
            return [reverse_dicts(item) for item in value]
        return value

    changed = reverse_dicts(audit)
    X103.strict_compare_reports(changed, audit)


def test_strict_comparator_rejects_missing_timestamp(audit: dict) -> None:
    changed = copy.deepcopy(audit)
    del changed["generated_utc"]
    with pytest.raises(X103.AuditMismatch):
        X103.strict_compare_reports(changed, audit)


def test_glob_translation_does_not_cross_slash_with_single_star() -> None:
    regex = X103._glob_regex("benchmarks/suboff_*")
    assert regex.fullmatch("benchmarks/suboff_fast")
    assert regex.fullmatch("benchmarks/suboff_fast_cpu_node.py")
    assert not regex.fullmatch("benchmarks/suboff_fast/history.json")


def test_glob_translation_supports_recursive_zero_or_more_directories() -> None:
    regex = X103._glob_regex("benchmarks/suboff_*/**/*")
    assert regex.fullmatch("benchmarks/suboff_fast/history.json")
    assert regex.fullmatch("benchmarks/suboff_fast/a/b/history.json")
    assert not regex.fullmatch("benchmarks/suboff_fast.py")


def test_render_contains_key_findings(audit: dict) -> None:
    text = X103.render_md(audit)
    assert "16/16" in text
    assert "7 duplicate candidate rows" in text
    assert "39 files" in text
    assert "request changes" in text
    assert "does not show that its published main-anchor numbers are wrong" in text


def test_cli_check_passes() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = "src:."
    result = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x103_sp0_inventory_audit.py", "--check"],
        cwd=REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "PASS"
    assert payload["field_mismatches"] == 16


MUTATIONS = [
    ("source_commit", lambda d: d.__setitem__("source_commit", "000000000000")),
    ("schema", lambda d: d.__setitem__("schema", "wrong/v1")),
    ("inventory_path", lambda d: d.__setitem__("inventory_path", "wrong.json")),
    ("saved_file_count", lambda d: d["scope"].__setitem__("saved_file_count", 316)),
    ("saved_counts", lambda d: d["scope"]["saved_counts_by_type"].__setitem__("documentation", 163)),
    ("declared_patterns", lambda d: d["scope"]["declared_patterns"].append("extra/*")),
    ("implemented_patterns", lambda d: d["scope"]["implemented_patterns"].pop()),
    ("undeclared_patterns", lambda d: d["scope"].__setitem__("undeclared_patterns", [])),
    ("declared_not_implemented", lambda d: d["scope"].__setitem__("declared_not_implemented", ["extra/*"])),
    ("snapshot_count", lambda d: d["scope"].__setitem__("snapshot_expanded_file_count", 316)),
    ("missing_path", lambda d: d["scope"]["missing_from_inventory"].append("missing.json")),
    ("extra_path", lambda d: d["scope"]["extra_in_inventory"].append("extra.json")),
    ("undeclared_count", lambda d: d["scope"].__setitem__("undeclared_pattern_file_count", 38)),
    ("undeclared_files", lambda d: d["scope"]["undeclared_pattern_files"].pop()),
    ("binding_records", lambda d: d["source_binding"].__setitem__("records_checked", 316)),
    ("binding_sha", lambda d: d["source_binding"].__setitem__("sha256_match", 316)),
    ("binding_size", lambda d: d["source_binding"].__setitem__("size_match", 316)),
    ("binding_missing", lambda d: d["source_binding"]["missing_paths"].append("missing.json")),
    ("binding_mismatch", lambda d: d["source_binding"]["mismatches"].append({"source_path": "x"})),
    ("authoritative_source", lambda d: d["semantic"].__setitem__("authoritative_source", "wrong.json")),
    ("semantic_records", lambda d: d["semantic"].__setitem__("solver_records_checked", 3)),
    ("semantic_bad_records", lambda d: d["semantic"].__setitem__("solver_records_with_mismatch", 3)),
    ("semantic_fields_count", lambda d: d["semantic"].__setitem__("field_mismatch_count", 15)),
    ("semantic_fields", lambda d: d["semantic"]["fields"].reverse()),
    ("record_run_id", lambda d: d["semantic"]["records"][0].__setitem__("run_id", "wrong")),
    ("mismatch_field", lambda d: d["semantic"]["records"][0]["mismatches"][0].__setitem__("field", "wrong")),
    ("mismatch_inventory_value", lambda d: d["semantic"]["records"][0]["mismatches"][0].__setitem__("inventory_value", 0.0)),
    ("mismatch_authoritative_value", lambda d: d["semantic"]["records"][0]["mismatches"][0].__setitem__("authoritative_value", 0.0)),
    ("mismatch_pointer", lambda d: d["semantic"]["records"][0]["mismatches"][0].__setitem__("inventory_pointer", "/wrong")),
    ("candidate_rows", lambda d: d["candidates"].__setitem__("rows", 10)),
    ("candidate_unique", lambda d: d["candidates"].__setitem__("unique_run_ids", 5)),
    ("candidate_duplicates", lambda d: d["candidates"].__setitem__("duplicate_rows", 6)),
    ("candidate_bad_rows", lambda d: d["candidates"].__setitem__("rows_with_semantic_mismatch", 3)),
    ("candidate_good_rows", lambda d: d["candidates"].__setitem__("rows_matching_authoritative_present_fields", 8)),
    ("candidate_conflicts", lambda d: d["candidates"].__setitem__("conflicting_duplicate_run_ids", [])),
    ("candidate_group_count", lambda d: d["candidates"]["by_run_id"].__setitem__("S0-A1", 2)),
    ("candidate_details", lambda d: d["candidates"]["details"].pop()),
    ("hash_check", lambda d: d["checks"].__setitem__("hash_binding_pass", False)),
    ("semantic_check", lambda d: d["checks"].__setitem__("semantic_pass", True)),
    ("verdict", lambda d: d.__setitem__("verdict", "PASS")),
    ("limitations", lambda d: d["limitations"].pop()),
    ("extra_key", lambda d: d.__setitem__("unexpected", True)),
    ("type_change", lambda d: d["scope"].__setitem__("saved_file_count", 317.0)),
]


@pytest.mark.parametrize("name,mutate", MUTATIONS, ids=[item[0] for item in MUTATIONS])
def test_predeclared_evidence_mutations_fail_closed(audit: dict, name: str, mutate) -> None:
    changed = copy.deepcopy(audit)
    mutate(changed)
    with pytest.raises(X103.AuditMismatch):
        X103.strict_compare_reports(changed, audit)


def test_missing_top_level_key_fails_closed(audit: dict) -> None:
    changed = copy.deepcopy(audit)
    del changed["candidates"]
    with pytest.raises(X103.AuditMismatch):
        X103.strict_compare_reports(changed, audit)
