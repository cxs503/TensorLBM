from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools/suboff_accuracy/x139_x136_adversarial_audit.py"
SPEC = importlib.util.spec_from_file_location("x139_under_test", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x139 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x139)


@pytest.fixture(scope="module")
def audit() -> dict:
    return x139.build_audit()


@pytest.fixture(scope="module")
def mutation_rows(audit: dict) -> dict[str, dict]:
    return {row["name"]: row for row in audit["mutations"]}


@pytest.fixture()
def clean_repo(tmp_path: Path) -> Path:
    return x139.x136.make_clean_repo(tmp_path / "repo")


@pytest.mark.parametrize("name", x139.MUTATION_NAMES)
def test_target_false_accepts_and_strict_reference_rejects(
    name: str, mutation_rows: dict[str, dict]
) -> None:
    row = mutation_rows[name]
    assert row["x136_accepted"] is True
    assert row["x136_error_count"] == 0
    assert row["x139_rejected"] is True
    assert row["x139_error_count"] >= 1


def test_baseline_reproduction_is_complete(audit: dict) -> None:
    summary = audit["summary"]
    assert summary["n_baseline_source_files"] == 89
    assert summary["n_baseline_hash_matches"] == 89
    assert summary["n_baseline_rows"] == 94
    assert summary["n_baseline_row_matches"] == 94
    assert summary["n_baseline_independent_row_matches"] == 94
    assert summary["max_baseline_relative_error"] == 0.0
    assert summary["max_baseline_independent_relative_error"] <= 1.0e-12
    assert summary["baseline_pass"] is True


def test_clean_and_valid_run_controls_pass(audit: dict) -> None:
    controls = audit["clean_control"]
    assert controls["clean_rows"] == 2
    assert controls["clean_x136_repo_errors"] == []
    assert controls["clean_x139_repo_errors"] == []
    assert controls["clean_x136_bundle_errors"] == []
    assert controls["clean_x139_bundle_errors"] == []
    assert controls["valid_solver_run_x136_errors"] == []
    assert controls["valid_solver_run_x139_errors"] == []
    assert controls["pass"] is True


def test_summary_records_all_false_accepts_and_strict_rejections(audit: dict) -> None:
    summary = audit["summary"]
    assert summary["n_mutations"] == 31
    assert summary["n_x136_false_accepts"] == 31
    assert summary["n_x139_strict_rejections"] == 31
    assert summary["target_gate_pass"] is False
    assert summary["strict_reference_pass"] is True
    assert summary["clean_control_pass"] is True


def test_findings_are_blocking_and_evidence_bound(audit: dict) -> None:
    assert len(audit["findings"]) == 4
    assert all(item["blocking"] is True for item in audit["findings"])
    names = {row["name"] for row in audit["mutations"]}
    for finding in audit["findings"]:
        assert set(finding["evidence"]) <= names
        assert finding["evidence"]


def test_target_identity_is_bound(audit: dict) -> None:
    target = audit["target"]
    assert len(target["commit"]) == 40
    int(target["commit"], 16)
    assert len(target["tool_sha256"]) == 64
    assert len(target["evidence_json_sha256"]) == 64
    assert len(target["evidence_markdown_sha256"]) == 64


def test_scope_makes_no_physical_claim(audit: dict) -> None:
    assert audit["scope"]["solver_steps"] == 0
    assert audit["scope"]["remote_jobs"] == 0
    assert audit["scope"]["node_hours"] == 0.0
    assert audit["scope"]["physical_accuracy_claim"] is False


def test_strict_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a":1,"a":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x139.x136.load_json_strict(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_loader_rejects_nonfinite_constants(tmp_path: Path, token: str) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a":' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        x139.x136.load_json_strict(path)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("negative_ct", "C_T must be positive"),
        ("zero_ct", "C_T must be positive"),
        ("negative_re", "re_declared must be positive"),
        ("tau_below_half", "tau must be greater than 0.5"),
        ("warmup_exceeds_steps", "warmup_steps exceeds steps"),
        ("y_plus_mean_outside_bounds", "outside declared y_plus_bounds"),
        ("rejected_fraction_above_one", "must not exceed 1"),
    ],
)
def test_semantic_mutations_have_specific_diagnostics(
    clean_repo: Path, name: str, expected: str
) -> None:
    x139._mutate_source(clean_repo, name)
    errors = x139.strict_validate_repo(clean_repo)
    assert any(expected in error for error in errors)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("series_step_string", "series step/time must be a real JSON number"),
        ("series_step_bool", "series step/time must be a real JSON number"),
        ("series_duplicate_step", "strictly increasing"),
        ("series_unsorted_step", "strictly increasing"),
        ("series_missing_ct_sample", "series sample has no total C_T field"),
        ("series_non_dict_sample", "series sample must be an object"),
        ("series_negative_ct", "C_T must be positive"),
        ("series_zero_ct", "C_T must be positive"),
    ],
)
def test_series_mutations_have_specific_diagnostics(
    clean_repo: Path, name: str, expected: str
) -> None:
    x139._mutate_source(clean_repo, name)
    errors = x139.strict_validate_repo(clean_repo)
    assert any(expected in error for error in errors)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("missing_results", "results.json: required regular file is missing"),
        ("renamed_results", "results.json: required regular file is missing"),
        ("missing_solver_run", "evidence directory is empty"),
        ("results_replaced_by_directory", "results.json: required regular file is missing"),
    ],
)
def test_source_mutations_have_specific_diagnostics(
    clean_repo: Path, name: str, expected: str
) -> None:
    x139._mutate_source(clean_repo, name)
    errors = x139.strict_validate_repo(clean_repo)
    assert any(expected in error for error in errors)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("bundle_json_symlink", "symbolic links are not evidence files"),
        ("bundle_markdown_symlink", "symbolic links are not evidence files"),
        ("bundle_json_outside_root", "path escapes the evidence root"),
        ("bundle_markdown_outside_root", "path escapes the evidence root"),
    ],
)
def test_bundle_mutations_have_specific_diagnostics(
    clean_repo: Path, name: str, expected: str
) -> None:
    json_path, markdown_path = x139._mutate_bundle(clean_repo, name)
    errors = x139.strict_validate_bundle(clean_repo, json_path, markdown_path)
    assert any(expected in error for error in errors)


def test_payload_is_deterministic(audit: dict) -> None:
    fresh = x139.build_audit()
    assert x139.x136._tree_errors(fresh, audit) == []


def test_evidence_round_trip_and_expected_fail_closed_check(tmp_path: Path) -> None:
    json_path = tmp_path / "audit.json"
    markdown_path = tmp_path / "audit.md"
    x139.build_outputs(json_path=json_path, markdown_path=markdown_path)
    assert x139.check_outputs(json_path=json_path, markdown_path=markdown_path) == 1


def test_check_rejects_tampered_json(tmp_path: Path) -> None:
    json_path = tmp_path / "audit.json"
    markdown_path = tmp_path / "audit.md"
    x139.build_outputs(json_path=json_path, markdown_path=markdown_path)
    document = json.loads(json_path.read_text(encoding="utf-8"))
    document["summary"]["n_x136_false_accepts"] = 0
    json_path.write_text(json.dumps(document), encoding="utf-8")
    assert x139.check_outputs(json_path=json_path, markdown_path=markdown_path) == 2


def test_render_markdown_contains_key_counts(audit: dict) -> None:
    markdown = x139.render_markdown(audit)
    assert "89/89" in markdown
    assert "94/94" in markdown
    assert "31/31" in markdown
    assert "request_changes_to_X136" in markdown
