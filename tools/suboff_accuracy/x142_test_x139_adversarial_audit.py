from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools/suboff_accuracy/x142_x139_adversarial_audit.py"
SPEC = importlib.util.spec_from_file_location("x142_under_test", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x142 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x142)


@pytest.fixture(scope="module")
def audit() -> dict:
    return x142.build_audit()


@pytest.fixture(scope="module")
def mutation_rows(audit: dict) -> dict[str, dict]:
    return {row["name"]: row for row in audit["mutations"]}


@pytest.fixture()
def clean_repo(tmp_path: Path) -> Path:
    return x142.make_strict_clean_repo(tmp_path / "repo")


@pytest.mark.parametrize("name", x142.MUTATION_NAMES)
def test_target_false_accepts_and_strict_reference_rejects(
    name: str, mutation_rows: dict[str, dict]
) -> None:
    row = mutation_rows[name]
    assert row["x139_accepted"] is True
    assert row["x139_error_count"] == 0
    assert row["x142_rejected"] is True
    assert row["x142_error_count"] >= 1


def test_baseline_reproduction_is_complete(audit: dict) -> None:
    summary = audit["summary"]
    assert summary["n_baseline_source_hashes"] == 89
    assert summary["n_baseline_hash_matches"] == 89
    assert summary["n_baseline_rows"] == 94
    assert summary["n_baseline_row_matches"] == 94
    assert summary["max_baseline_relative_error"] <= 1.0e-12
    assert summary["n_target_artifact_tree_errors"] == 0
    assert summary["n_target_old_mutations"] == 31
    assert summary["n_target_old_mutation_matches"] == 31
    assert summary["baseline_pass"] is True


def test_clean_and_valid_run_controls_pass(audit: dict) -> None:
    controls = audit["clean_control"]
    assert controls["clean_rows"] == 4
    assert controls["clean_x139_repo_errors"] == []
    assert controls["clean_x142_repo_errors"] == []
    assert controls["clean_x139_bundle_errors"] == []
    assert controls["clean_x142_bundle_errors"] == []
    assert controls["valid_solver_run_x139_errors"] == []
    assert controls["valid_solver_run_x142_errors"] == []
    assert controls["pass"] is True


def test_summary_records_all_false_accepts_and_strict_rejections(audit: dict) -> None:
    summary = audit["summary"]
    assert summary["n_mutations"] == 31
    assert summary["n_x139_false_accepts"] == 31
    assert summary["n_x142_strict_rejections"] == 31
    assert summary["target_gate_pass"] is False
    assert summary["strict_reference_pass"] is True
    assert summary["clean_control_pass"] is True


def test_findings_are_severity_ranked_and_evidence_bound(audit: dict) -> None:
    assert len(audit["findings"]) == 7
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
        x142._load_json(path)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("alias_warmup_exceeds_steps", "duplicate aliases"),
        ("steps_warmup_uint53_overflow", "warmup_steps must be less than steps"),
        ("series_empty", "series must not be empty"),
        ("series_step_fractional", "positive JSON integer"),
        ("series_duplicate_step_alias", "exactly one step/time field"),
        ("y_plus_mean_below_min", "min <= mean <= max"),
        ("warmup_equals_steps", "sampling window must be at least 20 percent"),
        ("lattice_speed_above_quarter", "lattice_speed must be below 0.25"),
        ("case_string_length", "must be a real JSON number"),
        ("sp0_bool_reference", "must be a real JSON number"),
        ("manifest_missing_listed_evidence", "listed source is missing"),
    ],
)
def test_mutations_have_specific_diagnostics(
    clean_repo: Path, name: str, expected: str
) -> None:
    x142._mutate_source(clean_repo, name)
    errors = x142.strict_validate_repo(clean_repo)
    assert any(expected in error for error in errors)


def test_root_symlink_is_rejected(tmp_path: Path) -> None:
    real_root = x142.make_strict_clean_repo(tmp_path / "real_repo")
    root = tmp_path / "repo"
    root.symlink_to(real_root, target_is_directory=True)
    errors = x142.strict_validate_repo(root)
    assert any("evidence root must not be a symbolic link" in error for error in errors)


def test_non_utc_bundle_timestamp_is_rejected(clean_repo: Path) -> None:
    json_path, markdown_path = x142._mutate_bundle(
        clean_repo, "bundle_generated_utc_non_utc_offset"
    )
    errors = x142.strict_validate_bundle(clean_repo, json_path, markdown_path)
    assert any("timezone must be UTC" in error for error in errors)


def test_unlisted_evidence_is_rejected(clean_repo: Path) -> None:
    x142._mutate_source(clean_repo, "manifest_unlisted_evidence")
    errors = x142.strict_validate_repo(clean_repo)
    assert any("source is not listed in manifest" in error for error in errors)


def test_payload_is_deterministic(audit: dict) -> None:
    fresh = x142.build_audit()
    assert x142.x136._tree_errors(fresh, audit) == []


def test_evidence_round_trip_and_expected_fail_closed_check(tmp_path: Path) -> None:
    json_path = tmp_path / "audit.json"
    markdown_path = tmp_path / "audit.md"
    x142.build_outputs(json_path=json_path, markdown_path=markdown_path)
    assert x142.check_outputs(json_path=json_path, markdown_path=markdown_path) == 1


def test_check_rejects_tampered_json(tmp_path: Path) -> None:
    json_path = tmp_path / "audit.json"
    markdown_path = tmp_path / "audit.md"
    x142.build_outputs(json_path=json_path, markdown_path=markdown_path)
    document = json.loads(json_path.read_text(encoding="utf-8"))
    document["summary"]["n_x139_false_accepts"] = 0
    json_path.write_text(json.dumps(document), encoding="utf-8")
    assert x142.check_outputs(json_path=json_path, markdown_path=markdown_path) == 2


def test_render_markdown_contains_key_counts(audit: dict) -> None:
    markdown = x142.render_markdown(audit)
    assert "89/89" in markdown
    assert "94/94" in markdown
    assert "31/31" in markdown
    assert "request_changes_to_X139" in markdown
