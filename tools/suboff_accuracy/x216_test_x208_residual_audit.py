"""Regression tests for the X216 residual audit of the X208 evidence gate."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x216_x208_residual_audit as audit


@pytest.fixture(scope="module")
def report() -> dict:
    return audit.build_report()


@pytest.fixture()
def canonical() -> dict:
    return copy.deepcopy(audit._canonical_bundle())


@pytest.mark.parametrize("relative_path", sorted(audit.TARGET_HASHES))
def test_frozen_target_hashes(relative_path: str) -> None:
    assert audit._sha256((audit.ROOT / relative_path).read_bytes()) == audit.TARGET_HASHES[
        relative_path
    ]


def test_preregistration_contract_is_present() -> None:
    prereg = audit.strict_json_load(audit.ROOT / audit.PREREG)
    assert set(prereg) >= {
        "hypothesis",
        "predicted_sign",
        "predicted_magnitude",
        "distinguishing_experiment",
        "falsification_condition",
        "planned_runs",
        "created_at",
    }
    assert len(prereg["planned_runs"]) >= 2


def test_canonical_bundle_is_accepted(canonical: dict) -> None:
    assert audit.validate_bundle(canonical) == []


def test_canonical_x208_files_are_accepted() -> None:
    assert audit.validate_files(audit.ROOT / audit.TARGET_JSON, audit.ROOT / audit.TARGET_MD) == []


@pytest.mark.parametrize("relative_path", [str(path) for path in audit.target.ARCHIVE_PATHS])
def test_canonical_archives_are_accepted(relative_path: str) -> None:
    assert audit.strict_validate_archive(audit.ROOT / relative_path) == []


@pytest.mark.parametrize("name", audit.TYPE_MUTATIONS)
def test_x208_false_accepts_each_type_confusion(canonical: dict, name: str) -> None:
    result = audit._target_in_memory_outcome(name, canonical)
    assert result["outcome"] == "false_accept"
    assert result["errors"] == []


@pytest.mark.parametrize("name", audit.TYPE_MUTATIONS)
def test_x216_rejects_each_type_confusion(canonical: dict, name: str) -> None:
    assert audit.validate_bundle(audit._mutate_bundle(canonical, name))


@pytest.mark.parametrize("name", audit.IDENTITY_MUTATIONS)
def test_x208_crashes_on_each_unhashable_identity(canonical: dict, name: str) -> None:
    result = audit._target_in_memory_outcome(name, canonical)
    assert result["outcome"] == "crash"
    assert result["error"].startswith("TypeError:")


@pytest.mark.parametrize("name", audit.IDENTITY_MUTATIONS)
def test_x216_returns_violations_for_unhashable_identity(canonical: dict, name: str) -> None:
    errors = audit.validate_bundle(audit._mutate_bundle(canonical, name))
    assert errors
    assert any("must be a string" in error for error in errors)


@pytest.mark.parametrize("name", audit.FILE_MUTATIONS)
def test_x208_false_accepts_each_file_mutation(name: str, tmp_path: Path) -> None:
    result = audit._target_file_outcome(name, tmp_path)
    assert result["outcome"] == "false_accept"


@pytest.mark.parametrize("name", audit.FILE_MUTATIONS)
def test_x216_rejects_each_file_mutation(name: str, tmp_path: Path) -> None:
    assert audit._strict_file_errors(name, tmp_path)


@pytest.mark.parametrize("index", range(4))
def test_legal_ordering_controls_are_accepted(canonical: dict, index: int) -> None:
    control = audit.target._legal_controls(canonical)[index]
    assert audit.validate_bundle(control) == []


def test_strict_loader_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.strict_json_loads('{"schema": "first", "schema": "last"}')


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_loader_rejects_nonfinite_constants(token: str) -> None:
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.strict_json_loads('{"value": ' + token + "}")


def test_strict_loader_rejects_overflowing_float() -> None:
    with pytest.raises(ValueError, match="non-finite JSON number"):
        audit.strict_json_loads('{"value": 1e9999}')


def test_strict_loader_accepts_valid_nested_json() -> None:
    assert audit.strict_json_loads('{"a": [1, 2.5, true, null, {"b": "c"}]}') == {
        "a": [1, 2.5, True, None, {"b": "c"}]
    }


@pytest.mark.parametrize("value", [None, [], "not-an-object", 7])
def test_validate_bundle_rejects_non_object(value: object) -> None:
    assert audit.validate_bundle(value) == ["bundle root must be an object"]


def test_validate_bundle_rejects_extra_top_level_key(canonical: dict) -> None:
    canonical["approved"] = True
    assert "top-level keys do not match the frozen schema" in audit.validate_bundle(canonical)


def test_validate_bundle_rejects_non_string_schema(canonical: dict) -> None:
    canonical["schema"] = 1
    assert "schema mismatch" in audit.validate_bundle(canonical)


def test_validate_bundle_rejects_duplicate_source(canonical: dict) -> None:
    canonical["sources"].append(copy.deepcopy(canonical["sources"][0]))
    assert any("duplicate source path" in error for error in audit.validate_bundle(canonical))


def test_validate_bundle_rejects_duplicate_run(canonical: dict) -> None:
    canonical["runs"].append(copy.deepcopy(canonical["runs"][0]))
    assert any("duplicate run_id" in error for error in audit.validate_bundle(canonical))


def test_validate_bundle_rejects_missing_run(canonical: dict) -> None:
    canonical["runs"].pop()
    assert "run set does not match the four frozen archives" in audit.validate_bundle(
        canonical
    )


def test_validate_bundle_rejects_bool_for_integer(canonical: dict) -> None:
    canonical["runs"][0]["n_complete_ftt_blocks"] = False
    assert any("run row mismatch" in error for error in audit.validate_bundle(canonical))


def test_validate_bundle_rejects_float_for_integer(canonical: dict) -> None:
    canonical["runs"][0]["total_steps"] = float(canonical["runs"][0]["total_steps"])
    assert any("run row mismatch" in error for error in audit.validate_bundle(canonical))


def test_validate_bundle_rejects_integer_for_float(canonical: dict) -> None:
    canonical["runs"][0]["flow_through_steps"] = int(
        canonical["runs"][0]["flow_through_steps"]
    )
    assert any("run row mismatch" in error for error in audit.validate_bundle(canonical))


def test_validate_files_rejects_changed_json(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    blob = json.loads((audit.ROOT / audit.TARGET_JSON).read_text(encoding="utf-8"))
    blob["disposition"] = "APPROVE"
    path.write_text(json.dumps(blob), encoding="utf-8")
    assert audit.validate_files(path, audit.ROOT / audit.TARGET_MD)


def test_validate_files_rejects_changed_markdown(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    path.write_bytes((audit.ROOT / audit.TARGET_MD).read_bytes() + b"\nchanged\n")
    assert "Markdown report hash mismatch" in audit.validate_files(
        audit.ROOT / audit.TARGET_JSON, path
    )


def test_report_summary_matches_predeclared_counts(report: dict) -> None:
    assert report["summary"] == {
        "x208_type_confusion_false_accepts": 8,
        "x208_identity_type_crashes": 2,
        "x208_file_false_accepts": 4,
        "x216_mutations_rejected": 14,
        "canonical_accepted": True,
        "legal_controls_accepted": 4,
    }


def test_report_contains_all_predeclared_mutations(report: dict) -> None:
    assert tuple(row["mutation"] for row in report["mutations"]) == audit.MUTATION_NAMES
    assert all(row["strict_x216_rejected"] for row in report["mutations"])


def test_report_findings_are_severity_ranked(report: dict) -> None:
    assert [row["id"] for row in report["findings"]] == [
        "X216-F1",
        "X216-F2",
        "X216-F3",
        "X216-F4",
        "X216-F5",
    ]
    assert [row["severity"] for row in report["findings"]] == [
        "high",
        "high",
        "high",
        "medium",
        "medium",
    ]


def test_report_is_deterministic(report: dict) -> None:
    assert audit.build_report() == report


def test_committed_json_matches_fresh_report(report: dict) -> None:
    path = audit.ROOT / "docs/suboff_accuracy/X216_x208_residual_audit.json"
    assert audit._strict_equal(audit.strict_json_load(path), report)


def test_report_scope_has_no_solver_or_remote_work(report: dict) -> None:
    assert report["scope"]["solver_steps"] == 0
    assert report["scope"]["remote_jobs"] == 0
    assert report["scope"]["predeclared_mutations"] == 14


def test_report_disposition_and_limitations(report: dict) -> None:
    assert report["disposition"] == "REQUEST_CHANGES"
    assert any("no flow-solver step" in item for item in report["limitations"])
    assert any("different-model" in item for item in report["limitations"])


def test_target_identity_is_bound(report: dict) -> None:
    assert report["target"]["commit"] == audit.TARGET_COMMIT
    assert report["target"]["source_sha256"] == audit.TARGET_HASHES[str(audit.TARGET_SOURCE)]
    assert report["target"]["markdown_sha256"] == audit.TARGET_HASHES[str(audit.TARGET_MD)]


def test_report_binds_prereg_and_markdown(report: dict) -> None:
    assert report["prereg"]["sha256"] == audit.PREREG_SHA256
    assert report["report_markdown"]["sha256"] == audit.REPORT_MD_SHA256
    assert audit._sha256((audit.ROOT / audit.PREREG).read_bytes()) == audit.PREREG_SHA256
    assert audit._sha256((audit.ROOT / audit.REPORT_MD).read_bytes()) == audit.REPORT_MD_SHA256


def test_x216_check_rejects_bool_for_int_in_its_own_json(tmp_path: Path, capsys) -> None:
    path = tmp_path / "report.json"
    blob = json.loads(
        (audit.ROOT / "docs/suboff_accuracy/X216_x208_residual_audit.json").read_text(
            encoding="utf-8"
        )
    )
    blob["scope"]["solver_steps"] = False
    path.write_text(json.dumps(blob), encoding="utf-8")
    assert audit.main(["--check", "--out", str(path)]) == 1
    assert "committed evidence differs" in capsys.readouterr().err
