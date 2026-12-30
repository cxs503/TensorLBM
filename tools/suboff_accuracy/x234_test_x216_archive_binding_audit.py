"""Regression tests for the X234 audit of X216 archive binding."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x234_x216_archive_binding_audit as audit


@pytest.fixture(scope="module")
def report() -> dict:
    return audit.build_report()


@pytest.fixture()
def canonical_blob() -> dict:
    return copy.deepcopy(audit._canonical_blob())


@pytest.mark.parametrize("relative_path", sorted(audit.TARGET_HASHES))
def test_frozen_target_hashes(relative_path: str) -> None:
    assert audit._sha256(audit.ROOT / relative_path) == audit.TARGET_HASHES[relative_path]


def test_preregistration_contract_is_present() -> None:
    prereg = audit.target.strict_json_load(audit.ROOT / audit.PREREG)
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


def test_report_summary_matches_predeclared_counts(report: dict) -> None:
    assert report["summary"] == {
        "x216_false_accepts": 12,
        "x208_semantic_loader_accepts": 12,
        "x234_mutations_rejected": 12,
        "canonical_archives_accepted": 4,
        "all_predictions_reproduced": True,
    }


def test_report_contains_all_predeclared_mutations(report: dict) -> None:
    assert tuple(row["mutation"] for row in report["mutations"]) == audit.MUTATION_NAMES
    assert all(row["strict_x234_rejected"] for row in report["mutations"])


def test_report_is_deterministic(report: dict) -> None:
    assert audit.build_report() == report


@pytest.mark.parametrize("relative_path", [str(path) for path in audit.x208.ARCHIVE_PATHS])
def test_canonical_archives_are_accepted(relative_path: str) -> None:
    assert audit.strict_validate_archive(audit.ROOT / relative_path) == []


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_x208_semantic_loader_accepts_each_mutation(tmp_path: Path, name: str) -> None:
    path = tmp_path / f"{name}.json"
    audit._write_mutation(path, name)
    result = audit._semantic_loader_outcome(path)
    assert result["accepted"] is True
    assert result["samples"] > 0


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_x216_false_accepts_each_mutation(tmp_path: Path, name: str) -> None:
    path = tmp_path / f"{name}.json"
    audit._write_mutation(path, name)
    result = audit._target_outcome(path)
    assert result["outcome"] == "false_accept"
    assert result["errors"] == []


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_x234_rejects_each_mutation(tmp_path: Path, name: str) -> None:
    path = tmp_path / f"{name}.json"
    audit._write_mutation(path, name)
    errors = audit.strict_validate_archive(path)
    assert errors
    assert "not one of the four frozen sources" in errors[0]


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_each_mutation_changes_the_frozen_digest(tmp_path: Path, name: str) -> None:
    path = tmp_path / f"{name}.json"
    digest = audit._write_mutation(path, name)
    canonical_digest = audit._sha256(audit.ROOT / audit.x208.ARCHIVE_PATHS[0])
    assert digest != canonical_digest


def test_reserialized_canonical_archive_is_rejected(tmp_path: Path) -> None:
    blob = audit._canonical_blob()
    path = tmp_path / "reserialized.json"
    path.write_text(json.dumps(blob, sort_keys=True) + "\n", encoding="utf-8")
    assert audit.strict_validate_archive(path)


def test_unknown_but_semantically_valid_archive_is_rejected(tmp_path: Path) -> None:
    blob = audit._canonical_blob()
    blob["benchmark_meta"]["run_id"] = "unknown-run"
    path = tmp_path / "unknown.json"
    path.write_text(json.dumps(blob), encoding="utf-8")
    assert audit._semantic_loader_outcome(path)["accepted"] is True
    assert audit.strict_validate_archive(path)


def test_duplicate_key_archive_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    raw = (audit.ROOT / audit.x208.ARCHIVE_PATHS[0]).read_text(encoding="utf-8")
    marker = '"ct_cv":'
    index = raw.index(marker)
    path.write_text(raw[:index] + '"ct_cv": NaN, ' + raw[index:], encoding="utf-8")
    assert audit.strict_validate_archive(path)


def test_missing_archive_returns_violation(tmp_path: Path) -> None:
    assert audit.strict_validate_archive(tmp_path / "missing.json")


def test_report_target_identity_is_bound(report: dict) -> None:
    assert report["target"]["commit"] == audit.TARGET_COMMIT
    assert report["target"]["source_sha256"] == audit.TARGET_HASHES[str(audit.TARGET_SOURCE)]
    assert report["target"]["dependency_sha256"] == audit.TARGET_HASHES[str(audit.X208_SOURCE)]


def test_report_binds_prereg(report: dict) -> None:
    assert report["prereg"]["sha256"] == audit._prereg_hash()
    assert audit._sha256(audit.ROOT / audit.PREREG) == audit._prereg_hash()


def test_report_scope_has_no_solver_or_remote_work(report: dict) -> None:
    assert report["scope"]["solver_steps"] == 0
    assert report["scope"]["remote_jobs"] == 0
    assert report["scope"]["predeclared_mutations"] == 12
    assert report["scope"]["canonical_archives"] == 4


def test_report_findings_are_severity_ranked(report: dict) -> None:
    assert [row["id"] for row in report["findings"]] == ["X234-F1", "X234-F2", "X234-F3"]
    assert [row["severity"] for row in report["findings"]] == ["high", "high", "medium"]


def test_report_disposition_and_limitations(report: dict) -> None:
    assert report["disposition"] == "REQUEST_CHANGES"
    assert any("no flow-solver step" in item for item in report["limitations"])
    assert any("different-model" in item for item in report["limitations"])


def test_committed_json_matches_fresh_report(report: dict) -> None:
    path = audit.ROOT / "docs/suboff_accuracy/X234_x216_archive_binding_audit.json"
    committed = audit.target.strict_json_load(path)
    assert audit.target._strict_equal(committed, report, "$")


def test_committed_markdown_matches_fresh_render(report: dict) -> None:
    committed = (audit.ROOT / audit.REPORT_MD).read_text(encoding="utf-8")
    assert committed == audit.render_markdown(report)


def test_markdown_has_no_unresolved_placeholder(report: dict) -> None:
    text = audit.render_markdown(report)
    assert "REPLACE_" not in text
    assert "12/12" in text
    assert "4/4" in text


def test_check_command_accepts_committed_evidence(capsys) -> None:
    assert audit.main(["--check"]) == 0
    assert "x216_false_accept=12/12" in capsys.readouterr().out


def test_check_command_rejects_json_tampering(tmp_path: Path, capsys) -> None:
    path = tmp_path / "report.json"
    blob = json.loads((audit.ROOT / "docs/suboff_accuracy/X234_x216_archive_binding_audit.json").read_text(encoding="utf-8"))
    blob["summary"]["x216_false_accepts"] = 0
    path.write_text(json.dumps(blob), encoding="utf-8")
    assert audit.main(["--check", "--out", str(path)]) == 1
    assert "committed evidence differs" in capsys.readouterr().err


def test_check_command_rejects_markdown_tampering(tmp_path: Path, capsys) -> None:
    path = tmp_path / "report.md"
    path.write_text((audit.ROOT / audit.REPORT_MD).read_text(encoding="utf-8") + "\ntampered\n", encoding="utf-8")
    assert audit.main(["--check", "--markdown-out", str(path)]) == 1
    assert "committed Markdown differs" in capsys.readouterr().err


def test_strict_json_loader_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.target.strict_json_loads('{"a": 1, "a": 2}')


def test_strict_json_loader_rejects_nonfinite_constant() -> None:
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.target.strict_json_loads('{"a": NaN}')


def test_strict_json_loader_rejects_overflow_float() -> None:
    with pytest.raises(ValueError, match="non-finite JSON number"):
        audit.target.strict_json_loads('{"a": 1e9999}')
