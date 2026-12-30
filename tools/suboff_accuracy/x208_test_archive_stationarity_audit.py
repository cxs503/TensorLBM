"""Tests for the X208 archived stationarity adversarial audit."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x208_archive_stationarity_audit as audit


@pytest.fixture(scope="module")
def report() -> dict:
    return audit.build_report()


def test_frozen_target_and_archive_hashes() -> None:
    for relative_path, expected in audit.EXPECTED_HASHES.items():
        assert audit._sha256(audit.REPO_ROOT / relative_path) == expected


def test_x200_committed_output_replays_exactly() -> None:
    committed = json.loads((audit.REPO_ROOT / audit.TARGET_OUTPUT).read_text(encoding="utf-8"))
    replayed = [audit.x200.audit_archive(audit.REPO_ROOT / path) for path in audit.ARCHIVE_PATHS]
    assert replayed == committed


def test_four_archives_are_reproduced_as_not_stationary(report: dict) -> None:
    assert report["summary"]["archives_not_stationary"] == 4
    assert all(row["independent"]["stationary"] is False for row in report["archives"])
    assert all(row["independent"]["n_complete_ftt_blocks"] == 0 for row in report["archives"])


@pytest.mark.parametrize(
    ("run_id", "x200_estimate", "protocol_minimum", "shortfall"),
    [
        ("S0-A1-G0", 8000, 8800, 800),
        ("S0-A1", 10667, 12134, 1467),
        ("S0-A3", 10667, 12134, 1467),
        ("S0-A5", 10667, 12134, 1467),
    ],
)
def test_extension_shortfall(
    report: dict, run_id: str, x200_estimate: int, protocol_minimum: int, shortfall: int
) -> None:
    row = next(item for item in report["archives"] if item["run_id"] == run_id)
    assert row["x200"]["estimated_steps_to_stationary"] == x200_estimate
    assert row["independent"]["extension"]["min_additional_steps"] == protocol_minimum
    assert row["shortfall_steps"] == shortfall
    assert row["independent"]["extension"]["statistical_success_guaranteed"] is False


def test_derived_control_reproduces_can_save_fail_open(report: dict) -> None:
    control = report["derived_control"]
    assert control["target"]["n_complete_ftt_blocks"] == 10
    assert control["target"]["stationary"] is False
    assert control["target"]["estimated_steps_to_stationary"] == 0
    assert control["target"]["can_save"] is True
    assert control["strict"]["stationary"] is False
    assert control["strict"]["can_save"] is False
    assert control["target_false_accept"] is True


def test_step_label_mutation_is_ignored_by_x200(report: dict) -> None:
    assert report["step_label_mutation"]["target_output_unchanged"] is True
    assert report["step_label_mutation"]["strict_rejected"] is True


def test_canonical_bundle_is_accepted(report: dict) -> None:
    assessments = [row["independent"] for row in report["archives"]]
    canonical = audit._canonical_bundle(assessments)
    assert audit._validate_evidence(canonical) == []


@pytest.mark.parametrize("index", range(4))
def test_legal_ordering_controls_are_accepted(report: dict, index: int) -> None:
    assessments = [row["independent"] for row in report["archives"]]
    canonical = audit._canonical_bundle(assessments)
    control = audit._legal_controls(canonical)[index]
    assert audit._validate_evidence(control) == []


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_predeclared_mutations_are_rejected(report: dict, name: str) -> None:
    assessments = [row["independent"] for row in report["archives"]]
    canonical = audit._canonical_bundle(assessments)
    mutated = audit._mutate_bundle(canonical, name)
    assert audit._validate_evidence(mutated)


def test_x200_style_understated_bundle_is_rejected(report: dict) -> None:
    assessments = [row["independent"] for row in report["archives"]]
    bundle = audit._canonical_bundle(assessments)
    for run, row in zip(bundle["runs"], report["archives"], strict=True):
        run["extension"]["min_additional_steps"] = row["x200"][
            "estimated_steps_to_stationary"
        ]
    assert audit._validate_evidence(bundle)


def test_report_is_deterministic(report: dict) -> None:
    assert audit.build_report() == report


def test_report_scope_has_no_solver_steps(report: dict) -> None:
    assert report["scope"]["solver_steps"] == 0
    assert report["scope"]["archived_runs"] == 4
    assert report["scope"]["constructed_controls"] == 2


def test_report_disposition_and_limitations(report: dict) -> None:
    assert report["disposition"] == "REQUEST_CHANGES"
    assert any("not a solver run" in item for item in report["limitations"])
    assert any("different-model" in item for item in report["limitations"])


def test_strict_gate_rejects_extra_top_level_key(report: dict) -> None:
    assessments = [row["independent"] for row in report["archives"]]
    bundle = audit._canonical_bundle(assessments)
    bundle["approved"] = True
    assert audit._validate_evidence(bundle)


def test_strict_gate_rejects_noncanonical_source_order_only_if_duplicated(
    report: dict,
) -> None:
    assessments = [row["independent"] for row in report["archives"]]
    bundle = audit._canonical_bundle(assessments)
    bundle["sources"].append(copy.deepcopy(bundle["sources"][0]))
    assert audit._validate_evidence(bundle)


def test_target_output_has_no_source_hash_binding(report: dict) -> None:
    assert "source_sha256" not in report["archives"][0]["x200"]
    assert "source_path" not in report["archives"][0]["x200"]


def test_committed_json_matches_fresh_report(report: dict) -> None:
    path = audit.REPO_ROOT / "docs/suboff_accuracy/X208_archive_stationarity_audit.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report


def test_archive_paths_are_repo_relative() -> None:
    assert all(not path.is_absolute() for path in audit.ARCHIVE_PATHS)
    assert all(Path(path).as_posix() == path for path in audit.EXPECTED_HASHES)
