"""Tests for the X164 adversarial audit of the X160 strict gate."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SPEC = importlib.util.spec_from_file_location(
    "x164_test_module", HERE / "x164_x160_strict_gate_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
EVIDENCE_PATH = REPO_ROOT / audit.EVIDENCE_REL


@pytest.fixture(scope="module")
def payload() -> dict:
    return audit.load_json_strict(EVIDENCE_PATH)


def test_committed_evidence_matches_rendered_markdown(payload: dict) -> None:
    assert (REPO_ROOT / audit.MARKDOWN_REL).read_text(encoding="utf-8") == audit.render_markdown(payload)


def test_summary_reproduces_all_predeclared_counts(payload: dict) -> None:
    assert payload["summary"] == {
        "n_mutations": 6,
        "n_x160_false_accept": 6,
        "n_x164_strict_rejection": 6,
        "n_controls": 4,
        "n_x164_control_accept": 4,
        "defect_reproduced": True,
    }


def test_target_stale_evidence_is_reproduced(payload: dict) -> None:
    reproduction = payload["target_reproduction"]
    assert reproduction["return_code"] == 1
    assert reproduction["stdout"] == '{"evidence_reproduces": false}'
    assert reproduction["prereg_hash_matches"] is False
    assert reproduction["recorded_prereg_sha256"] != reproduction["current_prereg_sha256"]


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_predeclared_mutation_is_false_accepted_by_x160_and_rejected_by_x164(
    payload: dict, name: str
) -> None:
    row = next(item for item in payload["mutations"] if item["mutation"] == name)
    assert row["x160_accepted"] is True
    assert row["x164_rejected"] is True
    assert row["x164_errors"]


@pytest.mark.parametrize("name", audit.LEGAL_CONTROLS)
def test_legal_control_is_accepted(payload: dict, name: str) -> None:
    row = next(item for item in payload["controls"] if item["control"] == name)
    assert row["x164_accepted"] is True
    assert row["x164_errors"] == []


@pytest.mark.parametrize("name", audit.PREREG_MUTATIONS)
def test_prereg_semantic_mutation_is_rejected(name: str) -> None:
    mutated = audit.apply_prereg_mutation(audit.repaired_prereg(), name)
    assert audit.validate_prereg(mutated)


def test_repaired_preregistration_is_accepted() -> None:
    assert audit.validate_prereg(audit.repaired_prereg()) == []


def test_stationarity_mutation_binds_sample_count_to_declared_window(payload: dict) -> None:
    row = next(
        item for item in payload["mutations"]
        if item["mutation"] == "warmup_600_full_series_stationarity"
    )
    assert row["declared_warmup_steps"] == 600
    assert row["series_samples"] == 1200
    assert row["stationarity_sample_count"] == 1200
    assert any("sample_count" in error for error in row["x164_errors"])


def test_window_repaired_artifact_has_600_samples(payload: dict) -> None:
    row = next(
        item for item in payload["controls"]
        if item["control"] == "window_repaired_artifact_metadata"
    )
    assert row["stationarity_sample_count"] == 600


def test_strict_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.load_json_strict(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_strict_json_loader_rejects_nonfinite_and_overflow(tmp_path: Path, token: str) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": ' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError):
        audit.load_json_strict(path)


def test_scope_makes_no_physical_or_engineering_claim(payload: dict) -> None:
    assert payload["scope"] == {
        "static_audit_only": True,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "physical_accuracy_claim": False,
        "engineering_acceptance_claim": False,
    }


def test_target_source_hash_matches_reviewed_file(payload: dict) -> None:
    record = payload["target"]
    assert record["sha256"] == audit.sha256_file(REPO_ROOT / record["path"])
    assert record["prereg_sha256"] == audit.sha256_file(REPO_ROOT / record["prereg_path"])


def test_x164_preregistration_is_valid_and_bound(payload: dict) -> None:
    prereg = audit.load_json_strict(REPO_ROOT / audit.PREREG_REL)
    assert audit.validate_x164_prereg(prereg) == []
    assert payload["prereg"] == {
        "path": audit.PREREG_REL.as_posix(),
        "sha256": audit.sha256_file(REPO_ROOT / audit.PREREG_REL),
    }


def test_findings_are_severity_ranked(payload: dict) -> None:
    assert [item["id"] for item in payload["findings"]] == [
        "X164-F1",
        "X164-F2",
        "X164-F3",
    ]
    assert [item["severity"] for item in payload["findings"]] == [
        "high",
        "high",
        "high",
    ]


def test_markdown_contains_key_numbers_and_disposition(payload: dict) -> None:
    text = (REPO_ROOT / audit.MARKDOWN_REL).read_text(encoding="utf-8")
    assert "6/6" in text
    assert "4/4" in text
    assert "rc **1**" in text
    assert "REQUEST_CHANGES" in text
    assert "待独立复核" in text


def test_evidence_files_exist_and_are_bounded() -> None:
    for rel in (audit.PREREG_REL, audit.EVIDENCE_REL, audit.MARKDOWN_REL):
        path = REPO_ROOT / rel
        assert path.is_file()
        assert path.stat().st_size < 5_000_000


def test_cli_check_returns_zero() -> None:
    proc = subprocess.run(
        [sys.executable, "tools/suboff_accuracy/x164_x160_strict_gate_audit.py", "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["evidence_reproduces"] is True


def test_mutation_manifest_is_exact(payload: dict) -> None:
    assert [row["mutation"] for row in payload["mutations"]] == list(audit.MUTATION_NAMES)
    assert [row["control"] for row in payload["controls"]] == list(audit.LEGAL_CONTROLS)


def test_no_unexpected_root_keys(payload: dict) -> None:
    expected = {
        "schema",
        "lane",
        "target",
        "prereg",
        "scope",
        "target_reproduction",
        "mutations",
        "controls",
        "summary",
        "findings",
        "checks_not_run",
        "overstated_claims",
        "disposition",
    }
    assert set(payload) == expected
