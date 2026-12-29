"""Tests for the X64 adversarial audit of the X49 benchmark updater."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.suboff_accuracy import x64_x49_semantic_audit as x64

REPO = x64.ROOT


@pytest.fixture(scope="module")
def audit() -> dict:
    return x64.build_audit(REPO)


def _mutation_repo(tmp_path: Path, mutation_id: str) -> Path:
    repo = tmp_path / mutation_id
    x64._copy_sources(REPO, repo)
    x64.apply_mutation(repo, mutation_id)
    return repo


def test_mutation_catalogue_is_predeclared_and_unique() -> None:
    assert len(x64.MUTATION_IDS) == 16
    assert len(set(x64.MUTATION_IDS)) == 16
    assert x64.MUTATION_IDS == tuple(item[0] for item in x64.MUTATION_SPECS)


def test_prediction_snapshot_is_stable() -> None:
    assert x64.PREDICTIONS["x49_silent_accepts"] == 16
    assert x64.PREDICTIONS["x64_rejects"] == 16
    assert x64.PREDICTIONS["x49_missing_primary_cli_rc"] == 0
    assert x64.PREDICTIONS["x49_missing_primary_all_checks_pass"] is False


def test_baseline_passes_independent_gate() -> None:
    result = x64.check(REPO)
    assert result["ok"], result["errors"]
    assert result["x49"]["n_runs"] == 4
    assert result["x49"]["n_primary"] == 3
    assert result["x49"]["max_C_T_relative_difference"] == 0.0
    assert result["x49"]["max_stationarity_relative_difference"] == 0.0


@pytest.mark.parametrize("mutation_id", x64.MUTATION_IDS)
def test_predeclared_mutation_is_silent_in_x49_and_rejected_by_x64(
    tmp_path: Path, mutation_id: str
) -> None:
    repo = _mutation_repo(tmp_path, mutation_id)
    x49_result = x64.probe_x49(repo)
    x64_result = x64.probe_x64(repo)
    assert x49_result["build_accepted"] is True, x49_result
    assert x49_result["silent_accept"] is True, x49_result
    assert x49_result["cli_rc"] == 0, x49_result
    assert x64_result["rejected"] is True, x64_result
    assert x64_result["crash"] is False, x64_result
    assert x64_result["errors"], x64_result
    if mutation_id == "M03_missing_primary_anchor":
        assert x49_result["all_checks_pass"] is False
        assert x49_result["reproduction_all_pass"] is True


def test_strict_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(x64.DuplicateKeyError, match="duplicate JSON key"):
        x64.load_json_strict(path)


def test_strict_json_loader_accepts_unique_keys(tmp_path: Path) -> None:
    path = tmp_path / "unique.json"
    path.write_text('{"a": 1, "b": 2}\n', encoding="utf-8")
    assert x64.load_json_strict(path) == {"a": 1, "b": 2}


def test_unsafe_run_id_is_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "unsafe"
    x64._copy_sources(REPO, repo)
    x64._rewrite_json(
        repo / x64.CASE_REL,
        lambda blob: blob["runs"]["primary"][0].__setitem__("id", "../S0-A1"),
    )
    result = x64.validate_semantics(repo)
    assert result["ok"] is False
    assert any("unsafe" in error for error in result["errors"])


def test_audit_verdict_and_counts(audit: dict) -> None:
    assert audit["verdict"] == "PASS"
    assert audit["summary"] == {
        "n_critical": 6,
        "n_mutations": 16,
        "n_x49_silent_accepts": 16,
        "n_x64_crashes": 0,
        "n_x64_rejects": 16,
        "predictions_match": True,
    }
    assert audit["baseline"]["x64"]["ok"] is True
    assert audit["baseline"]["x49"]["cli_rc"] == 0


def test_audit_is_deterministic_except_metadata(audit: dict) -> None:
    second = x64.build_audit(REPO)
    assert x64._semantic_view(audit) == x64._semantic_view(second)
    assert audit["semantic_sha256"] == second["semantic_sha256"]


def test_source_hashes_cover_all_reviewed_inputs(audit: dict) -> None:
    hashes = audit["source_hashes"]
    assert len(hashes) == 10
    assert x64.X49_TOOL_REL.as_posix() in hashes
    for run_id in x64.EXPECTED_RUNS:
        assert (x64.SOLVER_DIR_REL / f"{run_id}.json").as_posix() in hashes
    assert all(len(value) == 64 for value in hashes.values())


def test_evidence_contains_no_temporary_paths(audit: dict) -> None:
    encoded = json.dumps(audit, ensure_ascii=False)
    assert "/tmp/" not in encoded
    assert "m36148" not in encoded
    assert "theme-suboff" not in encoded


def test_cli_check_round_trip(tmp_path: Path, audit: dict) -> None:
    out_dir = tmp_path / "evidence"
    x64.write_evidence(out_dir, audit)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + str(REPO)
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO / "tools/suboff_accuracy/x64_x49_semantic_audit.py"),
            "--check",
            "--out-dir",
            str(out_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["verdict"] == "PASS"


def test_cli_check_detects_semantic_tamper(tmp_path: Path, audit: dict) -> None:
    out_dir = tmp_path / "evidence"
    x64.write_evidence(out_dir, audit)
    path = out_dir / x64.AUDIT_JSON
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["summary"]["n_x64_rejects"] = 15
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + str(REPO)
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO / "tools/suboff_accuracy/x64_x49_semantic_audit.py"),
            "--check",
            "--out-dir",
            str(out_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert completed.returncode == 1
    assert "semantic mismatch" in completed.stderr
