"""Adversarial tests for the strict T09 geometric-sensitivity evidence gate."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import theme_adapp_1230_0722_12_sensitivity_audit as legacy
from tools import theme_adapp_1230_0834_53_sensitivity_gate as gate

EVIDENCE = gate.ROOT / "docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json"
TOOL = gate.ROOT / "tools/theme_adapp_1230_0834_53_sensitivity_gate.py"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return gate.load_evidence(EVIDENCE)


def test_real_evidence_is_accepted(evidence: dict) -> None:
    assert gate.strict_acceptance_failures(evidence, root=gate.ROOT) == []


def test_source_binding_accepts_real_commit(evidence: dict) -> None:
    assert gate.source_binding_failures(evidence, gate.ROOT) == []


def test_mutation_audit_meets_predeclared_counts(evidence: dict) -> None:
    result = gate.mutation_audit(evidence)
    assert result["mutation_count"] == 6
    assert result["old_false_accept_count"] == 6
    assert result["strict_reject_count"] == 6
    assert result["positive_control_failure_count"] == 0


@pytest.mark.parametrize(
    ("name", "expected_failure"),
    [
        ("source_commit_unbound", "commit/blob unavailable"),
        ("config_float_int_coercion", "expected strict float"),
        ("baseline_bool_coercion", "expected a finite float"),
        ("archive_duplicate_keys", "duplicate JSON key"),
        ("archive_symlink_escape", "escapes the repository root"),
        ("archive_numeric_string", "expected a finite float"),
    ],
)
def test_each_predeclared_mutation_is_old_accept_strict_reject(
    evidence: dict, name: str, expected_failure: str
) -> None:
    result = gate.mutation_audit(evidence)
    row = next(item for item in result["rows"] if item["mutation"] == name)
    assert row["old_accepts"] is True
    assert row["strict_rejects"] is True
    assert expected_failure in row["first_strict_failure"]


def test_existing_wrong_commit_is_rejected_by_git_binding(evidence: dict) -> None:
    path = "src/tensorlbm/gemm_step.py"
    commits = subprocess.run(
        ["git", "-C", str(gate.ROOT), "log", "--format=%H", "--", path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    wrong = next(
        commit
        for commit in commits
        if gate._git_blob_hash(commit, path, gate.ROOT) != evidence["source_files"][path]
    )
    mutated = copy.deepcopy(evidence)
    mutated["source_commit"] = wrong
    assert legacy.acceptance_failures(mutated, verify_sources=True) == []
    failures = gate.source_binding_failures(mutated, gate.ROOT)
    assert any("hash differs from commit" in failure for failure in failures)


def test_current_source_drift_is_detected(evidence: dict, tmp_path: Path) -> None:
    for relative in legacy.SOURCE_FILES:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((gate.ROOT / relative).read_bytes())
    drifted = tmp_path / legacy.SOURCE_FILES[0]
    drifted.write_bytes(drifted.read_bytes() + b"\n# drift\n")
    failures = gate.current_source_failures(evidence, tmp_path)
    assert any(legacy.SOURCE_FILES[0] in failure for failure in failures)


def test_duplicate_archive_keys_are_rejected(evidence: dict, tmp_path: Path) -> None:
    case = gate.mutation_cases(evidence)["archive_duplicate_keys"]
    repo, mutated = gate._materialize_archive_case(case, evidence, tmp_path)
    failures = gate.archive_failures(mutated, repo)
    assert any("duplicate JSON key" in failure for failure in failures)


def test_symlink_archive_escape_is_rejected(evidence: dict, tmp_path: Path) -> None:
    case = gate.mutation_cases(evidence)["archive_symlink_escape"]
    repo, mutated = gate._materialize_archive_case(case, evidence, tmp_path)
    failures = gate.archive_failures(mutated, repo)
    assert any("escapes the repository root" in failure for failure in failures)


def test_numeric_string_archive_value_is_rejected(evidence: dict, tmp_path: Path) -> None:
    case = gate.mutation_cases(evidence)["archive_numeric_string"]
    repo, mutated = gate._materialize_archive_case(case, evidence, tmp_path)
    failures = gate.archive_failures(mutated, repo)
    assert any("expected a finite float" in failure for failure in failures)


@pytest.mark.parametrize("bad_path", ["../outside.json", "/tmp/outside.json"])
def test_archive_path_traversal_is_rejected(evidence: dict, bad_path: str) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["archive"]["path"] = bad_path
    failures = gate.archive_failures(mutated, gate.ROOT)
    assert any("repository-relative" in failure for failure in failures)


def test_missing_archive_is_rejected(evidence: dict, tmp_path: Path) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["archive"]["path"] = "missing/archive.json"
    failures = gate.archive_failures(mutated, tmp_path)
    assert any("unable to resolve" in failure for failure in failures)


def test_oversized_archive_is_rejected(evidence: dict, tmp_path: Path) -> None:
    mutated = copy.deepcopy(evidence)
    target = tmp_path / mutated["archive"]["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b" " * (gate.MAX_ARCHIVE_BYTES + 1))
    mutated["archive"]["sha256"] = gate._sha256_bytes(target.read_bytes())
    failures = gate.archive_failures(mutated, tmp_path)
    assert any("size limit" in failure for failure in failures)


def test_archive_hash_mismatch_is_rejected(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["archive"]["sha256"] = "0" * 64
    failures = gate.archive_failures(mutated, gate.ROOT)
    assert any("hash differs" in failure for failure in failures)


def test_archive_root_must_be_object(evidence: dict, tmp_path: Path) -> None:
    mutated = copy.deepcopy(evidence)
    target = tmp_path / mutated["archive"]["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("[]\n", encoding="utf-8")
    mutated["archive"]["sha256"] = gate._sha256_bytes(target.read_bytes())
    failures = gate.archive_failures(mutated, tmp_path)
    assert any("root must be an object" in failure for failure in failures)


def test_strict_gate_fails_closed_when_legacy_parser_raises(
    evidence: dict, tmp_path: Path
) -> None:
    mutated = copy.deepcopy(evidence)
    target = tmp_path / mutated["archive"]["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("[]\n", encoding="utf-8")
    mutated["archive"]["sha256"] = gate._sha256_bytes(target.read_bytes())
    failures = gate.strict_acceptance_failures(
        mutated, root=tmp_path, verify_sources=False, verify_git=False
    )
    assert any("numerical gate: raised" in failure for failure in failures)
    assert any("root must be an object" in failure for failure in failures)


def test_evidence_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        gate.load_evidence(path)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(gate.ROOT / "src")
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        cwd=gate.ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_cli_check_accepts_real_evidence() -> None:
    completed = _run_cli("--check", str(EVIDENCE))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["failure_count"] == 0


def test_cli_check_rejects_source_commit_mutation(evidence: dict, tmp_path: Path) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["source_commit"] = "0" * 40
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(mutated), encoding="utf-8")
    completed = _run_cli("--check", str(path))
    assert completed.returncode == 1, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["ok"] is False
    assert any("commit/blob unavailable" in failure for failure in payload["failures"])


def test_cli_mutation_audit_is_reproducible(evidence: dict, tmp_path: Path) -> None:
    output = tmp_path / "mutations.json"
    markdown = tmp_path / "mutations.md"
    completed = _run_cli(
        "--mutation-audit",
        str(EVIDENCE),
        "--output",
        str(output),
        "--markdown",
        str(markdown),
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["old_false_accept_count"] == 6
    assert payload["strict_reject_count"] == 6
    assert payload["positive_control_failure_count"] == 0
    assert "old-gate false accepts: 6" in markdown.read_text(encoding="utf-8")
