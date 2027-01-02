"""Regression tests for source-provenance hardening in the T09 evidence gate."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools import theme_adapp_1230_0834_53_sensitivity_gate as gate
from tools import theme_adapp_1230_1110_34_source_provenance_audit as audit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "theme-adapp-1230-1110-34"
BEFORE = DOCS / "source_provenance_before.json"
AFTER = DOCS / "source_provenance_after.json"


@pytest.mark.parametrize("name", audit.MUTATIONS)
def test_predeclared_mutation_is_rejected(name: str) -> None:
    row = audit._evaluate_variant(json.loads(audit.DEFAULT_EVIDENCE.read_text()), name)
    assert row["accepts"] is False
    assert row["failure_count"] > 0


@pytest.mark.parametrize("name", audit.CONTROLS)
def test_legal_control_remains_accepted(name: str) -> None:
    row = audit._evaluate_variant(json.loads(audit.DEFAULT_EVIDENCE.read_text()), name)
    assert row["accepts"] is True
    assert row["failure_count"] == 0


def test_before_artifact_reproduces_five_false_accepts() -> None:
    result = json.loads(BEFORE.read_text(encoding="utf-8"))
    assert result["mutation_accept_count"] == 5
    assert result["mutation_reject_count"] == 7
    assert result["control_accept_count"] == 4
    assert set(result["vulnerable_false_accept_names"]) == set(audit.VULNERABLE_NAMES)


def test_after_artifact_satisfies_fixed_contract() -> None:
    result = json.loads(AFTER.read_text(encoding="utf-8"))
    assert audit.fixed_contract_failures(result) == []
    assert result["mutation_accept_count"] == 0
    assert result["mutation_reject_count"] == 12
    assert result["control_accept_count"] == 4


@pytest.mark.parametrize(
    "mutation",
    (
        "schema",
        "mutation_count",
        "mutation_reject_count",
        "control_accept_count",
        "mutation_accepts",
        "control_rejects",
        "mutation_order",
        "mutation_accept_count_inconsistent",
        "vulnerable_names_inconsistent",
    ),
)
def test_fixed_result_checker_rejects_tampering(mutation: str) -> None:
    result = json.loads(AFTER.read_text(encoding="utf-8"))
    if mutation == "schema":
        result["schema"] = "unsupported"
    elif mutation == "mutation_count":
        result["mutation_count"] = 11
    elif mutation == "mutation_reject_count":
        result["mutation_reject_count"] = 11
    elif mutation == "control_accept_count":
        result["control_accept_count"] = 3
    elif mutation == "mutation_accepts":
        result["mutations"][0]["accepts"] = True
    elif mutation == "control_rejects":
        result["controls"][0]["accepts"] = False
    elif mutation == "mutation_order":
        result["mutations"][0], result["mutations"][1] = (
            result["mutations"][1],
            result["mutations"][0],
        )
    elif mutation == "mutation_accept_count_inconsistent":
        result["mutation_accept_count"] = 5
    elif mutation == "vulnerable_names_inconsistent":
        result["vulnerable_false_accept_names"] = ["source_symlink_escape"]
    assert audit.fixed_contract_failures(result)


def test_git_mode_helper_distinguishes_regular_and_symlink(tmp_path: Path) -> None:
    evidence = json.loads(audit.DEFAULT_EVIDENCE.read_text())
    regular_repo, regular_commit, _ = audit._build_repo(
        tmp_path / "regular", evidence, "canonical_regular"
    )
    symlink_repo, symlink_commit, _ = audit._build_repo(
        tmp_path / "symlink", evidence, "source_symlink_escape"
    )
    source = audit.legacy.SOURCE_FILES[0]
    assert audit._git_mode(regular_repo, regular_commit, source) == "100644"
    assert audit._git_mode(symlink_repo, symlink_commit, source) == "120000"


def test_parent_symlink_component_is_reported(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "src").symlink_to(outside, target_is_directory=True)
    assert audit._symlink_components("src/tensorlbm/source.py", root) == ["src"]


def test_git_binding_rejects_symlink_mode(tmp_path: Path) -> None:
    evidence = json.loads(audit.DEFAULT_EVIDENCE.read_text())
    repo, _, mutated = audit._build_repo(tmp_path, evidence, "source_symlink_escape")
    failures = gate.source_binding_failures(mutated, repo)
    assert any("expected a regular git blob" in failure for failure in failures)
    assert any("120000" in failure for failure in failures)


def test_current_source_rejects_worktree_symlink(tmp_path: Path) -> None:
    evidence = json.loads(audit.DEFAULT_EVIDENCE.read_text())
    repo, _, mutated = audit._build_repo(
        tmp_path, evidence, "regular_commit_worktree_symlink_escape"
    )
    failures = gate.current_source_failures(mutated, repo)
    assert any("traverses symbolic link" in failure for failure in failures)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "theme_adapp_1230_1110_34_source_provenance_audit.py"),
            *args,
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_cli_check_accepts_after_artifact() -> None:
    completed = _run_cli("--check", str(AFTER))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["ok"] is True


def test_cli_check_rejects_before_artifact() -> None:
    completed = _run_cli("--check", str(BEFORE))
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["ok"] is False


def test_cli_fixed_audit_is_reproducible(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    completed = _run_cli("--expect", "fixed", "--output", str(output))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    assert audit.fixed_contract_failures(result) == []


def test_after_markdown_contains_machine_checked_counts() -> None:
    text = (DOCS / "source_provenance_after.md").read_text(encoding="utf-8")
    assert "mutation rejects: 12" in text
    assert "legal-control accepts: 4/4" in text


def test_fixed_checker_does_not_mutate_input() -> None:
    result = json.loads(AFTER.read_text(encoding="utf-8"))
    snapshot = copy.deepcopy(result)
    assert audit.fixed_contract_failures(result) == []
    assert result == snapshot
