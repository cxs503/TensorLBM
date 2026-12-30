"""Regression tests for the adversarial ignore-policy coverage matrix."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[1]
TOOL_PATH = ROOT / "tools" / "theme-siteadapt-1230-0742-24_policy_matrix_audit.py"
SPEC = importlib.util.spec_from_file_location("policy_matrix_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _repo(root: Path, rules: str) -> Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text(rules, encoding="utf-8")
    return root


def _rules(name: str) -> list[str]:
    if name in AUDIT.MUTATION_NAMES:
        return AUDIT._mutation_rules()[name]
    return AUDIT._control_rules()[name]


@pytest.fixture(scope="module")
def legacy() -> Any:
    return AUDIT._load_legacy()


@pytest.fixture(scope="module")
def evidence() -> dict[str, Any]:
    return AUDIT.run_experiment()


def test_real_repository_passes_full_matrix() -> None:
    report = AUDIT.audit_repository(ROOT)

    assert report["all_pass"] is True
    assert report["counts"] == {
        "heavy_paths": 96,
        "heavy_ignored": 96,
        "snapshot_paths": 56,
        "snapshot_ignored": 56,
        "safe_paths": 11,
        "safe_ignored": 0,
        "violations": 0,
    }


def test_probe_matrix_contract_is_complete_and_unique() -> None:
    heavy = AUDIT._heavy_paths()
    snapshots = AUDIT._snapshot_paths()

    assert len(heavy) == len(set(heavy)) == 96
    assert len(snapshots) == len(set(snapshots)) == 56
    assert len(AUDIT.SAFE_PATHS) == len(set(AUDIT.SAFE_PATHS)) == 11
    assert {Path(path).suffix for path in heavy} == set(AUDIT.HEAVY_SUFFIXES)
    assert {path.split("/")[-2] for path in snapshots} == set(AUDIT.SNAPSHOT_DIRS)


@pytest.mark.parametrize("name", AUDIT.MUTATION_NAMES)
def test_predeclared_mutation_is_legacy_false_accept_and_strict_reject(
    tmp_path: Path, legacy: Any, name: str
) -> None:
    root = _repo(tmp_path / name, "\n".join(_rules(name)) + "\n")

    old_report = legacy.audit_repository(root)
    strict_report = AUDIT.audit_repository(root)

    assert old_report["all_pass"] is True
    assert strict_report["all_pass"] is False
    assert strict_report["counts"]["violations"] >= 1


@pytest.mark.parametrize("name", AUDIT.CONTROL_NAMES)
def test_legitimate_control_is_accepted(tmp_path: Path, name: str) -> None:
    root = _repo(tmp_path / name, "\n".join(_rules(name)) + "\n")

    report = AUDIT.audit_repository(root)

    assert report["all_pass"] is True
    assert report["counts"]["violations"] == 0


def test_scoped_heavy_rules_leave_root_probe_unprotected(tmp_path: Path) -> None:
    root = _repo(
        tmp_path / "heavy",
        "\n".join(AUDIT._mutation_rules()["heavy_scope_old_bases"]) + "\n",
    )

    report = AUDIT.audit_repository(root)

    assert "heavy_0.bin" in report["heavy"]["not_ignored"]
    assert "src/tensorlbm/heavy_1.bin" in report["heavy"]["not_ignored"]
    assert report["counts"]["heavy_ignored"] == 24


def test_scoped_snapshot_rules_leave_root_probe_unprotected(tmp_path: Path) -> None:
    root = _repo(
        tmp_path / "snapshot",
        "\n".join(AUDIT._mutation_rules()["snapshot_scope_old_bases"]) + "\n",
    )

    report = AUDIT.audit_repository(root)

    assert "checkpoint/state.json" in report["snapshots"]["not_ignored"]
    assert "src/tensorlbm/checkpoint/state.json" in report["snapshots"]["not_ignored"]
    assert report["counts"]["snapshot_ignored"] == 14


def test_report_validator_rejects_count_tamper() -> None:
    report = AUDIT.audit_repository(ROOT)
    report["counts"]["heavy_ignored"] = 95

    with pytest.raises(AUDIT.AuditError, match="counts"):
        AUDIT.validate_report(report)


def test_report_validator_rejects_verdict_tamper() -> None:
    report = AUDIT.audit_repository(ROOT)
    report["all_pass"] = False

    with pytest.raises(AUDIT.AuditError, match="all_pass"):
        AUDIT.validate_report(report)


def test_report_validator_rejects_missing_probe() -> None:
    report = AUDIT.audit_repository(ROOT)
    removed = report["heavy"]["ignored"].pop()
    report["heavy"]["not_ignored"] = sorted([removed, *report["heavy"]["not_ignored"]])

    with pytest.raises(AUDIT.AuditError, match="counts"):
        AUDIT.validate_report(report)


def test_report_validator_rejects_extra_key() -> None:
    report = AUDIT.audit_repository(ROOT)
    report["unexpected"] = True

    with pytest.raises(AUDIT.AuditError, match="keys"):
        AUDIT.validate_report(report)


def test_report_validator_rejects_boolean_count() -> None:
    report = AUDIT.audit_repository(ROOT)
    report["counts"]["heavy_paths"] = True

    with pytest.raises(AUDIT.AuditError, match="non-negative integers"):
        AUDIT.validate_report(report)


def test_evidence_checker_accepts_predeclared_result(evidence: dict[str, Any]) -> None:
    assert AUDIT.validate_evidence(evidence) is True
    assert evidence["summary"] == {
        "heavy_probes": 96,
        "snapshot_probes": 56,
        "safe_probes": 11,
        "mutations": 8,
        "old_false_accepts": 8,
        "strict_rejections": 8,
        "controls": 4,
        "strict_control_accepts": 4,
        "real_strict_pass": True,
    }


def test_evidence_checker_rejects_summary_tamper(evidence: dict[str, Any]) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["summary"]["old_false_accepts"] = 7

    with pytest.raises(AUDIT.AuditError, match="summary"):
        AUDIT.validate_evidence(tampered)


def test_evidence_checker_rejects_source_hash_tamper(evidence: dict[str, Any]) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["source"]["legacy_tool_sha256"] = "0" * 64

    with pytest.raises(AUDIT.AuditError, match="acceptance|source|summary|counts"):
        AUDIT.validate_evidence(tampered)


def test_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}\n', encoding="utf-8")

    with pytest.raises(AUDIT.AuditError, match="duplicate JSON key"):
        AUDIT.load_json(path)


def test_json_loader_rejects_non_finite_number(tmp_path: Path) -> None:
    path = tmp_path / "nan.json"
    path.write_text('{"value": NaN}\n', encoding="utf-8")

    with pytest.raises(AUDIT.AuditError, match="non-finite"):
        AUDIT.load_json(path)


def test_cli_audit_is_deterministic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "audit.json"

    first_rc = AUDIT.main(["audit", "--root", str(ROOT), "--output", str(output)])
    first = output.read_bytes()
    second_rc = AUDIT.main(["audit", "--root", str(ROOT), "--output", str(output)])

    assert first_rc == second_rc == 0
    assert output.read_bytes() == first
    payload = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert payload["all_pass"] is True


def test_cli_audit_returns_one_for_policy_violation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _repo(
        tmp_path / "repo",
        "\n".join(AUDIT._mutation_rules()["source_overbroad"]) + "\n",
    )
    output = tmp_path / "audit.json"

    rc = AUDIT.main(["audit", "--root", str(root), "--output", str(output)])

    assert rc == 1
    assert json.loads(output.read_text(encoding="utf-8"))["all_pass"] is False
    assert "false" in capsys.readouterr().out


def test_cli_check_returns_one_for_tampered_evidence(
    tmp_path: Path, evidence: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["summary"]["strict_rejections"] = 7
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")

    rc = AUDIT.main(["check", str(path)])

    assert rc == 1
    assert json.loads(capsys.readouterr().out)["status"] == "FAIL"


def test_subdirectory_is_rejected_as_audit_root(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo", "\n".join(AUDIT._base_rules()) + "\n")
    subdir = root / "src"
    subdir.mkdir()

    with pytest.raises(AUDIT.AuditError, match="worktree root"):
        AUDIT.audit_repository(subdir)


def test_non_git_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(AUDIT.AuditError, match="worktree"):
        AUDIT.audit_repository(tmp_path)
