from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-siteadapt-1230-1811-48_snapshot_report_audit.py"
POLICY_PATH = ROOT / "tools" / "theme-siteadapt-1230-1632-81_snapshot_policy.json"


def _load():
    spec = importlib.util.spec_from_file_location(
        "theme_siteadapt_1230_1811_48_report_audit_tests", TOOL_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = _load()


@pytest.fixture(scope="module")
def evidence() -> dict:
    return AUDIT.run(ROOT)


def _source_hashes(evidence: dict) -> dict[str, str]:
    return {
        "snapshot_tool_sha256": evidence["sources"]["snapshot_tool"]["sha256"],
        "legacy_tool_sha256": evidence["sources"]["legacy_tool"]["sha256"],
    }


def _policy_hash(evidence: dict) -> str:
    return evidence["sources"]["policy"]["sha256"]


def _strict(report: object, evidence: dict) -> bool:
    return AUDIT.validate_report_strict(
        report,
        ROOT,
        ROOT,
        POLICY_PATH,
        _source_hashes(evidence),
        _policy_hash(evidence),
    )


def test_live_audit_meets_predeclared_thresholds(evidence: dict) -> None:
    assert evidence["summary"] == {
        "cases": 16,
        "old_false_accepts": 16,
        "strict_rejections": 16,
        "controls": 5,
        "strict_control_accepts": 5,
        "live_findings": 0,
    }
    assert evidence["all_expectations"] is True


@pytest.mark.parametrize("name", AUDIT.CASE_NAMES)
def test_old_validator_false_accepts_and_strict_rejects(
    evidence: dict, name: str
) -> None:
    snapshot = AUDIT.load_snapshot_tool(ROOT)
    mutated = AUDIT.mutate_report(evidence["live"], name)
    assert snapshot.validate_report(mutated) is True
    assert _strict(mutated, evidence) is False


@pytest.mark.parametrize("name", AUDIT.CONTROL_NAMES)
def test_strict_accepts_all_legitimate_controls(evidence: dict, name: str) -> None:
    control = next(item for item in evidence["controls"] if item["name"] == name)
    assert control["strict_accepted"] is True


def test_failure_controls_are_genuine_failing_reports(evidence: dict) -> None:
    controls = {item["name"]: item["report"] for item in evidence["controls"]}
    drift = controls["legitimate_inventory_drift"]
    oversize = controls["legitimate_oversize"]
    assert drift["all_pass"] is False
    assert [item["kind"] for item in drift["findings"]] == [
        "snapshot_inventory_drift"
    ]
    assert oversize["all_pass"] is False
    assert [item["kind"] for item in oversize["findings"]] == [
        "oversize_snapshot_tracked"
    ]


def test_strict_accepts_canonical_live_report(evidence: dict) -> None:
    assert _strict(evidence["live"], evidence) is True


def test_strict_rejects_source_hash_mismatch(evidence: dict) -> None:
    hashes = _source_hashes(evidence)
    hashes["snapshot_tool_sha256"] = "0" * 64
    assert (
        AUDIT.validate_report_strict(
            evidence["live"],
            ROOT,
            ROOT,
            POLICY_PATH,
            hashes,
            _policy_hash(evidence),
        )
        is False
    )


def test_strict_rejects_policy_hash_mismatch(evidence: dict) -> None:
    assert (
        AUDIT.validate_report_strict(
            evidence["live"],
            ROOT,
            ROOT,
            POLICY_PATH,
            _source_hashes(evidence),
            "0" * 64,
        )
        is False
    )


def test_typed_equal_rejects_python_numeric_aliases() -> None:
    assert AUDIT.typed_equal(True, 1) is False
    assert AUDIT.typed_equal(1, 1.0) is False
    assert AUDIT.typed_equal({"x": [1]}, {"x": [1]}) is True
    assert AUDIT.typed_equal({"x": [1]}, {"x": (1,)}) is False


def test_load_json_strict_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(AUDIT.AuditError, match="duplicate JSON key"):
        AUDIT.load_json_strict(path)


def test_load_json_strict_rejects_nonfinite(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": NaN}\n', encoding="utf-8")
    with pytest.raises(AUDIT.AuditError, match="non-finite JSON constant"):
        AUDIT.load_json_strict(path)


def test_check_accepts_fresh_evidence(tmp_path: Path, evidence: dict) -> None:
    path = tmp_path / "results.json"
    AUDIT.write_json(path, evidence)
    assert AUDIT.check(path, ROOT) == []


def test_check_rejects_tampered_evidence(tmp_path: Path, evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["summary"]["old_false_accepts"] = 15
    path = tmp_path / "tampered.json"
    AUDIT.write_json(path, tampered)
    assert "evidence does not match a fresh typed rerun" in AUDIT.check(path, ROOT)


def test_cli_audit_and_check_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "results.json"
    verdict = tmp_path / "verdict.json"
    assert (
        AUDIT.main(
            [
                "--root",
                str(ROOT),
                "--audit",
                "--output",
                str(output),
                "--verdict",
                str(verdict),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["old_false_accepts"] == 16
    assert json.loads(verdict.read_text(encoding="utf-8"))["status"] == (
        "COMPLETE_PENDING_INDEPENDENT_REVIEW"
    )
    assert AUDIT.main(["--root", str(ROOT), "--check", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "MATCH"


def test_cli_check_returns_two_for_tampered_evidence(
    tmp_path: Path, evidence: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["cases"][0]["old_accepted"] = False
    path = tmp_path / "tampered.json"
    AUDIT.write_json(path, tampered)
    assert AUDIT.main(["--root", str(ROOT), "--check", str(path)]) == 2
    assert "evidence does not match" in capsys.readouterr().err


def test_evidence_binds_all_three_sources(evidence: dict) -> None:
    assert evidence["sources"]["snapshot_tool"]["sha256"] == AUDIT.sha256_file(
        ROOT / AUDIT.SNAPSHOT_TOOL_REL
    )
    assert evidence["sources"]["legacy_tool"]["sha256"] == AUDIT.sha256_file(
        ROOT / AUDIT.LEGACY_TOOL_REL
    )
    assert evidence["sources"]["policy"]["sha256"] == AUDIT.sha256_file(POLICY_PATH)


def test_case_and_control_tables_are_exact(evidence: dict) -> None:
    assert tuple(case["name"] for case in evidence["cases"]) == AUDIT.CASE_NAMES
    assert tuple(control["name"] for control in evidence["controls"]) == (
        AUDIT.CONTROL_NAMES
    )


def test_contract_contains_predeclared_thresholds(evidence: dict) -> None:
    assert evidence["contract"]["predeclared_thresholds"] == {
        "old_false_accept_count": 16,
        "strict_rejection_count": 16,
        "strict_control_accept_count": 5,
    }


def test_strict_rejects_extra_top_level_key(evidence: dict) -> None:
    report = copy.deepcopy(evidence["live"])
    report["extra"] = 1
    assert _strict(report, evidence) is False


def test_strict_rejects_nonfinite_extra_value(evidence: dict) -> None:
    report = copy.deepcopy(evidence["live"])
    report["extra"] = float("nan")
    assert _strict(report, evidence) is False
