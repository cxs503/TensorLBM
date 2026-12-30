from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.suboff_accuracy import x259_x253_key_contract_audit as audit

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = ROOT / "docs/suboff_accuracy/X259_x253_key_contract_audit.json"
EVIDENCE = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
MUTATION_NAMES = list(audit.MUTATION_NAMES)
CONTROL_NAMES = list(audit.CONTROL_NAMES)


def _mutation(name: str) -> dict:
    return next(row for row in EVIDENCE["mutation_campaign"] if row["name"] == name)


def _control(name: str) -> dict:
    return next(row for row in EVIDENCE["legal_controls"] if row["name"] == name)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/suboff_accuracy/x259_x253_key_contract_audit.py"),
            *args,
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )


def test_schema_and_target_commit() -> None:
    assert EVIDENCE["schema"] == audit.SCHEMA
    assert EVIDENCE["target"]["commit"] == audit.TARGET_COMMIT


def test_preregistration_hash_is_bound() -> None:
    assert EVIDENCE["prereg_sha256"] == audit._sha256(audit.PREREG)


def test_target_hashes_match_repository() -> None:
    assert EVIDENCE["target"]["source_sha256"] == audit.TARGET_SHA256
    for relative, expected in audit.TARGET_SHA256.items():
        assert audit._sha256(ROOT / relative) == expected


def test_mutation_names_are_exactly_predeclared() -> None:
    prereg = json.loads(audit.PREREG.read_text(encoding="utf-8"))
    assert [row["name"] for row in EVIDENCE["mutation_campaign"]] == prereg["mutations"]
    assert MUTATION_NAMES == prereg["mutations"]


def test_control_names_are_exactly_predeclared() -> None:
    prereg = json.loads(audit.PREREG.read_text(encoding="utf-8"))
    assert [row["name"] for row in EVIDENCE["legal_controls"]] == prereg["controls"]
    assert CONTROL_NAMES == prereg["controls"]


def test_summary_matches_observed_campaign() -> None:
    assert EVIDENCE["summary"] == {
        "mutation_total": 8,
        "x253_contract_crashes": 8,
        "x253_validate_crashes": 8,
        "x253_crashes": 8,
        "x253_false_accepts": 0,
        "x259_rejections": 8,
        "x259_crashes": 0,
        "legal_control_total": 6,
        "x253_legal_accepts": 6,
        "x259_legal_accepts": 6,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_x253_crashes_on_each_predeclared_mixed_key_mutation(name: str) -> None:
    row = _mutation(name)
    assert row["x253_contract"]["crashed"] is True
    assert row["x253_contract"]["exception_type"] == "TypeError"
    assert row["x253_validate"]["crashed"] is True
    assert row["x253_validate"]["exception_type"] == "TypeError"
    assert row["x253_false_accept"] is False


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_x259_rejects_each_predeclared_mutation_without_crashing(name: str) -> None:
    row = _mutation(name)
    assert row["x259"]["crashed"] is False
    assert row["x259_rejected"] is True
    assert row["x259"]["errors"]
    assert row["x259"]["result"]["ok"] is False


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_x259_direct_contract_is_total_for_predeclared_mutations(name: str) -> None:
    raw = audit._mutation_result(name)
    errors = audit.strict_result_errors(raw)
    assert errors
    assert any("keys must be strings" in error for error in errors)


@pytest.mark.parametrize("name", CONTROL_NAMES)
def test_both_contracts_accept_each_legal_control(name: str) -> None:
    row = _control(name)
    assert row["x253_accepted"] is True
    assert row["x259_accepted"] is True
    assert row["x259"]["crashed"] is False
    assert row["x259"]["errors"] == []


def test_hardened_contract_accepts_canonical_accept() -> None:
    assert audit.strict_result_errors({"ok": True, "errors": [], "n_independent_checks": 1}) == []


def test_hardened_contract_accepts_canonical_reject() -> None:
    assert audit.strict_result_errors(
        {"ok": False, "errors": ["denied"], "n_independent_checks": 1}
    ) == []


def test_hardened_contract_rejects_extra_string_key() -> None:
    errors = audit.strict_result_errors(
        {"ok": True, "errors": [], "n_independent_checks": 1, "extra": 1}
    )
    assert any("extra=['extra']" in error for error in errors)


def test_hardened_contract_rejects_missing_key() -> None:
    errors = audit.strict_result_errors({"ok": True, "errors": []})
    assert any("missing=['n_independent_checks']" in error for error in errors)


def test_hardened_contract_rejects_dict_subclass() -> None:
    class Result(dict):
        pass

    errors = audit.strict_result_errors(Result(ok=True, errors=[], n_independent_checks=1))
    assert errors == ["delegate result must be an exact object"]


def test_hardened_contract_rejects_non_object() -> None:
    assert audit.strict_result_errors([]) == ["delegate result must be an exact object"]


def test_hardened_contract_rejects_success_with_error() -> None:
    errors = audit.strict_result_errors(
        {"ok": True, "errors": ["denied"], "n_independent_checks": 1}
    )
    assert any("successful" in error for error in errors)


def test_hardened_contract_rejects_rejection_without_reason() -> None:
    errors = audit.strict_result_errors(
        {"ok": False, "errors": [], "n_independent_checks": 1}
    )
    assert any("at least one error" in error for error in errors)


def test_hardened_contract_rejects_boolean_check_count() -> None:
    errors = audit.strict_result_errors(
        {"ok": True, "errors": [], "n_independent_checks": True}
    )
    assert any("non-negative integer" in error for error in errors)


def test_hardened_validate_returns_structured_reject_for_mixed_keys() -> None:
    raw = audit._mutation_result("extra_str_int")
    result = audit.strict_validate(
        ROOT,
        expected_generated_utc=audit.VALID_UTC,
        x154_module=audit._Delegate(raw),
    )
    assert result["ok"] is False
    assert result["n_independent_checks"] == 1
    assert any("keys must be strings" in error for error in result["errors"])


def test_hardened_validate_preserves_legal_reject() -> None:
    raw = {"ok": False, "errors": ["denied"], "n_independent_checks": 2}
    result = audit.strict_validate(
        ROOT,
        expected_generated_utc=audit.VALID_UTC,
        x154_module=audit._Delegate(raw),
    )
    assert result == raw


def test_hardened_validate_catches_delegate_exception() -> None:
    class RaisingDelegate:
        def validate_strict(self, *args, **kwargs):
            raise RuntimeError("delegate failed")

    result = audit.strict_validate(
        ROOT,
        expected_generated_utc=audit.VALID_UTC,
        x154_module=RaisingDelegate(),
    )
    assert result["ok"] is False
    assert result["n_independent_checks"] == 1
    assert "RuntimeError" in result["errors"][0]


def test_missing_anchor_never_calls_delegate() -> None:
    class ForbiddenDelegate:
        def validate_strict(self, *args, **kwargs):
            raise AssertionError("delegate must not be called")

    result = audit.strict_validate(ROOT, expected_generated_utc=None, x154_module=ForbiddenDelegate())
    assert result["ok"] is False
    assert "required" in result["errors"][0]


def test_invalid_anchor_never_calls_delegate() -> None:
    class ForbiddenDelegate:
        def validate_strict(self, *args, **kwargs):
            raise AssertionError("delegate must not be called")

    result = audit.strict_validate(
        ROOT,
        expected_generated_utc="2026-12-29T16:26:29",
        x154_module=ForbiddenDelegate(),
    )
    assert result["ok"] is False
    assert "UTC" in result["errors"][0]


def test_build_is_deterministic() -> None:
    assert audit.build_evidence() == EVIDENCE


def test_validate_evidence_accepts_canonical() -> None:
    assert audit.validate_evidence(EVIDENCE) == []


def test_validate_evidence_accepts_json_roundtrip() -> None:
    assert audit.validate_evidence(json.loads(json.dumps(EVIDENCE))) == []


def test_validate_evidence_rejects_summary_mutation() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x259_rejections"] = 7
    assert audit.validate_evidence(changed)


def test_validate_evidence_rejects_extra_top_level_key() -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["engineering_acceptance"] = "PASS"
    assert audit.validate_evidence(changed)


def test_target_hash_mismatch_fails_closed(monkeypatch) -> None:
    monkeypatch.setitem(
        audit.TARGET_SHA256,
        "tools/suboff_accuracy/x253_x249_delegate_result_audit.py",
        "0" * 64,
    )
    with pytest.raises(ValueError, match="target source hash mismatch"):
        audit.verify_target_sources()


def test_one_click_check_accepts_canonical_evidence() -> None:
    result = _run_cli("--check")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is True


def test_one_click_check_rejects_tampered_evidence(tmp_path) -> None:
    changed = copy.deepcopy(EVIDENCE)
    changed["summary"]["x253_crashes"] = 7
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    result = _run_cli("--check", str(path))
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(result.stdout)["ok"] is False


def test_markdown_is_generated_from_evidence() -> None:
    rendered = audit.render_markdown(EVIDENCE)
    assert "X253 any-path crashes: **8/8**" in rendered
    assert "X259 structured rejections: **8/8**" in rendered
    assert "X259 accepted **6/6**" in rendered
    assert "REQUEST_CHANGES_TO_X253_KEY_CONTRACT" in rendered


def test_no_remote_or_solver_resources_were_used() -> None:
    summary = EVIDENCE["summary"]
    assert summary["solver_steps"] == 0
    assert summary["remote_jobs"] == 0
    assert summary["gpu_jobs"] == 0
    assert summary["node_hours"] == 0.0


def test_repository_paths_are_relative() -> None:
    assert all(not Path(path).is_absolute() for path in audit.TARGET_SHA256)
