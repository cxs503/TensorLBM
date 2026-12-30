"""Invariant and adversarial tests for the X159 audit of X153."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import x159_x153_strict_gate_audit as x159  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def payload() -> dict:
    return x159.build_payload()


@pytest.fixture(scope="module")
def bases() -> list[dict]:
    return x159.build_bases()


@pytest.fixture(scope="module")
def base(bases: list[dict]) -> dict:
    return bases[0]


def test_target_identity_is_pinned(payload: dict) -> None:
    assert payload["target"]["commit"] == x159.TARGET_COMMIT
    assert payload["target"]["code_sha256"] == x159.sha256_file(ROOT / "tools/suboff_accuracy/x153_audit_x152.py")
    assert payload["target"]["test_sha256"] == x159.sha256_file(ROOT / "tools/suboff_accuracy/x153_test_audit_x152.py")


def test_preregistration_is_hash_bound(payload: dict) -> None:
    assert payload["source_files"]["docs/suboff_accuracy/X159_prereg.json"] == x159.sha256_file(ROOT / x159.PREREG_REL)


def test_committed_x153_evidence_is_stale(payload: dict) -> None:
    status = payload["committed_evidence"]
    assert status["x153_check_evidence_return"] is False
    assert status["cli_returncode"] == 1
    assert status["cli_stdout"] == "CHECK FAIL"
    assert status["prereg_hash_mismatch"] is True
    assert status["current_prereg_sha256"] == "01fd0caa206d91c31cb395e1e207e1c1e2c61bd98374c52e7ccfc9a63d57a630"
    assert status["archived_prereg_sha256"] == "08cbb73ba61afb68a560a871f3f8b75820a89bda9b3ed400e5c96cd0b2d48bcc"


def test_cli_check_target_reproduces_defect() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/suboff_accuracy/x159_x153_strict_gate_audit.py"), "--check-target"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["prereg_hash_mismatch"] is True


def test_summary_matches_preregistered_counts(payload: dict) -> None:
    summary = payload["summary"]
    assert summary["n_case_mutation_types"] == 14
    assert summary["n_case_mutation_runs"] == 56
    assert summary["n_x153_case_false_accept"] == 56
    assert summary["n_x153_case_correct_rejection"] == 0
    assert summary["n_x153_case_uncaught_crash"] == 0
    assert summary["n_x159_case_strict_rejection"] == 56
    assert summary["n_legal_control_runs"] == 16
    assert summary["n_x159_legal_control_accept"] == 16
    assert summary["n_evidence_type_mutations"] == 2
    assert summary["n_x153_evidence_false_accept"] == 2
    assert summary["n_x159_evidence_false_accept"] == 0
    assert summary["thresholds_passed"] is True


@pytest.mark.parametrize("mutation", x159.CASE_MUTATIONS)
def test_each_case_mutation_is_false_accepted_by_x153_and_rejected_by_x159(
    payload: dict, bases: list[dict], mutation: str
) -> None:
    row = next(item for item in payload["case_mutations"]["results"] if item["mutation"] == mutation)
    assert len(row["cases"]) == 4
    assert all(case["x153_outcome"] == "false_accept" for case in row["cases"])
    assert all(case["x159_rejected"] is True for case in row["cases"])
    for base in bases:
        case = x159.apply_case_mutation(mutation, base["case"])
        assert x159.strict_validate_case(case, base["reference"], base["source_case"])


@pytest.mark.parametrize("control", x159.LEGAL_CONTROLS)
def test_each_legal_control_is_accepted(payload: dict, bases: list[dict], control: str) -> None:
    rows = [row for row in payload["legal_controls"]["results"] if row["control"] == control]
    assert len(rows) == 4
    assert all(row["x159_accepted"] is True for row in rows)
    for base in bases:
        case = x159.make_legal_control(control, base["case"])
        assert x159.strict_validate_case(case, base["reference"], base["source_case"]) == []


@pytest.mark.parametrize("mutation", x159.EVIDENCE_MUTATIONS)
def test_each_evidence_type_mutation_is_false_accepted_by_x153_and_rejected_by_x159(
    payload: dict, mutation: str
) -> None:
    row = next(item for item in payload["evidence_type_mutations"]["results"] if item["mutation"] == mutation)
    assert row["x153_accepted"] is True
    assert row["x159_accepted"] is False


@pytest.mark.parametrize("field", x159.SUMMARY_FIELDS)
def test_every_summary_field_is_bound(base: dict, field: str) -> None:
    case = copy.deepcopy(base["case"])
    case["summary"][field] = 1.0 if field != "integrity_pass" else 1
    errors = x159.strict_validate_case(case, base["reference"], base["source_case"])
    assert any(f"summary.{field}" in error for error in errors)


def test_check_name_multiset_is_bound(base: dict) -> None:
    case = copy.deepcopy(base["case"])
    case["checks"][0]["name"] = "forged_check"
    x159._sync_summary_counts(case)
    errors = x159.strict_validate_case(case, base["reference"], base["source_case"])
    assert any("check names" in error for error in errors)


def test_nonratio_check_semantics_are_bound(base: dict) -> None:
    case = copy.deepcopy(base["case"])
    check = next(check for check in case["checks"] if check["name"] != x159.RATIO_CHECK and "actual" in check)
    check["actual"] = 123.456
    errors = x159.strict_validate_case(case, base["reference"], base["source_case"])
    assert any("does not match the archived source" in error for error in errors)


def test_ratio_tolerance_is_bound(base: dict) -> None:
    case = copy.deepcopy(base["case"])
    x159._find_check(case, x159.RATIO_CHECK)["tolerance"] = 1.0
    errors = x159.strict_validate_case(case, base["reference"], base["source_case"])
    assert any("tolerance must be exactly" in error for error in errors)


def test_raw_step_requires_strict_integer(base: dict) -> None:
    case = copy.deepcopy(base["case"])
    case["inputs"]["raw_fx"][0]["step"] = 1.0
    errors = x159.strict_validate_case(case, base["reference"], base["source_case"])
    assert any("step must be a strict integer" in error for error in errors)


@pytest.mark.parametrize("field", ["log_every", "n_fx_rows", "n_fx_stdout_rows", "tail_rows"])
def test_count_fields_require_strict_integer(base: dict, field: str) -> None:
    case = copy.deepcopy(base["case"])
    case["inputs"][field] = float(case["inputs"][field])
    errors = x159.strict_validate_case(case, base["reference"], base["source_case"])
    assert any(f"inputs.{field} must be a strict integer" in error for error in errors)


def test_strict_json_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        x159.load_json_strict(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_strict_json_rejects_nonfinite_and_overflow(tmp_path: Path, token: str) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": ' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError):
        x159.load_json_strict(path)


@pytest.mark.parametrize(
    "left,right,expected",
    [
        (True, 1, False),
        (1, 1.0, False),
        ({"a": [1, True]}, {"a": [1.0, True]}, False),
        ({"a": [1, True]}, {"a": [1, True]}, True),
    ],
)
def test_strict_equal_has_no_python_coercion(left: object, right: object, expected: bool) -> None:
    assert x159.strict_equal(left, right) is expected


def test_strict_equal_rejects_nonfinite_float() -> None:
    assert x159.strict_equal(math.inf, math.inf) is False
    assert x159.strict_equal(math.nan, math.nan) is False


def test_evidence_round_trip_and_check(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x159.write_evidence(payload, out, md_out)
    assert x159.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == x159.SCHEMA


def test_check_rejects_tampered_json(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x159.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_x153_case_false_accept"] = 55
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x159.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x159.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x159.check_evidence(out, md_out)


def test_cli_check_evidence_passes_after_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x159.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x159.main(["--check-evidence", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "evidence_reproduces" in capsys.readouterr().out


def test_markdown_contains_key_numbers_and_limits(payload: dict) -> None:
    text = x159.render_markdown(payload)
    assert "56/56" in text
    assert "16/16" in text
    assert "2/2" in text
    assert "physical C_T" in text
    assert "待独立复核" in text


def test_scope_makes_no_physical_claim(payload: dict) -> None:
    assert payload["scope"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "physical_validation": False,
        "ct_normalization": "not_applicable_no_force_or_resistance_result",
        "threat_model": "One check, summary, type, or evidence-binding field is changed at a time; legal metadata controls are retained.",
    }


def test_findings_are_severity_ranked(payload: dict) -> None:
    assert [item["id"] for item in payload["findings"]] == ["X159-F1", "X159-F2", "X159-F3", "X159-F4"]
    assert [item["severity"] for item in payload["findings"]] == ["blocking", "high", "high", "medium"]
