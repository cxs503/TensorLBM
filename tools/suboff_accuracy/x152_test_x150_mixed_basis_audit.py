"""Invariant and adversarial tests for the X152 mixed-basis audit."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x152_x150_mixed_basis_audit as x152  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def payload() -> dict:
    return x152.build_payload()


@pytest.fixture(scope="module")
def target() -> dict:
    return x152.load_json(ROOT / x152.SNAPSHOT_REL)


@pytest.fixture(scope="module")
def reference(payload: dict) -> dict:
    return payload["reference"]


@pytest.fixture(scope="module")
def repaired_case(target: dict, reference: dict) -> dict:
    return x152.repair_case_reference_basis(target["cases"][0], reference)


def test_target_snapshot_is_hash_pinned() -> None:
    assert x152._sha256_file(ROOT / x152.SNAPSHOT_REL) == x152.TARGET_EVIDENCE_SHA256


def test_target_metadata_is_exact() -> None:
    _, metadata = x152.load_target_snapshot()
    assert metadata["commit"] == "ec1555786bf75a95545671999a3b15d2e8aac149"
    assert metadata["source_sha256"] == "fc7998d12b430d2933f02d500f7b7c7caa574b4a3fa58f6422ce27e7d1233289"


def test_reference_basis_conversion_is_correct(reference: dict) -> None:
    assert reference["ct_ref_wsa"] == pytest.approx(0.0031420662705313055, rel=0.0, abs=1.0e-18)
    assert reference["analytic_area_m2"] == pytest.approx(5.991554691192238, rel=1.0e-12)
    assert reference["ct_ref_analytic"] == pytest.approx(0.003145446292654411, rel=1.0e-12)
    assert reference["reference_conversion_factor"] == pytest.approx(1.0010757322831814, rel=1.0e-12)


def test_summary_counts(payload: dict) -> None:
    assert payload["summary"]["n_cases"] == 4
    assert payload["summary"]["n_mixed_basis_cases"] == 4
    assert payload["summary"]["mixed_basis_defect_reproduced"] is True


def test_drift_range_matches_preregistration(payload: dict) -> None:
    assert payload["summary"]["min_anchor_error_drift_pp"] == pytest.approx(78.46398890792625, rel=0.0, abs=1.0e-9)
    assert payload["summary"]["max_anchor_error_drift_pp"] == pytest.approx(146.4725604453124, rel=0.0, abs=1.0e-9)


def test_corrected_anchor_error_is_basis_invariant(payload: dict) -> None:
    assert payload["summary"]["max_corrected_invariance_relative_error"] <= 1.0e-12
    for row in payload["cases"]:
        assert row["correct_anchor_rel_err_pct"] == pytest.approx(
            row["original_x48_anchor_rel_err_pct"], rel=1.0e-12
        )


def test_force_migration_remains_reproduced(payload: dict) -> None:
    assert payload["summary"]["force_invariance_reproduced"] is True
    assert payload["summary"]["max_tail_force_relative_error"] <= 1.0e-12


def test_all_static_patch_checks_hold(payload: dict) -> None:
    assert all(payload["static_checks"].values())


def test_strict_suite_rejects_all_mutations(payload: dict) -> None:
    suite = payload["strict_validator_suite"]
    assert suite["n_mutations"] == 16
    assert suite["n_rejected"] == 16
    assert suite["all_mutations_rejected"] is True


def test_strict_suite_accepts_all_legal_controls(payload: dict) -> None:
    suite = payload["strict_validator_suite"]
    assert suite["n_legal_controls"] == 4
    assert suite["n_accepted"] == 4
    assert suite["all_legal_controls_accepted"] is True


def test_target_case_is_rejected_as_mixed_basis(target: dict, reference: dict) -> None:
    errors = x152.validate_analytic_case(target["cases"][0], reference)
    assert errors
    assert any("ct_ref" in error or "reference" in error for error in errors)


def test_repaired_case_is_valid(repaired_case: dict, reference: dict) -> None:
    assert x152.validate_analytic_case(repaired_case, reference) == []


def test_wsa_reference_mutation_is_rejected(repaired_case: dict, reference: dict) -> None:
    case = copy.deepcopy(repaired_case)
    case["coefficients"]["ct_ref"] = reference["ct_ref_wsa"]
    assert x152.validate_analytic_case(case, reference)


def test_missing_reference_label_is_rejected(repaired_case: dict, reference: dict) -> None:
    case = copy.deepcopy(repaired_case)
    case["coefficients"].pop("ct_ref_normalization")
    assert x152.validate_analytic_case(case, reference)


def test_missing_analytic_area_is_rejected(repaired_case: dict, reference: dict) -> None:
    case = copy.deepcopy(repaired_case)
    case["coefficients"].pop("area_analytic_lu2")
    assert x152.validate_analytic_case(case, reference)


def test_raw_force_mutation_outside_tail_is_rejected(repaired_case: dict, reference: dict) -> None:
    case = copy.deepcopy(repaired_case)
    case["inputs"]["raw_fx"][0]["fx"] *= 1.000001
    assert x152.validate_analytic_case(case, reference)


def test_nonfinite_reference_is_rejected(repaired_case: dict, reference: dict) -> None:
    case = copy.deepcopy(repaired_case)
    case["coefficients"]["ct_ref"] = math.nan
    assert x152.validate_analytic_case(case, reference)


def test_reordered_keys_are_accepted(repaired_case: dict, reference: dict) -> None:
    case = copy.deepcopy(repaired_case)
    case["coefficients"] = dict(reversed(list(case["coefficients"].items())))
    assert x152.validate_analytic_case(case, reference) == []


def test_extra_metadata_is_accepted(repaired_case: dict, reference: dict) -> None:
    case = copy.deepcopy(repaired_case)
    case["audit_metadata"] = {"legal_extra_field": True}
    assert x152.validate_analytic_case(case, reference) == []


def test_explicit_dual_reference_fields_are_accepted(repaired_case: dict, reference: dict) -> None:
    case = copy.deepcopy(repaired_case)
    case["coefficients"]["ct_ref_analytic"] = reference["ct_ref_analytic"]
    assert x152.validate_analytic_case(case, reference) == []


def test_source_hashes_match(payload: dict) -> None:
    for rel, digest in payload["source_files"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest


def test_scope_records_no_computation(payload: dict) -> None:
    assert payload["scope"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "stationarity_assessed": False,
        "physical_accuracy_claim": False,
    }


def test_findings_are_severity_ranked(payload: dict) -> None:
    assert [item["id"] for item in payload["findings"]] == ["X152-F1", "X152-F2", "X152-F3"]
    assert [item["severity"] for item in payload["findings"]] == ["major", "major", "info"]


def test_markdown_contains_key_numbers_and_limits(payload: dict) -> None:
    text = x152.render_markdown(payload)
    assert "0.003145446292654411" in text
    assert "146.472560445312" in text
    assert "16/16 mutations rejected" in text
    assert "4/4 legal controls accepted" in text
    assert "physical C_T error" in text
    assert "待独立复核" in text


def test_strict_json_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        x152.load_json(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonfinite_constants(tmp_path: Path, constant: str) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": ' + constant + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        x152.load_json(path)


@pytest.mark.parametrize("value", [True, False, "1", None, math.nan, math.inf])
def test_number_rejects_bool_string_and_nonfinite(value: object) -> None:
    with pytest.raises(ValueError):
        x152._number("value", value)


def test_evidence_round_trip_and_check(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x152.write_evidence(payload, out, md_out)
    assert x152.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == x152.SCHEMA


def test_check_rejects_tampered_json(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x152.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_mixed_basis_cases"] = 3
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x152.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x152.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x152.check_evidence(out, md_out)


def test_cli_check_passes_after_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x152.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x152.main(["--check", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out


def test_target_code_reproduction_artifact_is_complete() -> None:
    payload = x152.load_json(ROOT / "docs/suboff_accuracy/X152_target_code_reproduction.json")
    assert payload["target_commit"] == x152.TARGET_COMMIT
    assert payload["n_cases"] == 4
    assert payload["all_cases_reproduced"] is True
    assert payload["max_relative_difference"] == 0.0
