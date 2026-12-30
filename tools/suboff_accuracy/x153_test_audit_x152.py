"""Invariant and adversarial tests for the X153 audit of X152."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x153_audit_x152 as x153  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def payload() -> dict:
    return x153.build_payload()


@pytest.fixture(scope="module")
def reference(payload: dict) -> dict:
    return payload["reference"]


@pytest.fixture(scope="module")
def source_case() -> dict:
    data = x153.load_json(ROOT / x153.X48_REL)
    return next(case for case in data["cases"] if case["name"] == "L12_uniform")


@pytest.fixture(scope="module")
def target_case() -> dict:
    data = x153.load_json(ROOT / x153.X152_SNAPSHOT_REL)
    return next(case for case in data["cases"] if case["name"] == "L12_uniform")


@pytest.fixture(scope="module")
def base(target_case: dict, reference: dict, source_case: dict) -> dict:
    return x153.strict_repair_case(target_case, reference, source_case)


def test_target_artifact_hashes_are_pinned(payload: dict) -> None:
    assert payload["target"]["commit"] == x153.TARGET_COMMIT
    for rel, digest in payload["target"]["artifact_sha256"].items():
        assert x153._sha256_file(ROOT / rel) == digest


def test_preregistration_is_hash_bound(payload: dict) -> None:
    assert payload["target"]["prereg_sha256"] == x153._sha256_file(ROOT / x153.PREREG_REL)


def test_reference_basis_conversion(reference: dict) -> None:
    assert reference["ct_ref_wsa"] == pytest.approx(0.0031420662705313055, rel=0.0, abs=1.0e-18)
    assert reference["analytic_area_m2"] == pytest.approx(5.991554691192238, rel=1.0e-12)
    assert reference["ct_ref_analytic"] == pytest.approx(0.003145446292654411, rel=1.0e-12)
    assert reference["reference_conversion_factor"] == pytest.approx(1.0010757322831814, rel=1.0e-12)


def test_independent_recompute_covers_four_cases(payload: dict) -> None:
    recompute = payload["independent_recompute"]
    assert recompute["n_cases"] == 4
    assert recompute["n_source_hash_matches"] == 4
    assert recompute["n_strict_repaired_valid"] == 4
    assert recompute["max_physical_coefficient_relative_difference"] <= 1.0e-12


def test_summary_matches_preregistered_counts(payload: dict) -> None:
    summary = payload["summary"]
    assert summary["n_mutations"] == 24
    assert summary["n_x152_false_accept"] == 23
    assert summary["n_x152_correct_rejection"] == 0
    assert summary["n_x152_uncaught_crash"] == 1
    assert summary["n_x153_strict_rejected"] == 24
    assert summary["n_legal_controls"] == 8
    assert summary["n_x153_legal_controls_accepted"] == 8


def test_x152_accepts_fully_repaired_base(payload: dict) -> None:
    assert payload["mutation_suite"]["base_x152_outcome"] == "false_accept"


def test_x152_giant_integer_crashes(payload: dict) -> None:
    row = next(item for item in payload["mutation_suite"]["mutations"] if item["name"] == "ct_ref_giant_integer")
    assert row["x152_outcome"] == "uncaught_crash"
    assert row["x152_exception"] == "OverflowError"
    assert row["x153_strict_rejected"] is True


def test_x152_partial_repairs_are_not_strictly_valid(payload: dict) -> None:
    assert payload["summary"]["n_x152_partial_repairs_rejected_by_x153"] == 4
    first = payload["independent_recompute"]["cases"][0]
    assert first["x152_partial_normalization_increase_pct"] == pytest.approx(16.092793243982094)
    assert first["expected_normalization_increase_pct"] == pytest.approx(0.10757322831811411)
    assert first["x152_partial_ratio_check_actual"] == pytest.approx(1.159680426766575)
    assert first["expected_ratio_check_actual"] == pytest.approx(1.1609279324398212)


def test_findings_are_severity_ranked(payload: dict) -> None:
    assert [item["id"] for item in payload["findings"]] == ["X153-F1", "X153-F2", "X153-F3", "X153-F4"]
    assert [item["severity"] for item in payload["findings"]] == ["major", "major", "major", "info"]


def test_scope_makes_no_physical_claim(payload: dict) -> None:
    assert payload["scope"] == {
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "stationarity_assessed": False,
        "physical_accuracy_claim": False,
    }


@pytest.mark.parametrize("name", x153.MUTATION_NAMES)
def test_each_mutation_is_strictly_rejected(name: str, base: dict, reference: dict, source_case: dict) -> None:
    case = copy.deepcopy(base)
    x153.apply_mutation(name, case, reference)
    assert x153.strict_validate_case(case, reference, source_case)


@pytest.mark.parametrize("name", x153.MUTATION_NAMES)
def test_each_mutation_has_recorded_x152_outcome(name: str, payload: dict) -> None:
    row = next(item for item in payload["mutation_suite"]["mutations"] if item["name"] == name)
    expected = "uncaught_crash" if name == "ct_ref_giant_integer" else "false_accept"
    assert row["x152_outcome"] == expected


@pytest.mark.parametrize("name", x153.LEGAL_CONTROL_NAMES)
def test_each_legal_control_is_accepted(name: str, payload: dict) -> None:
    row = next(item for item in payload["legal_controls"]["controls"] if item["name"] == name)
    assert row["x153_strict_accepted"] is True


def test_strict_json_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        x153.load_json_bytes(b'{"a": 1, "a": 2}')


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonfinite_constants(constant: str) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        x153.load_json_bytes(('{"a": ' + constant + "}").encode())


@pytest.mark.parametrize(
    "value",
    [True, False, "1", None, math.nan, math.inf, 10**10000],
    ids=["bool_true", "bool_false", "string", "none", "nan", "inf", "giant_int"],
)
def test_number_rejects_bool_string_nonfinite_and_overflow(value: object) -> None:
    with pytest.raises(ValueError):
        x153.number("value", value)


def test_typed_equal_distinguishes_bool_and_number() -> None:
    assert x153._typed_equal(True, 1) is False
    assert x153._typed_equal(1, 1.0) is True
    assert x153._typed_equal({"a": [1, True]}, {"a": [1.0, True]}) is True
    assert x153._typed_equal({"a": [1, True]}, {"a": [1, 1]}) is False


def test_evidence_round_trip_and_check(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x153.write_evidence(payload, out, md_out)
    assert x153.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == x153.SCHEMA


def test_check_rejects_tampered_json(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x153.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_x152_false_accept"] = 22
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x153.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path, payload: dict) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x153.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x153.check_evidence(out, md_out)


def test_cli_check_passes_after_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x153.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x153.main(["--check", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out


def test_markdown_contains_key_numbers_and_limits(payload: dict) -> None:
    text = x153.render_markdown(payload)
    assert "23/24" in text
    assert "1/24" in text
    assert "24/24" in text
    assert "8/8" in text
    assert "0.003145446292654411" in text
    assert "physical C_T accuracy" in text
    assert "待独立复核" in text
